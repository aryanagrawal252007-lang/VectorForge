"""Bench (step 29): what the REST API costs, compared with calling the library directly.

Questions:
  1. How much longer does one search take through HTTP, and where does the time go?
  2. How many searches should the server run at the same time ("search places")? 40 clients ask
     without a pause, and the server has 1, 2, 4, 8 or 40 places.
  3. How long do searches pause while 1,000 vectors are inserted? An insert into another collection
     shows how much of that is reading the JSON: there no lock is in the way.
  4. How long does a search take while an HNSW index is being built?
  5. How long does the very first search take, with and without the warm-up at the start?

The server is a process of its own, started as a user would (`vectorforge serve`). The clients are
plain sockets that send requests prepared before, so that they cost little. In question 2 they run
in two other processes, on four slow cores that the server may not use.

Clustered data (100 clusters), D = 128, seed 0, k = 10, default settings, OpenBLAS with one thread
unless a row says otherwise. Every answer in question 1 is compared with the direct call.

Run from the repository root:   python benchmarks/bench_api.py   (about 3 min)
Test the script on 5K vectors: ... --quick. Redraw from the saved CSVs: ... --replot.
Writes benchmarks/results/api_latency.csv, api_places.csv, api_changes.csv, api_first.csv and
benchmarks/plots/api.png.
"""

import json
import multiprocessing
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

# Same BLAS rule as every bench: one thread, set before NumPy is imported (see EXPERIMENTS.md).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
import numpy as np
from bench_hnsw import DIM, QUICK, SEED, TEXT, K, finish, line, performance_cores, pick
from bench_ivf_sweep import load_csv
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR

from vectorforge.api import Query
from vectorforge.datasets import make_clustered
from vectorforge.engine import VectorForge
from vectorforge.evaluation import machine_info, save_csv

NS = [2_000, 5_000] if QUICK else [10_000, 100_000]
N = NS[-1]
INDEXES = {"flat": "brute force", "ivf": "IVF", "hnsw": "HNSW"}
PLACES = [1, 2, 4, 8, 40]
CLIENTS, CLIENT_PROCESSES = 40, 2
ROUNDS = 1 if QUICK else 3
SECONDS = 0.3 if QUICK else 1.2  # per setting and round in question 2
BATCH, INSERTS = 1_000, 3 if QUICK else 7
ALL_CPUS = sorted(os.sched_getaffinity(0))
# The last four logical CPUs are slow cores here. The server never gets them in question 2.
CLIENT_CPUS = ALL_CPUS[-4:] if len(ALL_CPUS) > len(performance_cores()) + 4 else ALL_CPUS
SERVER_CPUS = [cpu for cpu in ALL_CPUS if cpu not in CLIENT_CPUS] or ALL_CPUS


# --- the server and its clients ------------------------------------------------------------------


@contextmanager
def serving(folder, places=4, cpus=ALL_CPUS, warm=True, **env):
    """`vectorforge serve` in a process of its own. Yields its port."""
    with socket.socket() as probe:  # a port that is free now
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    cold = "" if warm else "import vectorforge.api as api; api.warm_up = lambda: None; "
    code = f"{cold}from vectorforge.cli import app; app()"
    command = [sys.executable, "-c", code, "serve", "--data", str(folder), "--port", str(port),
               "--search-threads", str(places)]  # fmt: skip
    os.sched_setaffinity(0, cpus)  # the new process inherits it
    process = subprocess.Popen(command, env={**os.environ, **env}, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)  # fmt: skip
    os.sched_setaffinity(0, ALL_CPUS)
    try:
        while True:
            if process.poll() is not None:
                raise RuntimeError("the server did not start")
            try:
                socket.create_connection(("127.0.0.1", port)).close()
                break
            except OSError:
                time.sleep(0.02)
        yield port
    finally:
        process.terminate()
        process.wait()


class Client:
    """One connection that stays open, as a browser or `requests.Session` keeps it."""

    def __init__(self, port):
        self._socket = socket.create_connection(("127.0.0.1", port))
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def ask(self, request):
        """(ms, the answer's body). Any status but 200 or 201 is an error."""
        start = time.perf_counter()
        self._socket.sendall(request)
        data = b""
        while b"\r\n\r\n" not in data:
            data += self._socket.recv(65536)
        head, _, body = data.partition(b"\r\n\r\n")
        length = int(re.search(rb"(?i)content-length: (\d+)", head)[1])
        while len(body) < length:
            body += self._socket.recv(65536)
        taken = 1e3 * (time.perf_counter() - start)
        if head.split()[1] not in (b"200", b"201"):
            raise RuntimeError(f"{head.split()[1]}: {body[:200]}")
        return taken, body


def request(path, body=None):
    """The bytes of one HTTP request."""
    content = b"" if body is None else json.dumps(body).encode()
    method = "GET" if body is None else "POST"
    return (f"{method} /collections{path} HTTP/1.1\r\nHost: localhost\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(content)}\r\n\r\n"
            ).encode() + content  # fmt: skip


def searches(name, queries):
    return [request(f"/{name}/search", {"vector": q.tolist(), "k": K}) for q in queries]


def make_collections(folder, ds):
    for n in NS:
        for index in INDEXES:
            engine = VectorForge.create(DIM)
            engine.insert(np.arange(n), ds.vectors[:n])
            if index != "flat":
                engine.build(index)
            engine.save(folder / f"{index}{n}")


def median(times):
    return float(np.median(times))


# --- 1. one search, directly and through HTTP -------------------------------------------------------


def latency(folder, queries):
    """The two take turns in blocks of 50 queries, so that both see the same processor."""
    rows = []
    engines = {(index, n): VectorForge.load(folder / f"{index}{n}") for index in INDEXES for n in NS}
    bodies = [json.dumps({"vector": q.tolist(), "k": K}) for q in queries]
    reading = []
    for body in bodies:
        start = time.perf_counter()
        Query(**json.loads(body))
        reading.append(1e3 * (time.perf_counter() - start))
    with serving(folder) as port:
        client = Client(port)
        empty = [client.ask(request(""))[0] for _ in range(300)]
        for (index, n), engine in engines.items():
            requests, direct, through = searches(f"{index}{n}", queries), [], []
            for i in range(20):
                engine.search(queries[i], K)
                client.ask(requests[i])
            for block in range(0, len(queries), 50):
                expected = []
                for q in queries[block : block + 50]:
                    start = time.perf_counter()
                    expected.append(engine.search(q, K))
                    direct.append(1e3 * (time.perf_counter() - start))
                for r, hits in zip(requests[block : block + 50], expected, strict=True):
                    taken, body = client.ask(r)
                    through.append(taken)
                    if [(h["id"], h["distance"]) for h in json.loads(body)["hits"]] != hits:
                        raise RuntimeError(f"{index}: HTTP gave another answer")
            rows.append({"index": index, "n": n, "direct_ms": median(direct),
                         "http_ms": median(through), "http_p95_ms": np.percentile(through, 95),
                         "added_ms": median(through) - median(direct),
                         "times_as_long": median(through) / median(direct),
                         "read_json_ms": median(reading), "empty_request_ms": median(empty)})  # fmt: skip
            print(f"  {INDEXES[index]:12}{n:>8,}: direct {median(direct):6.3f} ms, "
                  f"HTTP {median(through):6.3f} ms", flush=True)  # fmt: skip
    return rows


# --- 2. search places ---------------------------------------------------------------------------------


def hammer(port, requests, clients, seconds):
    """`clients` threads that send one request after another. Returns the times and the seconds."""
    os.sched_setaffinity(0, CLIENT_CPUS)
    ready = threading.Barrier(clients)

    def work(number):
        client = Client(port)
        for i in range(3):
            client.ask(requests[(number + i) % len(requests)])
        ready.wait()
        begin, times = time.perf_counter(), []
        while time.perf_counter() - begin < seconds:
            times.append(client.ask(requests[(number * 37 + len(times)) % len(requests)])[0])
        return times, time.perf_counter() - begin

    with ThreadPoolExecutor(clients) as pool:
        parts = list(pool.map(work, range(clients)))
    return [t for times, _ in parts for t in times], max(lasted for _, lasted in parts)


def search_places(folder, queries, pool):
    settings = [(places, 1) for places in PLACES] + [(4, len(ALL_CPUS))]
    found = {}
    for _ in range(ROUNDS):
        for places, blas in settings:
            env = {"OPENBLAS_NUM_THREADS": str(blas)}
            with serving(folder, places, SERVER_CPUS, **env) as port:
                for index in INDEXES if blas == 1 else ["flat"]:
                    requests = searches(f"{index}{N}", queries[:200])
                    each = CLIENTS // CLIENT_PROCESSES
                    parts = pool.starmap(hammer, [(port, requests, each, SECONDS)] * CLIENT_PROCESSES)
                    times = [t for part, _ in parts for t in part]
                    qps = sum(len(part) / lasted for part, lasted in parts)
                    found.setdefault((index, places, blas), []).append(
                        (qps, median(times), np.percentile(times, 95)))  # fmt: skip
    rows = []
    for (index, places, blas), runs in sorted(found.items()):
        qps, middle, p95 = np.median(runs, axis=0)
        rows.append({"index": index, "n": N, "places": places, "blas_threads": blas,
                     "clients": CLIENTS, "qps": qps, "qps_min": min(r[0] for r in runs),
                     "qps_max": max(r[0] for r in runs), "median_ms": middle, "p95_ms": p95})  # fmt: skip
        print(f"  {INDEXES[index]:12}{places:>3} places, OpenBLAS {blas:>2}: {qps:7,.0f} per second, "
              f"median {middle:6.1f} ms", flush=True)  # fmt: skip
    return rows


# --- 3. and 4. searches during an insert or a build ------------------------------------------------------


class Searcher(threading.Thread):
    """One client that searches without a pause, and notes when each search began and ended."""

    def __init__(self, port, requests):
        super().__init__()
        self._client, self._requests, self._stop_now = Client(port), requests, threading.Event()
        self.times = []
        self.start()

    def run(self):
        while not self._stop_now.is_set():
            request_ = self._requests[len(self.times) % len(self._requests)]
            begin = time.perf_counter()
            taken, _ = self._client.ask(request_)
            self.times.append((begin, begin + 1e-3 * taken))

    def stop(self):
        self._stop_now.set()
        self.join()

    def during(self, begin, end):
        """ms of every search that was running at some moment between begin and end."""
        return [1e3 * (e - b) for b, e in self.times if b < end and e > begin]


def change_row(index, change, begin, end, searcher, before):
    times = searcher.during(begin, end)
    return {"index": index, "n": N, "change": change, "change_ms": 1e3 * (end - begin),
            "searches": len(times), "median_ms": median(times),
            "p95_ms": float(np.percentile(times, 95)), "longest_ms": max(times),
            "usual_ms": before}  # fmt: skip


def changes(folder, ds, queries):
    rows = []
    batches = ds.vectors[N:].reshape(INSERTS, BATCH, DIM)
    with serving(folder) as port:
        client = Client(port)
        client.ask(request("", {"name": "other", "dim": DIM}))
        for index in ("flat", "hnsw"):
            name = f"{index}{N}"
            searcher = Searcher(port, searches(name, queries[:200]))
            time.sleep(0.5)
            now = time.perf_counter()
            usual = median(searcher.during(now - 0.4, now))
            for target, label in (("other", "insert into another collection"), (name, "insert")):
                for number, batch in enumerate(batches):
                    insert = request(f"/{target}/vectors", {"vectors": batch.tolist()})
                    begin = time.perf_counter()
                    client.ask(insert)
                    end = time.perf_counter()
                    time.sleep(0.1)  # a search that waited has ended by now
                    first = target == name and number == 0  # it has to make room: see Index.load
                    kind = "first insert after the start" if first else label
                    rows.append(change_row(index, kind, begin, end, searcher, usual))
            searcher.stop()
        name = f"flat{N}"
        searcher = Searcher(port, searches(name, queries[:200]))
        time.sleep(0.5)
        now = time.perf_counter()
        usual = median(searcher.during(now - 0.4, now))
        begin = time.perf_counter()
        client.ask(request(f"/{name}/build", {"index": "hnsw"}))
        end = time.perf_counter()
        time.sleep(0.1)
        rows.append(change_row("flat", "building HNSW", begin, end, searcher, usual))
        searcher.stop()
    engine = VectorForge.load(folder / name)
    engine.insert(np.arange(N, N + INSERTS * BATCH), ds.vectors[N:])
    start = time.perf_counter()
    engine.build("hnsw")
    rows.append({**dict.fromkeys(rows[-1]), "index": "flat", "n": N,
                 "change": "building HNSW, direct call",
                 "change_ms": 1e3 * (time.perf_counter() - start)})  # fmt: skip
    return rows


# --- 5. the very first search ------------------------------------------------------------------------------


def first_search(folder, queries):
    rows = []
    with tempfile.TemporaryDirectory() as empty:
        for label, warm, env in (
            ("warm-up", True, {}),
            ("no warm-up", False, {}),
            ("no warm-up, nothing compiled yet", False, {"NUMBA_CACHE_DIR": empty}),
        ):
            with serving(folder, warm=warm, **env) as port:
                time.sleep(0.3)
                client = Client(port)
                times = [client.ask(r)[0] for r in searches(f"hnsw{NS[0]}", queries[:20])]
            rows.append({"start": label, "first_ms": times[0], "later_ms": median(times[1:])})
            print(f"  {label:34} first {times[0]:8.1f} ms, later {median(times[1:]):.1f} ms", flush=True)
    return rows


# --- reporting ------------------------------------------------------------------------------------------------


def report(latencies, places, changed, firsts):
    print("\nOne client, median ms per search:")
    print("| index | N | direct | HTTP | added | times as long |\n|---|---:|---:|---:|---:|---:|")
    for r in latencies:
        print(f"| {INDEXES[r['index']]} | {r['n']:,} | {r['direct_ms']:.3f} | {r['http_ms']:.3f} | "
              f"{r['added_ms']:.2f} | {r['times_as_long']:.1f}x |")  # fmt: skip
    r = latencies[0]
    print(f"An empty request (GET /collections): {r['empty_request_ms']:.3f} ms. Reading and "
          f"checking the JSON of a query: {r['read_json_ms']:.3f} ms.")  # fmt: skip
    print(f"\n{CLIENTS} clients, N = {N:,}: searches per second (median ms of one):")
    print("| search places | " + " | ".join(INDEXES.values()) + " |\n|---:|" + "---:|" * len(INDEXES))
    for p in PLACES:
        cells = [pick(places, index=i, places=p, blas_threads=1)[0] for i in INDEXES]
        print(f"| {p} | " + " | ".join(f"{c['qps']:,.0f} ({c['median_ms']:.0f} ms)" for c in cells) + " |")
    many = next(r for r in places if r["blas_threads"] != 1)
    print(f"Brute force, 4 places, OpenBLAS with {many['blas_threads']} threads: {many['qps']:,.0f}")
    print(f"\nSearches during a change, N = {N:,}, one client, ms (medians over the repeats):")
    print("| index | change | it takes | usual search | median during it | longest | longest of all |\n"
          "|---|---|---:|---:|---:|---:|---:|")  # fmt: skip
    for index, change in dict.fromkeys((r["index"], r["change"]) for r in changed):
        group = pick(changed, index=index, change=change)
        if group[0]["searches"] is None:
            print(f"| {INDEXES[index]} | {change} | {group[0]['change_ms']:,.0f} | | | | |")
            continue
        m = {key: median([r[key] for r in group])
             for key in ("change_ms", "usual_ms", "median_ms", "longest_ms")}  # fmt: skip
        print(f"| {INDEXES[index]} | {change} | {m['change_ms']:,.0f} | {m['usual_ms']:.1f} | "
              f"{m['median_ms']:.1f} | {m['longest_ms']:.0f} | "
              f"{max(r['longest_ms'] for r in group):.0f} |")  # fmt: skip
    print("\nThe first HNSW search of a new server, ms:\n| start | first | later |\n|---|---:|---:|")
    for r in firsts:
        print(f"| {r['start']} | {r['first_ms']:,.0f} | {r['later_ms']:.1f} |")


STYLE = {"flat": ("#8a8f98", "D"), "ivf": ("#f47230", "s"), "hnsw": ("#257de0", "o")}


def plot(latencies, places, changed, path, machine):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    one, many, pause = axes
    rows = [r for n in NS for r in pick(latencies, n=n)]
    y = [i + 0.5 * (i // len(INDEXES)) for i in range(len(rows))]
    one.barh(y, [r["direct_ms"] for r in rows], color="#257de0", height=0.6, edgecolor="white")
    one.barh(y, [r["added_ms"] for r in rows], left=[r["direct_ms"] for r in rows], color="#c9d3e0",
             height=0.6, edgecolor="white")  # fmt: skip
    for at, r in zip(y, rows, strict=True):
        one.annotate(f"{r['http_ms']:.2f} ms = {r['times_as_long']:.1f}x", (r["http_ms"], at), (4, 0),
                     textcoords="offset points", va="center", fontsize=8.5, color=TEXT)  # fmt: skip
    one.set_yticks(y, [f"{INDEXES[r['index']]}, {r['n'] // 1000}K" for r in rows])
    one.invert_yaxis()
    one.margins(x=0.38)
    one.set_title("one client: the search itself (blue)\nand what HTTP adds (grey)", fontsize=10,
                  color=TEXT)  # fmt: skip
    one.set_xlabel("ms per search (less is better)", color=TEXT)
    for index, (color, marker) in STYLE.items():
        found = pick(places, index=index, blas_threads=1)
        found.sort(key=lambda r: r["places"])
        many.plot(range(len(found)), [r["qps"] for r in found], **line(color, marker, INDEXES[index]))
    many.set_xticks(range(len(PLACES)), [str(p) for p in PLACES])
    many.set_ylim(0)
    many.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    many.set_title(f"{CLIENTS} clients at once, N = {N:,}", fontsize=10, color=TEXT)
    many.set_xlabel("searches that may run at the same time", color=TEXT)
    many.set_ylabel("searches per second (more is better)", color=TEXT)
    bars = [("no change", "usual_ms", "insert"),
            (f"insert {BATCH:,} into\nanother collection", "longest_ms",
             "insert into another collection"),
            (f"insert {BATCH:,}", "longest_ms", "insert")]  # fmt: skip
    for shift, index in ((-0.2, "flat"), (0.2, "hnsw")):
        values = [median([r[key] for r in pick(changed, index=index, change=change)])
                  for _, key, change in bars]  # fmt: skip
        places_ = [i + shift for i in range(len(bars))]
        pause.bar(places_, values, width=0.36, color=STYLE[index][0])
        for at, value in zip(places_, values, strict=True):
            pause.annotate(f"{value:.0f}" if value >= 10 else f"{value:.1f}", (at, value), (0, 3),
                           textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)  # fmt: skip
    pause.set_xticks(range(len(bars)), [label for label, _, _ in bars], fontsize=8.5)
    pause.margins(y=0.12)
    pause.set_title(f"the longest search during an insert, N = {N:,}", fontsize=10, color=TEXT)
    pause.set_ylabel("ms (less is better)", color=TEXT)
    finish(fig, axes, "The REST API against direct calls (clustered data)",
           f"D = {DIM}, k = {K}, one seed ({SEED}), server and clients on the same computer. "
           f"Left and right: 4 search places.\nMachine: {machine}", path, columns=3)  # fmt: skip


def main():
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    files = [results / f"api_{name}.csv" for name in ("latency", "places", "changes", "first")]
    machine = machine_info()
    if "--replot" not in sys.argv[1:]:
        start = time.perf_counter()
        print(f"Machine: {machine}")
        ds = make_clustered(N + INSERTS * BATCH, DIM, n_queries=500, seed=SEED)
        with (
            tempfile.TemporaryDirectory() as folder,
            multiprocessing.get_context("spawn").Pool(CLIENT_PROCESSES) as pool,
        ):
            folder = Path(folder)
            make_collections(folder, ds)
            print(f"collections made ({time.perf_counter() - start:.0f} s)")
            tables = [
                latency(folder, ds.queries),
                search_places(folder, ds.queries, pool),
                changes(folder, ds, ds.queries),
                first_search(folder, ds.queries),
            ]
        for found, file in zip(tables, files, strict=True):
            save_csv(found, file)
        print(f"\nTotal {time.perf_counter() - start:.0f} s")
    latencies, places, changed, firsts = [load_csv(file) for file in files]  # what was saved
    report(latencies, places, changed, firsts)
    plot(latencies, places, changed, plots / "api.png", machine)
    print(f"\nTables from {', '.join(f.name for f in files)} in {results}, api.png in {plots}")


if __name__ == "__main__":
    main()
