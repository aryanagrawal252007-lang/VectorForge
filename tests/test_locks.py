"""Who may come in, who has to wait, and that nobody waits forever."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from vectorforge.locks import Busy, ChangeGate, ReadWriteLock

LONG = 10  # seconds: more than any step below needs, so reaching it means "stuck"
SHORT = 0.05  # long enough for a thread to come in if nothing stops it


class Visitor:
    """A thread that enters `lock()`, notes its name in `log`, and stays until `leave`."""

    def __init__(self, name, lock, log):
        self.inside, self._leave, self.error = threading.Event(), threading.Event(), None

        def run():
            try:
                with lock():
                    log.append(name)
                    self.inside.set()
                    assert self._leave.wait(LONG)
            except Busy as error:
                self.error = error

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def came_in(self):
        return self.inside.wait(LONG)

    def waits(self):
        return not self.inside.wait(SHORT)

    def leave(self):
        self._leave.set()
        self._thread.join(LONG)
        assert not self._thread.is_alive()


# --- ReadWriteLock -----------------------------------------------------------------------


def test_readers_share_the_lock():
    lock, log = ReadWriteLock(), []
    a, b = Visitor("a", lock.read, log), Visitor("b", lock.read, log)
    assert a.came_in() and b.came_in()  # both are inside now
    a.leave()
    b.leave()


def test_a_writer_is_alone():
    lock, log = ReadWriteLock(), []
    writer = Visitor("writer", lock.write, log)
    assert writer.came_in()
    reader, other = Visitor("reader", lock.read, log), Visitor("other", lock.write, log)
    assert reader.waits() and other.waits()
    writer.leave()
    assert reader.came_in() and other.waits()  # the reader keeps the other writer out
    reader.leave()
    assert other.came_in()
    other.leave()


def test_the_example_in_the_docstring():
    """A searches, W wants to insert, B wants to search, X wants to insert: A, W, B, X."""
    lock, log = ReadWriteLock(), []
    a = Visitor("A", lock.read, log)
    assert a.came_in()
    w = Visitor("W", lock.write, log)
    assert w.waits()
    b = Visitor("B", lock.read, log)
    assert b.waits()  # only a reader is inside, but a writer came first
    x = Visitor("X", lock.write, log)
    assert x.waits()
    a.leave()
    # W or X goes next: the lock promises no order among writers (the ChangeGate lets only one come
    # here at a time). Whoever it is, B is next.
    first, second = (w, x) if w.inside.wait(LONG / 10) else (x, w)
    assert first.came_in() and b.waits()
    first.leave()
    assert b.came_in() and second.waits()
    b.leave()
    assert second.came_in()
    second.leave()
    assert log[0] == "A" and log[2] == "B"


@pytest.mark.parametrize("busy, patient", [("read", "write"), ("write", "read")])
def test_nobody_is_kept_out_forever(busy, patient):
    """Six threads come back again and again without a gap, and one of the other kind still gets
    in. (Reader first or writer first, always, would fail one of the two.)"""
    lock, stop = ReadWriteLock(), threading.Event()

    def again_and_again():
        while not stop.is_set():
            with getattr(lock, busy)():
                time.sleep(0.001)

    with ThreadPoolExecutor(6) as pool:
        crowd = [pool.submit(again_and_again) for _ in range(6)]
        time.sleep(SHORT)
        visitor = Visitor("patient", getattr(lock, patient), [])
        got_in = visitor.inside.wait(2)
        stop.set()
        visitor.leave()
        for thread in crowd:
            thread.result(LONG)
    assert got_in


def test_the_lock_is_given_back_after_an_error():
    lock = ReadWriteLock()
    for side in (lock.read, lock.write):
        with pytest.raises(KeyError), side():
            raise KeyError
    visitor = Visitor("later", lock.write, [])
    assert visitor.came_in()
    visitor.leave()


def test_nobody_sees_half_a_change():
    """Writers change two numbers one after the other; readers must always find them equal."""
    lock, pair, wrong = ReadWriteLock(), [0, 0], []

    def write():
        for _ in range(300):
            with lock.write():
                pair[0] += 1
                time.sleep(0)  # invites other threads to run right here
                pair[1] += 1

    def read():
        for _ in range(300):
            with lock.read():
                first = pair[0]
                time.sleep(0)
                if first != pair[1]:
                    wrong.append((first, pair[1]))

    with ThreadPoolExecutor(8) as pool:
        for job in [pool.submit(work) for work in (write, read) * 4]:
            job.result(LONG)
    assert not wrong
    assert pair == [1200, 1200]


# --- ChangeGate --------------------------------------------------------------------------


def test_changes_take_turns():
    gate, log = ChangeGate(), []
    first = Visitor("first", gate.turn, log)
    assert first.came_in()
    second = Visitor("second", gate.turn, log)
    assert second.waits()
    first.leave()
    assert second.came_in()
    second.leave()
    assert log == ["first", "second"]


def test_a_long_change_refuses_the_others_also_those_who_were_waiting():
    gate, log = ChangeGate(), []
    first = Visitor("first", gate.turn, log)
    assert first.came_in()
    # The build and the insert both wait for `first`. Either may be next, so try until it is the
    # build: then the insert, which began to wait first, must not wait on.
    insert = Visitor("insert", gate.turn, log)
    build = Visitor("build", lambda: gate.turn(long="a build"), log)
    assert insert.waits() and build.waits()
    assert gate.long is None
    first.leave()
    if insert.inside.wait(SHORT):  # the insert was next: let it finish, then the build starts
        insert.leave()
    else:
        assert build.came_in()
        insert.leave()
        assert str(insert.error) == "a build is running"
    assert build.came_in()
    assert gate.long == "a build"
    with pytest.raises(Busy, match="a build is running"), gate.turn():
        pass
    with pytest.raises(Busy, match="a build is running"), gate.turn(long="another build"):
        pass
    build.leave()
    assert gate.long is None
    with gate.turn():  # open again
        pass


def test_the_ones_who_wait_are_woken_when_a_long_change_starts():
    """The same without luck: 20 wait, one of them is the build. Whenever its turn comes, all who
    still wait are refused at once, although the build has not ended."""
    gate, log = ChangeGate(), []
    first = Visitor("first", gate.turn, log)
    assert first.came_in()
    build_ends, results = threading.Event(), []

    def insert():
        try:
            with gate.turn():
                results.append("done")
        except Busy:
            results.append("refused")

    def build():
        with gate.turn(long="a build"):
            assert build_ends.wait(LONG)

    builder = threading.Thread(target=build, daemon=True)
    inserts = [threading.Thread(target=insert, daemon=True) for _ in range(20)]
    for thread in [*inserts[:10], builder, *inserts[10:]]:
        thread.start()
    time.sleep(SHORT)
    first.leave()
    for thread in inserts:  # all of them end while the build is still running
        thread.join(LONG)
        assert not thread.is_alive()
    assert builder.is_alive() and gate.long == "a build"
    assert len(results) == 20
    build_ends.set()
    builder.join(LONG)


def test_the_gate_opens_again_after_an_error():
    gate = ChangeGate()
    for long in (None, "a build"):
        with pytest.raises(KeyError), gate.turn(long=long):
            raise KeyError
    with gate.turn():
        pass
