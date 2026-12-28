"""Saved indexes: a folder with header.json and one .npy file per array.

    my_index/
      header.json      format, version, index type, dim, metric, count, params, names of the arrays
      vectors.npy      the array's bytes as they are in memory, after a short header of NumPy's
      ids.npy          ...
      metadata.npy     only if there is metadata: the bytes of a SQLite database

This module knows files, not indexes: each index decides which arrays and settings describe it
(its `save`) and how to rebuild itself from them (its `load`).

No pickle anywhere: unpickling a file can run any code that was hidden in it. Arrays are written
and read with allow_pickle=False, and the header is JSON.

Replacing a saved index. A folder cannot be renamed onto one that has files in it, so this takes
two renames, and the program can die between any two steps (names for an index called `idx`):

    1. write everything into .idx.vectorforge-new, the header last     idx is the old index
    2. rename idx to .idx.vectorforge-old                              idx is missing
    3. rename .idx.vectorforge-new to idx                              idx is the new index
    4. delete .idx.vectorforge-old

At every moment one complete index is on the disk. If the program dies between 2 and 3, `idx` is
missing: loading then reads .idx.vectorforge-old and warns, and the next save puts it back first.
Loading itself never changes the disk. Only one program at a time may save to a path, and none
should load from it meanwhile.
"""

import json
import os
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

import numpy as np

FORMAT = "vectorforge-index"
# Raise it whenever older code would misread the files. 2: rows can be deleted (id -1), which
# version 1 does not know. 3: there can be metadata, which older code would drop at its next save
# without a word. Files of older versions mean the same as before, so all can be read.
VERSION = 3
READABLE = (1, 2, 3)
HEADER = "header.json"
METADATA = "metadata"  # the one array that belongs to the engine and not to the index


class IndexFileError(ValueError):
    """A folder cannot be read, or must not be replaced, as a saved index. The message says why."""


# --- where the files are -------------------------------------------------------------------


def _places(path: str | Path) -> tuple[Path, Path, Path]:
    """(the index folder, the new copy while it is written, the old copy while it is replaced).

    The copies are next to the folder, because a rename only works within one disk. resolve()
    follows a link, so that the folder it points to is replaced and not the link.
    """
    target = Path(path).resolve()
    if not target.name:
        raise IndexFileError(f"{target} cannot be an index folder")
    copies = (target.with_name(f".{target.name}.vectorforge-{which}") for which in ("new", "old"))
    return target, *copies


def _is_index(folder: Path) -> bool:
    """The header is written last and deleted first, so with it the folder is complete."""
    return (folder / HEADER).is_file()


def _find(path: str | Path) -> Path:
    """The folder to read: `path`, or the old copy if a save died between its two renames."""
    target, _, old = _places(path)
    if _is_index(target):
        return target
    if _is_index(old):
        warnings.warn(
            f"a save to {target} was interrupted, so the index from before that save is used. "
            f"It is in {old}; the next save to {target} puts it back first.",
            stacklevel=4,
        )
        return old
    if target.exists():
        raise IndexFileError(f"{target} is not a saved index: it has no {HEADER}")
    raise IndexFileError(f"there is no saved index at {target}")


# --- writing -------------------------------------------------------------------------------


def _sync(file: IO) -> None:
    """Wait until the file's bytes are on the disk, not only in the system's memory (the page
    cache). Without this a power cut could leave a renamed folder with incomplete files."""
    file.flush()
    os.fsync(file.fileno())


def _sync_folder(folder: Path) -> None:
    """The same for a folder's list of names, which is what a rename changes."""
    if os.name == "nt":
        return  # Windows cannot open a folder
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _delete(folder: Path) -> None:
    """Delete one of our own folders: the header, the .npy files, then the empty folder.

    Never a whole tree: if anything else is in there, rmdir refuses and raises OSError. The
    header goes first, so that a half-deleted folder is never taken for an index.
    """
    if not folder.exists():
        return
    (folder / HEADER).unlink(missing_ok=True)
    for file in folder.glob("*.npy"):
        file.unlink()
    folder.rmdir()


def _check_replaceable(target: Path) -> None:
    """Refuse a path that holds anything `save` did not write: replacing it would delete it."""
    if not target.exists():
        return
    if not target.is_dir():
        raise IndexFileError(f"{target} is a file; an index is saved as a folder")
    names = {entry.name for entry in target.iterdir()}
    if not names:
        return
    if HEADER not in names:
        raise IndexFileError(f"{target} has files in it but is no saved index: not replacing it")
    ours = {HEADER} | {f"{name}.npy" for name in _read_header(target)["arrays"]}
    if names - ours:
        raise IndexFileError(
            f"{target} also holds files that are not part of the index, and replacing it would "
            f"delete them: {sorted(names - ours)[:5]}"
        )


def _plain(value: object) -> int:
    """For json.dumps, which knows Python's int but not NumPy's (a seed can be either)."""
    if isinstance(value, np.integer):
        return int(value)
    raise ValueError(f"cannot write {value!r} to {HEADER}")


def save_folder(
    path: str | Path,
    header: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    metadata: np.ndarray | None = None,
) -> None:
    """Write a header and arrays to the folder `path`, replacing an index saved there before.

    `metadata` is one more array, so vectors and metadata always come from the same save.

    If this fails or the program dies, `path` still loads: as the index that was there before
    or, once the new one is in place, as the new one (see the top of this file). The old files
    are never written to, so an index that is memory-mapping them keeps working: on Linux and
    macOS, deleted files stay readable while they are mapped.
    O(bytes), plus the disk's time to confirm them.
    """
    if metadata is not None:
        arrays = {**arrays, METADATA: metadata}
    target, new, old = _places(path)
    _check_replaceable(target)
    if _is_index(old) and not _is_index(target):
        # An earlier save died between its two renames: first undo that. The old copy is the only
        # good one, so it must not be treated as a leftover.
        if target.exists():
            target.rmdir()  # an empty folder that somebody made since (checked above)
        old.rename(target)
    header = {"format": FORMAT, "version": VERSION, **header, "arrays": list(arrays)}
    text = json.dumps(header, indent=2, default=_plain)
    target.parent.mkdir(parents=True, exist_ok=True)
    _delete(new)  # left by a save that died while writing
    try:
        new.mkdir()
        for name, array in arrays.items():
            with open(new / f"{name}.npy", "wb") as file:
                np.save(file, array, allow_pickle=False)
                _sync(file)
        with open(new / HEADER, "w", encoding="utf-8") as file:
            file.write(text)
            _sync(file)
        _sync_folder(new)
        _delete(old)  # left by a save that died before it had deleted it
        replacing = target.exists()
        if replacing:
            target.rename(old)
        new.rename(target)
        _sync_folder(target.parent)  # both renames are on the disk before the old copy goes
    except BaseException:  # a full disk, no permission, Ctrl-C, ...
        if not target.exists() and _is_index(old):
            old.rename(target)
        _delete(new)
        raise
    if replacing:
        try:
            _delete(old)
        except OSError as error:  # the save itself has worked
            warnings.warn(f"saved, but could not delete the old copy {old}: {error}", stacklevel=3)


# --- reading -------------------------------------------------------------------------------


def _read_header(folder: Path) -> dict[str, Any]:
    file = folder / HEADER
    try:
        header = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:  # not JSON, or not even text
        raise IndexFileError(f"cannot read {file}: {error}") from error
    if not isinstance(header, dict) or header.get("format") != FORMAT:
        raise IndexFileError(f"{file} does not describe a VectorForge index")
    if header.get("version") not in READABLE:
        raise IndexFileError(
            f"{folder} was saved in format version {header.get('version')!r}, but this "
            f"VectorForge reads and replaces only versions {', '.join(map(str, READABLE))}"
        )
    names = header.get("arrays")
    # The names become file names: "../x" would lead out of the folder.
    if not (
        isinstance(names, list) and all(isinstance(n, str) and n.isidentifier() for n in names)
    ):
        raise IndexFileError(f"{file} is damaged: 'arrays' must be a list of array names")
    return header


def _read_array(file: Path, mmap: bool) -> np.ndarray:
    """One .npy file, read into memory or mapped (see Index.load)."""
    try:
        # "c" is copy-on-write: the array can be changed, but the file never is.
        array = np.load(file, mmap_mode="c" if mmap else None, allow_pickle=False)
    except FileNotFoundError:
        raise IndexFileError(f"{file} is missing") from None
    except MemoryError:
        raise  # not the file's fault: mmap=True may help
    except Exception as error:
        # Cut off, pickled, not a .npy file, ... NumPy reads a file's header as Python text, so
        # a damaged one can raise nearly anything, a SyntaxError or a TokenError for example.
        raise IndexFileError(f"cannot read {file}: {error}") from error
    return np.asarray(array)  # a plain array over the same memory instead of a np.memmap


def read_header(path: str | Path) -> dict[str, Any]:
    """The header of a saved index, for example to see its type before loading it."""
    return _read_header(_find(path))


def load_folder(
    path: str | Path, index_type: str, *, mmap: bool = False
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """(header, arrays) of a saved index of this type.

    Checks that the files are there and readable. What is in them is for the index to check,
    inside `rebuilding`: only it knows which shapes and values make sense.
    """
    folder = _find(path)
    header = _read_header(folder)
    if header.get("type") != index_type:
        raise IndexFileError(f"{folder} holds a {header.get('type')!r} index, not {index_type!r}")
    names = [name for name in header["arrays"] if name != METADATA]  # see load_metadata
    return header, {name: _read_array(folder / f"{name}.npy", mmap) for name in names}


def load_metadata(path: str | Path) -> np.ndarray | None:
    """The metadata saved with an index, or None if there was none. Never mapped."""
    folder = _find(path)
    if METADATA not in _read_header(folder)["arrays"]:
        return None
    data = _read_array(folder / f"{METADATA}.npy", mmap=False)
    if data.dtype != np.uint8 or data.ndim != 1:
        raise IndexFileError(f"{METADATA}.npy holds {data.dtype} {data.shape}, expected bytes")
    return data


def check_array(
    arrays: Mapping[str, np.ndarray], name: str, dtype: type, shape: tuple[int, ...]
) -> np.ndarray:
    """arrays[name], if it has this type and shape. A file cut off or taken from another index
    is caught here, before anything computes with it."""
    array = arrays[name]
    if array.dtype != dtype or array.shape != shape:
        raise ValueError(
            f"{name}.npy holds {array.dtype} {array.shape}, expected {np.dtype(dtype)} {shape}"
        )
    return array


@contextmanager
def rebuilding(path: str | Path) -> Iterator[None]:
    """Turn whatever a damaged header or array causes in this block into one clear error."""
    try:
        yield
    except KeyError as error:
        raise IndexFileError(f"{path} is damaged: {HEADER} has no {error}") from error
    except (TypeError, ValueError, OverflowError) as error:
        raise IndexFileError(f"{path} is damaged: {error}") from error
