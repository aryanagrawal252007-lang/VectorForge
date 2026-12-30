"""Two locks for a collection that several threads search and change at the same time.

ReadWriteLock  many searches at once, or one change alone
ChangeGate     one change at a time; during a long one (a build) the others are refused

Why two: a build only reads the old index and makes a new one next to it, so searches may go on for
its 15 seconds. But no other change may come in between, or it would be missing in the new index.
"Nobody else changes anything" and "nobody searches" are therefore two different promises.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager


class ReadWriteLock:
    """Many readers at the same time, or one writer alone. They take turns:

      - A writer that waits stops new readers from coming in. Otherwise searches that overlap
        without a gap would keep an insert out forever.
      - A writer that leaves lets in all readers that are waiting at that moment, before the next
        writer. Otherwise inserts without a gap would keep the searches out forever.

    So a reader waits for at most one writer, and a writer for the readers that are already in
    (plus, if several writers wait, for each other).

        search A   ████████
        insert W      waits ██████
        search B       waits      ████      came after W, so W goes first
        insert X         waits         ███  B was waiting when W left, so B goes before X

    Not reentrant: a thread that reads must not ask to read again. If a writer had come in between,
    each of the two would wait for the other.

    O(1) for each step. Waiting threads sleep and use no processor time.
    """

    def __init__(self) -> None:
        # A Condition is a lock plus a waiting room: wait() gives the lock back and sleeps until
        # notify_all(). It protects the four numbers below and is held only while they change.
        self._changed = threading.Condition()
        self._readers = 0  # inside now
        self._writing = False
        self._writers_waiting = 0
        self._readers_waiting = 0
        self._writes = 0  # finished so far: how a waiting reader sees that it was let in

    @contextmanager
    def read(self) -> Iterator[None]:
        with self._changed:
            if self._writing or self._writers_waiting:
                before = self._writes
                self._readers_waiting += 1
                # The writer that leaves counts us as a reader (see below), not we ourselves. If we
                # did it after waking up, the next writer could be faster and find nobody inside.
                self._changed.wait_for(lambda: self._writes != before)
            else:
                self._readers += 1
        try:
            yield
        finally:
            with self._changed:
                self._readers -= 1
                if self._readers == 0:
                    self._changed.notify_all()

    @contextmanager
    def write(self) -> Iterator[None]:
        with self._changed:
            self._writers_waiting += 1
            self._changed.wait_for(lambda: not self._writing and self._readers == 0)
            self._writers_waiting -= 1
            self._writing = True
        try:
            yield
        finally:
            with self._changed:
                self._writing = False
                self._writes += 1
                self._readers += self._readers_waiting
                self._readers_waiting = 0
                self._changed.notify_all()


class Busy(RuntimeError):
    """The change was refused, and nothing has happened. Send it again later."""


class ChangeGate:
    """One change at a time. The others wait, except during a long change: then they are refused.

    Why refuse: every waiting request holds one of the server's threads (40 in FastAPI). Fifty
    inserts that wait for a build of 15 seconds would hold all of them, and no search could start,
    although the lock allows it.

    A plain Lock cannot do this. Threads that began to wait before the build came would wait for
    all of it, if the build happens to get the lock first. Here they are refused too.
    """

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._taken = False
        self._long: str | None = None  # what the long change is, for the error message

    @property
    def long(self) -> str | None:
        """The long change that is running, or None."""
        return self._long

    @contextmanager
    def turn(self, long: str | None = None) -> Iterator[None]:
        """`with gate.turn():` around a change, `with gate.turn(long="a build"):` around a long
        one. Raises Busy during a long change of somebody else."""
        with self._changed:
            self._changed.wait_for(lambda: self._long is not None or not self._taken)
            if self._long is not None:
                raise Busy(f"{self._long} is running")
            # Those who still wait need no wake-up call here. The turn before ours has woken all of
            # them when it ended; they look again after us, find a long change, and are refused.
            self._taken, self._long = True, long
        try:
            yield
        finally:
            with self._changed:
                self._taken, self._long = False, None
                self._changed.notify_all()
