"""The stopped dictations until their texts are typed: one after the other, in
the order they were spoken, none lost when the system has no thread for it.

`next`, `to_undo` and `run` are called under the daemon's _hotkey_lock, so that
their order is the order of the key presses.
"""
from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections.abc import Callable

log = logging.getLogger(__name__)

# On top of what a decode may take: the text pipeline, and the typing.
EXTRA_SECS = 30.0


@dataclasses.dataclass
class Output:
    """A stopped dictation until its text is typed: the next one waits for it."""
    until: float   # but no longer than this (monotonic): its decode hangs
    rid: int
    done: threading.Event = dataclasses.field(default_factory=threading.Event)
    # Of `undoing`, what began before its stop. Not what came later: a paste-last
    # that waits for the health check comes after this one there.
    before: tuple[threading.Event, ...] = ()


class Outputs:
    def __init__(self, ended: Callable[[bool], None] = lambda last: None) -> None:
        """`ended` is called after each one; `last`: no other is left."""
        self._ended = ended
        self._lock = threading.Lock()
        self._running = 0
        self._unstarted: list[Callable[[], None]] = []
        self.last: Output | None = None     # of the last stop
        # Of the cancelled dictations, set once the words they had typed are
        # deleted, and of a paste-last, set once it is typed. No dictation types
        # anything before that, or the deletion of its own or their drafts would
        # hit it.
        self.undoing: tuple[threading.Event, ...] = ()

    @property
    def running(self) -> int:
        with self._lock:
            return self._running

    def run(self, target: Callable[..., None], *args) -> None:
        """Run what types a text, in its own thread. It counts from here, not
        from the thread's first step, or the typer could be swapped in between."""
        with self._lock:
            self._running += 1

        def run() -> None:
            try:
                target(*args)
            finally:
                with self._lock:
                    self._running -= 1
                    last = not self._running
                self._ended(last)
        try:
            threading.Thread(target=run, daemon=True).start()
        except RuntimeError:    # out of threads: the words must not be lost with it
            log.exception("No thread for finishing a dictation: the health check does it")
            with self._lock:
                self._unstarted.append(run)

    def run_unstarted(self) -> None:
        """What found no thread to run on, on this one."""
        while True:
            with self._lock:
                if not self._unstarted:
                    return
                run = self._unstarted.pop(0)
            run()

    def drain(self, secs: float) -> bool:
        """Wait until all are done; False when that takes longer than `secs`."""
        deadline = time.monotonic() + secs
        while time.monotonic() < deadline:
            self.run_unstarted()
            if not self.running:
                return True
            time.sleep(0.05)
        return False

    def to_undo(self) -> threading.Event:
        """One more for `undoing`; the caller sets it."""
        undone = threading.Event()
        self.undoing = (*(e for e in self.undoing if not e.is_set()), undone)
        return undone

    def before_new(self) -> tuple[threading.Event, ...]:
        """What a recording that begins now lets go first: it shows nothing
        until these are set."""
        return (*(() if self.last is None else (self.last.done,)), *self.undoing)

    def next(self, rid: int, decode_secs: float) -> tuple[Output | None, Output]:
        """For `in_turn`: the output this stop has to wait for, and its own."""
        prior = self.last
        if prior is not None and prior.done.is_set():
            prior = None
        start = max(time.monotonic(), prior.until if prior is not None else 0.0)
        self.last = Output(start + decode_secs + EXTRA_SECS, rid, before=self.undoing)
        return prior, self.last

    def in_turn(self, prior: Output | None, output: Output, cancelled: Callable[[], bool],
                finish: Callable[..., None], *args) -> None:
        """Finish a dictation after the one stopped before it, so that both are
        typed, in order. Their final decodes share one decoder: waiting for the
        whole of the first costs the second next to nothing."""
        try:
            if prior is not None and not prior.done.wait(max(0.0, prior.until - time.monotonic())):
                if cancelled():
                    prior.done.wait()   # it still needs the input source
                else:   # the first one to be typed wins (may_type)
                    log.warning("Previous dictation still not typed; finishing this one")
            for undone in output.before:
                undone.wait()
            finish(*args)
        finally:
            output.done.set()

    def after_prior(self, rid: int, then: Callable[[], None]) -> None:
        """Now, or when the last stop's output is done if that came before `rid`."""
        prior = self.last
        if prior is None or prior.rid >= rid or prior.done.is_set():
            then()
        else:
            threading.Thread(target=lambda: (prior.done.wait(), then()),
                             daemon=True, name="release-source").start()
