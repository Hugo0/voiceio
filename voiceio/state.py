"""Pure daemon state machine: explicit states, transition table, and ownership counters.

Zero I/O, zero desktop dependencies, zero locks (callers serialize under the
daemon's hotkey lock). Keeps state transitions, output-generation ownership,
input-source recording IDs, cancellation, and hotkey-mode decisions in one
authoritative, exhaustively testable module.
"""
from __future__ import annotations

import enum


class DaemonState(enum.Enum):
    IDLE = "idle"
    RECORDING = "recording"
    FINALIZING = "finalizing"
    ERROR = "error"


class DaemonEvent(enum.Enum):
    START = "start"
    STOP_STREAMING = "stop_streaming"
    STOP_IMMEDIATE = "stop_immediate"
    FINALIZE_DONE = "finalize_done"
    CANCEL = "cancel"
    DECODER_FAILED = "decoder_failed"
    RECOVER = "recover"


class ToggleAction(enum.Enum):
    RESUME = "resume"
    STOP = "stop"
    RECOVER_AND_START = "recover_and_start"
    START = "start"


class OutputDisposition(enum.Enum):
    """How a finishing finalizer or batch worker should handle its result."""

    CURRENT = "current"
    CANCELLED = "cancelled"
    SUPERSEDED = "superseded"


class InvalidTransition(RuntimeError):
    """Raised when a transition is attempted from an incompatible state."""


# Canonical finite state transition table. Every state mutation in the daemon
# passes through this table so illegal transitions cannot silently occur.
ALLOWED_TRANSITIONS: dict[tuple[DaemonState, DaemonEvent], DaemonState] = {
    (DaemonState.IDLE, DaemonEvent.START): DaemonState.RECORDING,
    (DaemonState.FINALIZING, DaemonEvent.START): DaemonState.RECORDING,
    (DaemonState.RECORDING, DaemonEvent.STOP_STREAMING): DaemonState.FINALIZING,
    (DaemonState.RECORDING, DaemonEvent.STOP_IMMEDIATE): DaemonState.IDLE,
    (DaemonState.FINALIZING, DaemonEvent.FINALIZE_DONE): DaemonState.IDLE,
    (DaemonState.RECORDING, DaemonEvent.CANCEL): DaemonState.IDLE,
    (DaemonState.FINALIZING, DaemonEvent.CANCEL): DaemonState.IDLE,
    (DaemonState.IDLE, DaemonEvent.CANCEL): DaemonState.IDLE,
    (DaemonState.ERROR, DaemonEvent.CANCEL): DaemonState.ERROR,
    (DaemonState.IDLE, DaemonEvent.DECODER_FAILED): DaemonState.ERROR,
    (DaemonState.FINALIZING, DaemonEvent.DECODER_FAILED): DaemonState.ERROR,
    (DaemonState.ERROR, DaemonEvent.DECODER_FAILED): DaemonState.ERROR,
    (DaemonState.RECORDING, DaemonEvent.DECODER_FAILED): DaemonState.RECORDING,
    (DaemonState.ERROR, DaemonEvent.RECOVER): DaemonState.IDLE,
}


def next_state(state: DaemonState, event: DaemonEvent) -> DaemonState:
    """Return the next state for `(state, event)`, or raise InvalidTransition."""
    target = ALLOWED_TRANSITIONS.get((state, event))
    if target is None:
        raise InvalidTransition(f"cannot apply {event.value!r} in state {state.value!r}")
    return target


class DaemonStateMachine:
    """Authoritative owner of the daemon's state and ownership counters.

    Two monotonic counters prevent cross-recording races:
    - ``generation`` (bumped on stop and output-cancel) numbers the finalizers.
      They write their output one after the other, in that order. One that
      hangs is overtaken: ``overtaken`` is the last generation that may write
      nothing any more, so a slow finalizer never stomps a newer take.
    - ``recording_id`` (bumped on start) pairs each IBus input-source claim and
      spool file with its release, so an older finalizer never releases a newer
      recording's claim.
    """

    def __init__(self) -> None:
        self.state: DaemonState = DaemonState.IDLE
        self.generation: int = 0
        self.overtaken: int = -1
        self.recording_id: int = 0
        self.cancelled: set[int] = set()
        self.waiting: set[int] = set()   # stopped, and still to be typed
        self.stop_announced: int = 0
        self.batch_generations: set[int] = set()

    @property
    def is_idle(self) -> bool:
        return self.state is DaemonState.IDLE

    @property
    def is_recording(self) -> bool:
        return self.state is DaemonState.RECORDING

    def _apply(self, event: DaemonEvent) -> DaemonState:
        self.state = next_state(self.state, event)
        return self.state

    def decide_toggle(self, *, has_pending_stop: bool) -> ToggleAction:
        """Exhaustively decide what a hotkey press should do in the current state."""
        if self.state is DaemonState.RECORDING:
            return ToggleAction.RESUME if has_pending_stop else ToggleAction.STOP
        if self.state is DaemonState.ERROR:
            return ToggleAction.RECOVER_AND_START
        if self.state in (DaemonState.IDLE, DaemonState.FINALIZING):
            return ToggleAction.START
        raise AssertionError(f"Unhandled state: {self.state!r}")

    def decide_release(
        self,
        *,
        held: tuple[float, int] | None,
        released_at: float,
        mode: str,
        hold_ms: int,
    ) -> bool:
        """True if releasing the hotkey should stop the current recording."""
        if held is None or mode == "toggle":
            return False
        pressed_at, rid = held
        if self.state is not DaemonState.RECORDING or self.recording_id != rid:
            return False
        if mode == "auto" and released_at - pressed_at < hold_ms / 1000:
            return False
        return True

    def begin_recording(self) -> int:
        """Transition IDLE/FINALIZING -> RECORDING and allocate a recording ID."""
        self._apply(DaemonEvent.START)
        self.recording_id += 1
        return self.recording_id

    def stop_recording(self, *, streaming: bool) -> tuple[int, int, bool]:
        """Transition RECORDING -> FINALIZING (streaming) or IDLE (immediate).

        Returns ``(generation, recording_id, already_announced)``.
        """
        rid = self.recording_id
        announced = self.stop_announced == rid
        self.stop_announced = 0
        self.generation += 1
        event = DaemonEvent.STOP_STREAMING if streaming else DaemonEvent.STOP_IMMEDIATE
        self._apply(event)
        return self.generation, rid, announced

    def finish_finalizing(self, gen: int) -> bool:
        """Transition FINALIZING -> IDLE if ``gen`` still owns the state.

        Returns True iff the transition happened (caller should clear tray
        processing indicator).
        """
        if self.generation == gen and self.state is DaemonState.FINALIZING:
            self._apply(DaemonEvent.FINALIZE_DONE)
            return True
        return False

    def cancel_recording(self) -> tuple[int, bool]:
        """Abandon an active recording (RECORDING -> IDLE).

        Returns ``(recording_id, was_stop_announced)``.
        """
        rid = self.recording_id
        announced = self.stop_announced == rid
        self.stop_announced = 0
        self._apply(DaemonEvent.CANCEL)
        return rid, announced

    def cancel_output(self) -> int:
        """Suppress the newest stop's output and return to IDLE if FINALIZING."""
        cancelled_gen = self.generation
        self.cancelled.add(cancelled_gen)
        self.waiting.discard(cancelled_gen)
        self.generation += 1
        if self.state is DaemonState.FINALIZING:
            self._apply(DaemonEvent.CANCEL)
        return cancelled_gen

    def claim(self, gen: int) -> bool:
        """``gen`` is typed now, if it still may be: whatever stopped before it
        and is not typed by now types nothing."""
        if not self.may_type(gen):
            return False
        self.overtaken = max(self.overtaken, gen - 1)
        return True

    def may_type(self, gen: int) -> bool:
        return gen > self.overtaken and gen not in self.cancelled

    def classify_final_output(self, gen: int) -> OutputDisposition:
        """Atomically classify a finishing generation (call under hotkey lock).

        Consumes ``gen`` from ``cancelled`` when present so cancelled entries
        never leak.
        """
        self.waiting.discard(gen)
        if gen in self.cancelled:
            self.cancelled.discard(gen)
            return OutputDisposition.CANCELLED
        if gen <= self.overtaken:
            return OutputDisposition.SUPERSEDED
        return OutputDisposition.CURRENT

    def on_decoder_failed(self) -> bool:
        """Enter ERROR unless actively recording. Returns True if entered ERROR."""
        if self.state is DaemonState.RECORDING:
            return False
        self._apply(DaemonEvent.DECODER_FAILED)
        return True

    def on_recovered(self) -> None:
        """Transition ERROR -> IDLE after decoder recovery succeeds."""
        self._apply(DaemonEvent.RECOVER)

    def begin_batch(self, gen: int) -> None:
        self.batch_generations.add(gen)

    def end_batch(self, gen: int) -> None:
        self.batch_generations.discard(gen)

    @property
    def has_cancellable_batch(self) -> bool:
        """True iff the current generation has an in-flight batch decode."""
        return self.generation in self.batch_generations
