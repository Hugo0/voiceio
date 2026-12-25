"""Base protocol and types for text injection backends."""
from __future__ import annotations

import subprocess
from typing import Protocol, runtime_checkable

from voiceio.backends import ProbeResult
from voiceio.safelog import SystemProblem
from voiceio.typers import modifier_guard

__all__ = ["ProbeResult", "TyperBackend", "StreamingTyper", "KeystrokeTyper",
           "HelperError", "Undelivered", "describe_error", "maybe_typed", "run_helper"]

# A helper that takes longer hangs (its daemon or the display is gone).
# xdotool and ydotool need 12 to 25 ms for a character.
HELPER_SECS = 10.0
HELPER_CHAR_SECS = 0.05


class Undelivered(SystemProblem):
    """The text did not arrive, or perhaps not all of it, and another typer
    must not try: it would do no better, or type the start of it again."""


class HelperError(subprocess.CalledProcessError):
    """A typing helper failed. Names the tool, the operation and the exit
    status, and nothing else: no argv, no stdin, no output, which can hold
    the dictated text and end up in a log line or a traceback.

    A CalledProcessError, so callers that count helper failures (the
    streaming session) still see one; ``returncode`` is None on a timeout.
    """

    def __init__(self, tool: str, op: str, returncode: int | None):
        super().__init__(returncode if returncode is not None else -1, [tool, op])
        self.returncode = returncode
        self.tool, self.op = tool, op

    def __str__(self) -> str:
        if self.returncode is None:
            return f"{self.tool} {self.op} timed out"
        return f"{self.tool} {self.op} failed (exit status {self.returncode})"


def maybe_typed(e: Exception) -> bool:
    """A helper reached its time limit: part of the text may have arrived."""
    return (isinstance(e, subprocess.TimeoutExpired)
            or isinstance(e, HelperError) and e.returncode is None and e.op != "copy")


def describe_error(e: BaseException) -> str:
    """An exception from a typer, safe to log: no argv, input or output.

    A raw CalledProcessError or TimeoutExpired prints its whole argv, which
    is the dictated text for a helper that takes it as an argument.
    """
    if isinstance(e, (HelperError, SystemProblem)):
        return str(e)
    if isinstance(e, subprocess.CalledProcessError):
        return f"{_tool(e.cmd)} failed (exit status {e.returncode})"
    if isinstance(e, subprocess.TimeoutExpired):
        return f"{_tool(e.cmd)} timed out"
    if isinstance(e, OSError):
        return f"{type(e).__name__} (errno {e.errno})"
    return type(e).__name__


def _tool(cmd) -> str:
    if isinstance(cmd, (list, tuple)) and cmd:
        return str(cmd[0])
    return str(cmd).split(" ", 1)[0] if cmd else "helper"


def run_helper(cmd: list[str], op: str, *, input: bytes | None = None) -> None:
    """Run a typing helper; on failure raise a HelperError with nothing in
    it that came from ``cmd`` past the tool name, or from ``input``.

    ``from None``: the original exception, which carries the full argv,
    would otherwise be printed as the context of every logged traceback.
    """
    try:
        subprocess.run(cmd, input=input, check=True, capture_output=True,
                       timeout=HELPER_SECS + HELPER_CHAR_SECS * len(input or b""))
    except subprocess.CalledProcessError as e:
        raise HelperError(cmd[0], op, e.returncode) from None
    except subprocess.TimeoutExpired:
        raise HelperError(cmd[0], op, None) from None


@runtime_checkable
class TyperBackend(Protocol):
    """Protocol for text injection backends."""

    name: str

    def probe(self) -> ProbeResult:
        """Check if this backend can work on the current system."""
        ...

    def type_text(self, text: str) -> None:
        """Type text at the current cursor position."""
        ...

    def delete_chars(self, n: int) -> None:
        """Delete n characters before cursor."""
        ...


@runtime_checkable
class StreamingTyper(TyperBackend, Protocol):
    """Extended protocol for backends that support preedit-based streaming."""

    def update_preedit(self, text: str) -> None:
        """Show text as preedit preview (can be freely replaced)."""
        ...

    def commit_text(self, text: str) -> None:
        """Clear preedit and commit final text."""
        ...

    def clear_preedit(self) -> None:
        """Clear preedit without committing."""
        ...


class KeystrokeTyper:
    """Base of the typers that synthesize key events, unlike IBus and fcitx
    which commit text. A modifier still held from the stop hotkey would turn
    those events into shortcuts, so every type and delete waits it out first.
    """

    def type_text(self, text: str) -> None:
        if text:
            modifier_guard.wait_for_release()
            self._type(text)

    def wait_ready(self) -> None:
        modifier_guard.wait_for_release()

    def delete_chars(self, n: int, *, waited: bool = False) -> None:
        """`waited`: the caller has just called wait_ready() itself."""
        if n > 0:
            if not waited:
                self.wait_ready()
            self._delete(n)

    def _type(self, text: str) -> None:
        raise NotImplementedError

    def _delete(self, n: int) -> None:
        raise NotImplementedError
