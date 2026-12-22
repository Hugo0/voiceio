"""Log formatting that never writes what you said.

An exception's message can quote dictated text: a server echoes the request, a
library prints the value it choked on, a helper's error shows its argv. The
logs are read by people helping with a bug and shared, so tracebacks keep the
exception type and every file and line, and a message only from the types in
_MESSAGE_IS_SAFE, which can't hold user text.
"""
from __future__ import annotations

import copy
import logging
import os
import sys
import threading
import traceback
from types import TracebackType


class SystemProblem(RuntimeError):
    """What is missing or broken on this machine (no working typer, no
    keyboard access), in voiceio's own words. Logged in full, so never build
    one from another exception's message or anything the user said."""


WITHHELD = "<message withheld: it could quote dictated text>"
# Interpreter messages about names and modules, and PortAudio's own fixed
# error strings. OSError is handled apart (errno and file name only).
_MESSAGE_IS_SAFE = ("ImportError", "ModuleNotFoundError", "NameError", "UnboundLocalError",
                    "AttributeError", "PortAudioError", "HelperError", "SystemProblem")


def _type_name(e: BaseException) -> str:
    t = type(e)
    return t.__qualname__ if t.__module__ in ("builtins", "__main__") \
        else f"{t.__module__}.{t.__qualname__}"


def _message(e: BaseException) -> str:
    if type(e).__name__ in _MESSAGE_IS_SAFE:
        return str(e)
    # Raised without a cause, a DecodeError is voiceio's own sentence ("not
    # installed: pip install …"); with one, it quotes the library's.
    if (_type_name(e) == "voiceio.core.decoders.base.DecodeError"
            and e.__cause__ is None and e.__context__ is None):
        return str(e)
    if isinstance(e, OSError):
        if isinstance(getattr(e, "code", None), int):   # urllib's HTTPError
            return f"HTTP status {e.code}"
        if isinstance(e.errno, int):
            name = f": {e.filename!r}" if isinstance(e.filename, (str, bytes)) else ""
            return f"[Errno {e.errno}] {os.strerror(e.errno)}{name}"
    return WITHHELD if str(e) else ""


def describe(e: BaseException) -> str:
    """'ValueError: <message withheld…>', on one line."""
    msg = _message(e)
    return f"{_type_name(e)}: {msg}" if msg else _type_name(e)


def format_exception(e: BaseException, tb: TracebackType | None = None) -> str:
    """traceback.format_exception with describe() for each message."""
    parts: list[str] = []
    seen: set[int] = set()
    exc: BaseException | None = e
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        frames = traceback.format_tb(tb if exc is e and tb is not None else exc.__traceback__)
        head = "Traceback (most recent call last):\n" if frames else ""
        parts.append(head + "".join(frames) + describe(exc) + "\n")
        if exc.__cause__ is not None:
            exc = exc.__cause__
            parts.append("\nThe above exception was the direct cause of the following exception:\n\n")
        elif exc.__context__ is not None and not exc.__suppress_context__:
            exc = exc.__context__
            parts.append("\nDuring handling of the above exception, another exception occurred:\n\n")
        else:
            break
    return "".join(reversed(parts))


class SafeFormatter(logging.Formatter):
    """Applies the rule to tracebacks and to exceptions passed as arguments
    (``log.warning("... failed: %s", e)``)."""

    def format(self, record: logging.LogRecord) -> str:
        record = copy.copy(record)
        record.exc_text = None   # another handler's formatter may have cached one
        if isinstance(record.args, tuple):
            record.args = tuple(describe(a) if isinstance(a, BaseException) else a
                                for a in record.args)
        return super().format(record)

    def formatException(self, ei) -> str:  # noqa: N802 — logging's name
        if ei[1] is None:
            return "NoneType: None"
        return format_exception(ei[1], ei[2]).rstrip("\n")


def install_stderr_hook() -> None:
    """For a helper process whose stderr is a log file: print an uncaught
    exception by the same rule."""
    def hook(exc_type, exc, tb) -> None:
        print(format_exception(exc, tb), file=sys.stderr, end="", flush=True)
    sys.excepthook = hook


def install_thread_hook(log: logging.Logger) -> None:
    """Log a crashed thread. Python's own hook prints the raw message to
    stderr, which is the systemd journal."""
    def hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit or args.exc_value is None:
            return
        log.error("Thread %s crashed", args.thread.name if args.thread else "?",
                  exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
    threading.excepthook = hook
