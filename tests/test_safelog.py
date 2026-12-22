"""Logs, crash.log and notifications never carry dictated text."""
from __future__ import annotations

import io
import logging
import sys
import threading
import urllib.error
from unittest.mock import patch

import pytest

from voiceio import feedback, safelog

SECRET = "meet Ana at the clinic"
_REAL_SEND = feedback._send_notification   # conftest stubs it per test


def _logged(emit, *, first=None) -> str:
    buf = io.StringIO()
    log = logging.Logger("voiceio.test")
    if first is not None:
        log.addHandler(first)
    handler = logging.StreamHandler(buf)
    handler.setFormatter(safelog.SafeFormatter("%(levelname)s %(message)s"))
    log.addHandler(handler)
    emit(log)
    return buf.getvalue()


def _boom():
    raise ValueError(f"cannot decode {SECRET!r}")


def test_a_traceback_keeps_type_and_place_but_not_the_message():
    def emit(log):
        try:
            _boom()
        except ValueError:
            log.debug("Final transcribe/apply error", exc_info=True)
    out = _logged(emit)
    assert SECRET not in out and "clinic" not in out
    assert "Traceback (most recent call last):" in out
    assert "in _boom" in out and "ValueError: " + safelog.WITHHELD in out


@pytest.mark.parametrize("how", ["cause", "context"])
def test_chained_exceptions_are_covered(how):
    def emit(log):
        try:
            try:
                _boom()
            except ValueError as e:
                if how == "cause":
                    raise RuntimeError(f"wrapped: {e}") from e
                raise RuntimeError(f"wrapped: {e}")  # noqa: B904
        except RuntimeError:
            log.exception("failed")
    out = _logged(emit)
    assert SECRET not in out
    assert out.index("ValueError") < out.index("RuntimeError")
    assert ("direct cause" if how == "cause" else "During handling") in out


def test_an_exception_as_an_argument_is_described():
    out = _logged(lambda log: log.warning("LLM request failed (%.2fs): %s", 1.5,
                                          ValueError(SECRET)))
    assert SECRET not in out and "(1.50s): ValueError: " in out


def test_another_handlers_cached_traceback_is_not_reused():
    plain = logging.StreamHandler(io.StringIO())   # formats first, caches exc_text

    def emit(log):
        try:
            _boom()
        except ValueError:
            log.exception("failed")
    assert SECRET not in _logged(emit, first=plain)


def test_useful_messages_survive():
    assert safelog.describe(FileNotFoundError(2, "x", "xdotool")) == \
        "FileNotFoundError: [Errno 2] No such file or directory: 'xdotool'"
    assert "No module named 'torch'" in safelog.describe(ModuleNotFoundError("No module named 'torch'"))
    err = urllib.error.HTTPError("http://x", 500, SECRET, None, None)
    assert SECRET not in safelog.describe(err) and "500" in safelog.describe(err)
    assert SECRET not in safelog.describe(OSError(SECRET))


def test_voiceios_own_system_errors_are_logged_in_full():
    """The commonest first-run failure must say what to install."""
    from voiceio.core.decoders.base import DecodeError
    from voiceio.typers import chain
    with patch.object(chain, "resolve", return_value=[]), \
            pytest.raises(safelog.SystemProblem) as e:
        chain.select(None)
    assert "No working typer backend found" in safelog.describe(e.value)
    assert "pip install x" in safelog.describe(DecodeError("pip install x"))
    try:
        try:
            _boom()
        except ValueError as cause:
            raise DecodeError(f"decode failed: {cause}") from cause
    except DecodeError as err:
        assert SECRET not in safelog.format_exception(err)


def test_errorlog_still_reads_the_exception_type(tmp_path):
    import datetime as dt

    from voiceio import app, errorlog
    try:
        exec(compile("raise ValueError('x')", app.__file__, "exec"))
    except ValueError as e:
        tb = safelog.format_exception(e)
    now = dt.datetime(2026, 12, 22, 5, 0, 0)
    log = tmp_path / "voiceio.log"
    log.write_text(f"2026-12-22 04:59:00,000 voiceio.app ERROR failed\n{tb}")
    out = errorlog.last_error(log, tmp_path / "none", now=now)
    assert out.startswith("ValueError at voiceio/app.py:1")


def test_a_crashed_thread_is_logged_safely(monkeypatch, capsys):
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)

    def emit(log):
        safelog.install_thread_hook(log)
        t = threading.Thread(target=_boom, name="worker")
        t.start()
        t.join()
    out = _logged(emit)
    assert "Thread worker crashed" in out and "in _boom" in out
    assert SECRET not in out + capsys.readouterr().err


def test_crash_log_has_neither_the_message_nor_the_spoken_text(monkeypatch, tmp_path, capsys):
    from voiceio import cli, config
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["voiceio", "say", SECRET])
    monkeypatch.setattr(cli, "main", _boom)
    with pytest.raises(SystemExit):
        cli._entry_point()
    crash = (tmp_path / "crash.log").read_text()
    assert "ValueError" in crash and "'say'" in crash
    assert SECRET not in crash + capsys.readouterr().err


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_the_clipboard_notification_has_no_text_in_argv(monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(feedback, "_which", lambda _tool: True)
    monkeypatch.setattr(feedback, "notify", _REAL_SEND)
    with patch.object(feedback.subprocess, "run") as run:
        feedback.notify_clipboard(SECRET)
    argv = " ".join(run.call_args.args[0])
    assert SECRET not in argv and "5 words" in argv


def test_no_notification_is_given_the_transcript():
    """Every notify* call: no argument may contain a transcript variable."""
    import ast
    from pathlib import Path

    import voiceio
    names = {"text", "raw", "final_text", "transcript", "result", "preview"}
    hits = []
    for path in Path(voiceio.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            called = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if called not in ("notify", "notify_actions", "mic_alert"):
                continue
            # words(text) is a count; msg.text is `voiceio say`, not dictation.
            counted = {id(n) for a in node.args for c in ast.walk(a)
                       if isinstance(c, ast.Call) and
                       getattr(c.func, "attr", getattr(c.func, "id", "")) == "words"
                       for n in ast.walk(c)}
            hits += [f"{path.name}:{node.lineno}" for a in node.args for n in ast.walk(a)
                     if isinstance(n, ast.Name) and n.id in names and id(n) not in counted]
    assert not hits, hits
