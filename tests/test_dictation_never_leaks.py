"""The class, not the case: a marker word is dictated through the real failure
and notification paths, and may show up in no argv, no log and no crash.log.

test_typer_argv.py does the same for every typing route. The last test keeps
the list complete: a module that starts a process must be reviewed here.
"""
from __future__ import annotations

import ast
import logging
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# pytest puts this folder on the path, not the repo root: no "tests." prefix.
from test_state_machine import _make_vio
from test_typer_argv import _Spawns

import voiceio
from voiceio import feedback, safelog

MARK = "zqmarker"
TEXT = f"please call {MARK} tomorrow"
_REAL_SEND = feedback._send_notification   # conftest stubs it per test


class _Watch:
    def __init__(self, spawns: _Spawns, log_file: Path):
        self.spawns, self.log_file = spawns, log_file

    def assert_clean(self, *, logged: str = "", spawned: str = ""):
        for handler in logging.getLogger().handlers:
            handler.flush()
        text = self.log_file.read_text()
        argvs = [" ".join(a) for a in self.spawns.argvs]
        # The path was really taken…
        assert logged in text, text
        assert not spawned or any(spawned in a for a in argvs), argvs
        # …and said nothing.
        assert MARK not in text
        assert not [a for a in argvs if MARK in a]


@pytest.fixture
def watch(monkeypatch, tmp_path):
    spawns = _Spawns()
    monkeypatch.setattr(subprocess, "run", spawns.run)
    monkeypatch.setattr(subprocess, "Popen", spawns.popen)
    monkeypatch.setattr(feedback, "_which", lambda _tool: True)
    monkeypatch.setattr(feedback, "notify", lambda title, body, *, urgent=False:
                        _REAL_SEND(title, body, urgent))
    monkeypatch.setattr("sys.platform", "linux")
    handler = logging.FileHandler(tmp_path / "voiceio.log")
    handler.setFormatter(safelog.SafeFormatter("%(name)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    # setLevel, not .level: it also clears the loggers' cached answers.
    levels = [(log, log.level) for log in (root, logging.getLogger("voiceio"))]
    for log, _ in levels:
        log.setLevel(logging.DEBUG)
    root.addHandler(handler)
    yield _Watch(spawns, tmp_path / "voiceio.log")
    root.removeHandler(handler)
    for log, level in levels:
        log.setLevel(level)
    handler.close()


def _result():
    return MagicMock(text=TEXT, raw=TEXT, segments=[], latency={}, abort=False)


def _orphan(tmp_path):
    path = tmp_path / "recording-1-1-16000.f32"
    path.write_bytes(b"")
    return [(path, np.zeros(16000, np.float32), 16000)]


def test_recovered_dictation(watch, tmp_path):
    vio = _make_vio()
    vio.engine.transcribe.return_value = _result()
    with patch("voiceio.spool.orphans", return_value=_orphan(tmp_path)), \
            patch("voiceio.history.append") as saved:
        vio._recovery.orphans()
    assert saved.call_args.args[0] == TEXT        # the words are in history
    watch.assert_clean(spawned="4 words", logged="recovered")


def test_with_history_off_the_recovered_words_can_still_be_pasted(watch, tmp_path):
    vio = _make_vio()
    vio.cfg.history.enabled = False
    vio.engine.transcribe.return_value = _result()
    typed = []
    jobs = []
    vio._output_thread = lambda again, *a: jobs.append(lambda: again(*a))
    vio._typers.type_with_fallback = typed.append
    with patch("voiceio.spool.orphans", return_value=_orphan(tmp_path)), \
            patch("voiceio.history.last_text", return_value=None):
        vio._recovery.orphans()
        vio.paste_last()
        jobs.pop()()
    assert typed == [TEXT]
    watch.assert_clean(spawned="paste-last")


@pytest.mark.parametrize("history_on", [True, False])
def test_dictations_that_could_not_be_typed_can_all_be_pasted_once(watch, history_on):
    vio = _make_vio(streaming=False)
    vio.cfg.history.enabled = history_on
    vio.engine.final_pass.return_value.__enter__.return_value.transcribe.return_value = _result()
    vio.engine.transcribe.return_value = _result()
    typed = []
    jobs = []
    vio._output_thread = lambda again, *a: jobs.append(lambda: again(*a))
    vio._typers.type_with_fallback.side_effect = subprocess.CalledProcessError(1, ["x", TEXT])
    for rid in (10, 9):
        vio._finish(np.ones(16000, np.float32), vio._generation, rid, 1.0)
    vio._typers.type_with_fallback.side_effect = typed.append
    vio._finish(np.ones(16000, np.float32), vio._generation, 11, 1.0)
    with patch("voiceio.history.last_text", return_value=None):
        vio.paste_last()                    # one typed since changes nothing
        jobs.pop()()
        vio.paste_last()                    # none is left
    assert not jobs
    assert typed == [TEXT, f"{TEXT}\n\n{TEXT}"]
    watch.assert_clean(spawned="could not type")


def test_recovery_that_cannot_decode(watch, tmp_path):
    vio = _make_vio()
    vio.engine.transcribe.side_effect = ValueError(TEXT)
    with patch("voiceio.spool.orphans", return_value=_orphan(tmp_path)):
        vio._recovery.orphans()
    watch.assert_clean(logged="ValueError")


@pytest.mark.parametrize("error", [ValueError(TEXT), subprocess.CalledProcessError(1, ["x", TEXT])])
def test_batch_decode_fails(watch, error):
    vio = _make_vio(streaming=False)
    vio.engine.transcribe.side_effect = error
    vio.engine.final_pass.return_value.__enter__.return_value.transcribe.side_effect = error
    vio._finish(np.ones(16000, np.float32), vio._generation, 1, 1.0)
    watch.assert_clean(logged=type(error).__name__)


def test_delivery_failed_notification(watch):
    _make_vio()._notify_delivery_failed()
    watch.assert_clean(spawned="paste-last")


def test_clipboard_notification(watch):
    feedback.notify_clipboard(TEXT)
    watch.assert_clean(spawned="4 words")


def test_streaming_final_decode_fails(watch):
    from voiceio.streaming import StreamingSession
    decoder = MagicMock()
    decoder.decode.side_effect = ValueError(TEXT)
    recorder = MagicMock(sample_rate=16000)
    session = StreamingSession(decoder, MagicMock(), recorder)
    session.start()
    session.stop(np.ones(32000, np.float32) * 0.2)
    watch.assert_clean(logged="ValueError")


def test_llm_error_that_echoes_the_prompt(watch):
    from voiceio.config import LLMConfig
    from voiceio.llm import LLMProcessor
    llm = LLMProcessor(LLMConfig(enabled=True))
    with patch.object(llm, "generate", side_effect=ValueError(TEXT)):
        assert llm.process(TEXT) == TEXT
    watch.assert_clean(logged="LLM request failed")


def test_text_read_aloud_goes_to_espeak_on_stdin(watch):
    from voiceio.tts.espeak import EspeakEngine
    with pytest.raises(Exception):   # noqa: B017 — the fake returns no audio
        EspeakEngine().synthesize(TEXT, "", 1.0)
    watch.assert_clean(spawned="--stdin")
    assert MARK.encode() in b"".join(watch.spawns.stdin)


def test_whisper_worker_crash_is_written_safely(monkeypatch, capsys):
    import sys
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    safelog.install_stderr_hook()
    try:
        raise ValueError(TEXT)
    except ValueError as e:
        sys.excepthook(type(e), e, e.__traceback__)
    err = capsys.readouterr().err
    assert "ValueError" in err and "Traceback" in err and MARK not in err


# Every module that can start a process, and why no dictated text is in its
# argv. A new one fails the test below until someone has looked.
_COVERED = "a marker test, here or in test_typer_argv.py"
_FIXED = "fixed commands: probes, setup, services, desktop queries"
_PATHS = "only paths, model names and options"
_STARTERS = {
    "feedback.py": _COVERED, "tts/espeak.py": _COVERED, "clipboard_read.py": _COVERED,
    "typers/base.py": _COVERED, "typers/clipboard.py": _COVERED,
    "typers/paste.py": _COVERED, "typers/ydotool.py": _COVERED, "typers/keymap.py": _FIXED,
    "bubble/__init__.py": "text goes over stdin", "tray/__init__.py": _FIXED,
    "core/decoders/faster_whisper/__init__.py": "argv: model settings; hotwords over stdin",
    "core/decoders/fetch.py": _PATHS, "server/runtime.py": "ffmpeg: audio over stdin",
    "learn/colab.py": _PATHS, "learn/importer.py": _PATHS, "learn/parakeet.py": _PATHS,
    "learn/piper_tts.py": _PATHS, "learn/quiet.py": _PATHS,
    **dict.fromkeys((
        "cli/configcmd.py", "cli/doctor.py", "cli/learn.py", "cli/servicecmd.py",
        "cli/uninstall.py", "cli/upgrade.py", "context_terms.py", "focus.py",
        "ibus/install.py", "ibus/session.py", "llm.py", "macos_launcher.py", "platform.py",
        "power.py", "presence.py", "quiet_audio.py", "service.py", "setup/extras.py",
        "setup/hotkey.py", "setup/noninteractive.py", "setup/system.py",
    ), _FIXED),
}
_OS_STARTS = ("exec", "spawn", "posix_spawn", "system", "popen")


def _starts_processes(tree: ast.AST) -> bool:
    # Type annotations mention subprocess.Popen without starting anything.
    hints = {id(n) for node in ast.walk(tree)
             for hint in (getattr(node, "annotation", None), getattr(node, "returns", None))
             if hint is not None for n in ast.walk(hint)}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            return True
        # Not only calls: `_run = subprocess.run` starts one just the same.
        if (not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name)
                or id(node) in hints):
            continue
        if node.value.id == "subprocess" and node.attr in (
                "run", "Popen", "call", "check_call", "check_output"):
            return True
        if node.value.id == "os" and node.attr.startswith(_OS_STARTS):
            return True
    return False


def test_every_module_that_starts_a_process_was_reviewed():
    root = Path(voiceio.__file__).parent
    starters = {p.relative_to(root).as_posix() for p in root.rglob("*.py")
                if _starts_processes(ast.parse(p.read_text(encoding="utf-8")))}
    assert starters - set(_STARTERS) == set(), "review these, then add them to _STARTERS"
    assert set(_STARTERS) - starters == set(), "no longer start a process: remove them"
