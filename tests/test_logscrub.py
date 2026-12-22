"""The one-time cleanup of log lines older versions wrote with dictated text."""
from __future__ import annotations

import json
import os
import stat

import pytest

from voiceio import config, logscrub

W = "zq-secret-words"     # stands in for whatever the user said
TS = "2026-10-01 12:00:00,123"

# Lines in the formats older versions wrote, each carrying dictated text.
OLD_LINES = [
    f"{TS} voiceio.app DEBUG Final text: 'hello {W}'",
    f"{TS} voiceio.app DEBUG Typed text: 'hello {W}'",
    f"{TS} voiceio.app INFO Typed: 'hello {W}'",
    f"{TS} voiceio.app INFO Streaming done (2.4s): 'hello {W}'",
    f"{TS} voiceio.streaming DEBUG Streaming session stopped, typed: 'hello {W}'",
    f"{TS} voiceio.streaming DEBUG Preedit commit: 'hello {W}'",
    f"{TS} voiceio.streaming DEBUG Preedit update: 'hello {W}'",
    f"{TS} voiceio.streaming DEBUG Initial: 'hello {W}'",
    f"{TS} voiceio.streaming DEBUG Replaced short text: 'hello {W}'",
    f"{TS} voiceio.streaming DEBUG Appended: '{W}'",
    f"{TS} voiceio.streaming DEBUG Final correction: delete 4, type '{W}'",
    f"{TS} voiceio.transcriber DEBUG Transcript: hello {W}",
    f"{TS} voiceio.transcriber INFO Transcribed: hello {W}",
    f"{TS} voiceio.transcriber INFO Transcribed 2.0s audio in 0.4s (5.0x realtime): hello {W}",
    f"{TS} voiceio.llm INFO LLM processed in 0.52s: 'helo {W}' -> 'hello {W}'",
    f"{TS} voiceio.postcorrect INFO PostCorrector fixed: {W}",
    f"{TS} voiceio.server.app INFO streaming 3.1s audio → hello {W}",
    f"{TS} voiceio.server.app INFO 3.1s audio → 412ms: hello {W}",
    # typer helper errors: a CalledProcessError's argv
    f"{TS} voiceio.typers.manager WARNING Typer 'ydotool' failed: Command '['ydotool', "
    f"'type', '--delay', '10', '--key-delay', '2', '--', 'hello {W}']' returned non-zero "
    f"exit status 1., trying fallback",
    f"{TS} voiceio.typers.xdotool ERROR xdotool failed: Command '['xdotool', 'type', "
    f"'--clearmodifiers', '--', \"it's {W}\"]' returned non-zero exit status 1.",
    f"{TS} voiceio.typers.wtype WARNING Typer 'wtype' failed: Command '['/usr/bin/wtype', "
    f"'{W}']' timed out after 5 seconds, trying fallback",
    f"subprocess.CalledProcessError: Command '['xdotool', 'type', '{W}']' returned "
    f"non-zero exit status 1.",
    f"subprocess.TimeoutExpired: Command 'ydotool type -- {W}' timed out after 5 seconds",
    # the IBus engine's own log format
    f"{TS} DEBUG voiceio.ibus.engine: Received: commit:hello {W}",
    f"{TS} DEBUG voiceio.ibus.engine: Received: preedit:{W}",
    f"{TS} WARNING voiceio.ibus.engine: Unknown command: bogus:{W}",
    f"{TS} DEBUG voiceio.ibus.engine: Engine not ready, buffering command: commit:{W}",
    # console format: journal and launchd.log
    f"12:00:00 voiceio.app INFO Typed: 'hello {W}'",
]

# Lines today's versions write (and older ones too) that carry no text.
SAFE_LINES = [
    f"{TS} voiceio INFO === voiceio v1.25.4 startup ===",
    f"{TS} voiceio.app INFO Typed: 12 words",
    f"{TS} voiceio.app INFO Typed: (silence)",
    f"{TS} voiceio.app INFO Streaming done (2.4s): 3 words",
    f"{TS} voiceio.streaming DEBUG Preedit commit: 5 words",
    f"{TS} voiceio.streaming DEBUG Final correction: delete 4, type 2 words",
    f"{TS} voiceio.transcriber INFO Transcribed 2.0s audio in 0.4s (5.0x realtime): 3 words",
    f"{TS} voiceio.server.app INFO streaming 3.1s audio → 3 words (cut short: max_secs)",
    f"{TS} voiceio.postcorrect DEBUG PostCorrector fixed 2 word(s)",
    f"{TS} voiceio.llm INFO LLM rewrote 40 → 42 chars in 0.52s",
    f"{TS} voiceio.typers.manager WARNING Typer 'ydotool' failed: ydotool type failed "
    f"(exit status 1), trying fallback",
    f"{TS} DEBUG voiceio.ibus.engine: Received: commit (17 chars)",
    f"{TS} DEBUG voiceio.ibus.engine: Received: ping",
    f"{TS} WARNING voiceio.ibus.engine: Unknown command: bogus",
    f"{TS} voiceio.typers.chain INFO Selected typer backend: ydotool",
    f"{TS} voiceio.recorder INFO Auto-stopping: recording reached its 30 min limit",
    "Traceback (most recent call last):",
    '  File "/usr/lib/python3.12/subprocess.py", line 571, in run',
    "    raise CalledProcessError(retcode, process.args,",
    "voiceio.typers.base.HelperError: ydotool type failed (exit status 1)",
]


@pytest.mark.parametrize("line", OLD_LINES)
def test_each_old_format_line_is_removed(line):
    kept, removed = logscrub.scrub_lines([SAFE_LINES[0], line, SAFE_LINES[1]])
    assert removed == 1
    assert kept == [SAFE_LINES[0], SAFE_LINES[1]]


@pytest.mark.parametrize("line", SAFE_LINES)
def test_normal_lines_survive(line):
    assert logscrub.scrub_lines([line]) == ([line], 0)


def test_the_continuation_of_a_removed_record_goes_with_it():
    """'Typed: %s' of a transcript with newlines went on with no log header."""
    lines = [f"{TS} voiceio.app INFO Typed: 'first {W}", f"second line {W}",
             f"third {W}'", SAFE_LINES[1]]
    assert logscrub.scrub_lines(lines) == ([SAFE_LINES[1]], 3)


def test_a_traceback_keeps_all_but_the_argv_line():
    lines = [f"{TS} voiceio.app ERROR Transcription/typing failed",
             *SAFE_LINES[-4:-1],
             f"subprocess.CalledProcessError: Command '['xdotool', 'type', '{W}']' "
             f"returned non-zero exit status 1.",
             SAFE_LINES[0]]
    kept, removed = logscrub.scrub_lines(lines)
    assert removed == 1 and W not in "\n".join(kept)
    assert kept[0].endswith("Transcription/typing failed") and kept[-1] == SAFE_LINES[0]


def _write(path, lines, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(path, mode)


def _logs(tmp_path):
    state = config.LOG_DIR
    # Each normal record follows a few old lines; the traceback lines (no
    # header) come last, after a record, so none reads as a continuation.
    records, rest = SAFE_LINES[:16], SAFE_LINES[16:]
    step = -(-len(OLD_LINES) // len(records))
    mixed = [x for i, rec in enumerate(records)
             for x in (*OLD_LINES[i * step:(i + 1) * step], rec)] + rest
    files = {
        state / "voiceio.log": mixed,
        state / "voiceio.log.1": OLD_LINES[:3] + SAFE_LINES[:3],
        state / "voiceio.log.2": SAFE_LINES,                     # nothing to remove
        state / "crash.log": ["===== 2026-10-01 12:00:00 =====", *SAFE_LINES[-4:-1],
                              OLD_LINES[21]],
        tmp_path / "run" / "voiceio-ibus-engine.log": OLD_LINES[23:26] + SAFE_LINES[11:13],
    }
    for path, lines in files.items():
        _write(path, lines)
    return files


def test_scrub_once_cleans_every_log_and_reports_only_counts(tmp_path, capsys, caplog):
    files = _logs(tmp_path)
    before = {p: os.stat(p).st_ino for p in files}
    result = logscrub.scrub_once(daemon_running=False)
    expected = len(OLD_LINES) + 3 + 1 + 3
    assert (result.lines, result.files, result.failed) == (expected, 4, 0)
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert W not in text
        assert stat.S_IMODE(os.stat(path).st_mode) == (0o600 if path.name != "voiceio.log.2"
                                                        else 0o644)
    # every normal line survived, in order
    assert files[config.LOG_DIR / "voiceio.log"] and (
        (config.LOG_DIR / "voiceio.log").read_text().splitlines() == SAFE_LINES)
    # untouched file not rewritten
    assert os.stat(config.LOG_DIR / "voiceio.log.2").st_ino == before[
        config.LOG_DIR / "voiceio.log.2"]
    # the marker and the summary carry counts, never content
    marker = json.loads((config.LOG_DIR / logscrub.MARKER_NAME).read_text())
    assert marker["scheme"] == logscrub.SCHEME and marker["lines"] == expected
    assert stat.S_IMODE(os.stat(config.LOG_DIR / logscrub.MARKER_NAME).st_mode) == 0o600
    assert W not in json.dumps(marker) and W not in result.summary()
    assert result.summary() == (f"removed or cut {expected} log line(s) that could contain "
                                f"dictated text from 4 file(s)")
    assert W not in capsys.readouterr().out + caplog.text


def test_runs_once_per_scheme(tmp_path, monkeypatch):
    _logs(tmp_path)
    assert logscrub.scrub_once(daemon_running=False).lines
    _write(config.LOG_DIR / "voiceio.log", OLD_LINES[:2])
    assert logscrub.scrub_once(daemon_running=False) is None      # marker: done
    assert W in (config.LOG_DIR / "voiceio.log").read_text()
    monkeypatch.setattr(logscrub, "SCHEME", logscrub.SCHEME + 1)  # a new pattern
    assert logscrub.scrub_once(daemon_running=False).lines == 2


def test_skipped_and_left_pending_while_a_daemon_runs(tmp_path):
    _logs(tmp_path)
    assert logscrub.scrub_once(daemon_running=True) is None
    assert W in (config.LOG_DIR / "voiceio.log").read_text()
    assert logscrub.pending()


def test_symlinks_and_other_files_are_left_alone(tmp_path):
    target = tmp_path / "elsewhere.txt"
    _write(target, OLD_LINES[:1])
    run = tmp_path / "run"
    run.mkdir()
    (run / "voiceio-ibus-engine.log").symlink_to(target)
    _write(config.LOG_DIR / "history.jsonl", [json.dumps({"text": f"Typed: '{W}'"})])
    logscrub.scrub_once(daemon_running=False)
    assert W in target.read_text()
    assert W in (config.LOG_DIR / "history.jsonl").read_text()


def test_doctor_shows_the_last_count(tmp_path):
    _logs(tmp_path)
    ok, text, _ = logscrub.doctor_finding()
    assert not ok and "not yet checked" in text
    n = logscrub.scrub_once(daemon_running=False).lines
    ok, text, _ = logscrub.doctor_finding()
    assert ok and f"removed or cut {n} line(s)" in text
    from voiceio.health import usage_findings
    assert any(f"removed or cut {n} line(s)" in t for _, t, _ in usage_findings())


def test_daemon_start_runs_the_cleanup_before_the_log_opens(tmp_path, monkeypatch, caplog):
    """The cleanup replaces voiceio.log, so it runs before the file handler
    opens it (the handler then appends to the cleaned file), and logs only
    the count."""
    import argparse
    import logging
    from logging.handlers import RotatingFileHandler

    from voiceio import cli
    _logs(tmp_path)
    log_path = config.LOG_DIR / "voiceio.log"
    monkeypatch.setattr(config, "LOG_PATH", log_path)
    opened_clean: list[bool] = []

    class Handler(RotatingFileHandler):
        def __init__(self, filename, *a, **k):
            opened_clean.append(W not in log_path.read_text())
            super().__init__(filename, *a, **k)

    monkeypatch.setattr("logging.handlers.RotatingFileHandler", Handler)

    class Stop(Exception):
        pass

    def fake_app(cfg):
        raise Stop

    monkeypatch.setattr("voiceio.app.VoiceIO", fake_app)
    root, voiceio_log = logging.getLogger(), logging.getLogger("voiceio")
    handlers, level = list(voiceio_log.handlers), voiceio_log.level
    try:
        with caplog.at_level(logging.INFO), pytest.raises(Stop):
            cli._cmd_run(argparse.Namespace(config=None, model=None, language=None,
                                            method=None, no_streaming=False,
                                            verbose=False))
    finally:
        for logger, keep in ((root, None), (voiceio_log, handlers)):
            for h in logger.handlers[:]:
                if isinstance(h, Handler) or (keep is not None and h not in keep):
                    h.close()
                    logger.removeHandler(h)
        voiceio_log.setLevel(level)
    assert opened_clean in ([], [True])
    assert W not in log_path.read_text()
    assert "Old log cleanup: removed" in caplog.text and W not in caplog.text


def test_crash_log_arguments_are_cut_and_the_entry_stays(tmp_path):
    crash = config.LOG_DIR / "crash.log"
    entry = ["", "===== 2026-12-01T10:00:00 =====",
             f"argv: ['/usr/bin/voiceio', 'say', \"it's {W}\", '--urgent']",
             "Traceback (most recent call last):",
             '  File "/x/voiceio/cli/__init__.py", line 9, in main', "ValueError: x"]
    short = ["===== 2026-12-02T10:00:00 =====", "argv: ['/usr/bin/voiceio', 'doctor']", "KeyError: 1"]
    broken = ["===== 2026-12-03T10:00:00 =====", f"argv: ['voiceio', '{W}]"]
    _write(crash, entry + short + broken)
    result = logscrub.scrub_once(daemon_running=False)
    text = crash.read_text()
    assert W not in text and result.lines == 2
    assert "argv: ['/usr/bin/voiceio', 'say'] (arguments removed)" in text
    assert text.splitlines()[3:6] == entry[3:]           # the trace stays
    assert "\n".join(short) in text                      # nothing to cut: untouched
