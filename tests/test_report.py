"""`voiceio doctor --report` and the post-setup feedback line: what goes public."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from voiceio import report
from voiceio.config import Config
from voiceio.health import BackendStatus, HealthReport, IBusStatus
from voiceio.platform import Platform

FAKE_HOME = "/home/zelda-tester"
FAKE_USER = "zelda-tester"
FAKE_HOST = "zeldas-thinkpad"


@pytest.fixture
def identity(monkeypatch):
    """A fake user, home and hostname that must never reach a report."""
    monkeypatch.setenv("HOME", FAKE_HOME)
    monkeypatch.setenv("USER", FAKE_USER)
    monkeypatch.setattr(report.getpass, "getuser", lambda: FAKE_USER)
    monkeypatch.setattr(report.socket, "gethostname", lambda: FAKE_HOST)
    monkeypatch.setattr(report._py_platform, "node", lambda: FAKE_HOST)
    monkeypatch.setattr(report, "_homes", lambda: [FAKE_HOME])


def _health(**kw) -> HealthReport:
    defaults = dict(
        platform=Platform(os="linux", display_server="wayland", desktop="gnome"),
        hotkey_backends=[BackendStatus("evdev", True)],
        typer_backends=[BackendStatus("ibus", True), BackendStatus("ydotool", False, "not installed")],
        audio_ok=True, cli_in_path=True, tray_ok=True,
    )
    defaults.update(kw)
    return HealthReport(**defaults)


def _assert_private(text: str) -> None:
    for secret in (FAKE_HOME, FAKE_USER, FAKE_HOST, "zelda"):
        assert secret not in text.lower(), (secret, text)


# ── scrubbing ──

def test_scrub_removes_home_user_host_and_addresses(identity):
    raw = (f"cannot open {FAKE_HOME}/.config/voiceio/x.toml as {FAKE_USER}@{FAKE_HOST}; "
           "also /home/someoneelse/.cache, 192.168.1.40, fe80:0:0:0:1:2:3:4, "
           "aa:bb:cc:dd:ee:ff, /dev/input/by-id/usb-Logitech_K120_SN12345-event-kbd, "
           "ZELDA-TESTER shouted")
    out = report.scrub(raw)
    _assert_private(out)
    for leaked in ("someoneelse", "192.168", "fe80", "aa:bb", "SN12345", "Logitech"):
        assert leaked not in out
    assert "~/.config/voiceio/x.toml" in out


def test_scrub_keeps_versions_and_backend_names(identity):
    out = report.scrub("voiceio 1.10.0.2 · ibus · python 3.12.3")
    assert out == "voiceio 1.10.0.2 · ibus · python 3.12.3"


@pytest.mark.parametrize("host", ["fedora", "fedora.zelda-home.lan"])
def test_a_host_named_after_its_distro_does_not_hide_the_distro(identity, monkeypatch, host):
    # A Fedora 45 report of 2027-01-02 said "system: <host> Linux 45".
    monkeypatch.setattr(report.sys, "platform", "linux")
    monkeypatch.setattr(report._py_platform, "freedesktop_os_release",
                        lambda: {"NAME": "Fedora Linux", "ID": "fedora", "VERSION_ID": "45"})
    monkeypatch.setattr(report.socket, "gethostname", lambda: host)
    text = report.build_report(_health(), comment=f"{FAKE_USER} on {FAKE_HOST}, {host}", cfg=Config())
    assert "system: Fedora Linux 45 ·" in text
    assert "comment: <user> on <host>, " in text
    _assert_private(text)


def test_report_scrubs_check_messages_and_comment(identity):
    health = _health(
        hotkey_backends=[BackendStatus("evdev", False, f"{FAKE_HOME}/dev denied for {FAKE_USER}")],
        audio_ok=False, audio_reason=f"device on {FAKE_HOST} busy",
        warnings=[f"see {FAKE_HOME}/.local/state/voiceio/voiceio.log"],
    )
    text = report.build_report(health, comment=f"broke in {FAKE_HOME}/src, I'm {FAKE_USER}",
                               cfg=Config())
    _assert_private(text)
    assert "failed: hotkey evdev: ~/dev denied" in text
    assert "audio: device on <host> busy" in text
    assert "comment: broke in ~/src" in text


def test_report_contains_only_backend_and_model_names(identity):
    cfg = Config()
    cfg.model.name = f"{FAKE_HOME}/models/my-tune"
    cfg.model.vocabulary_file = f"{FAKE_HOME}/vocab.txt"
    cfg.cloud.api_key = "sk-secret"
    cfg.hotkey.key = "ctrl+alt+zelda"
    text = report.build_report(_health(), cfg=cfg)
    _assert_private(text)
    assert "sk-secret" not in text and "vocab" not in text and "ctrl+alt" not in text
    assert "model: custom (local path)" in text
    assert "hotkey evdev" in text and "typer ibus" in text
    assert "fallbacks unavailable: ydotool" in text
    assert "failed: none" in text
    assert text.splitlines()[0].startswith("voiceio ")


def test_report_lists_failures_and_warnings():
    health = _health(typer_backends=[BackendStatus("ibus", False, "daemon down")],
                     cli_in_path=False, tray_ok=False, tray_reason="no AppIndicator")
    text = report.build_report(health, missing_deps=["portaudio"], perm_issues=[Path(FAKE_HOME) / ".config/voiceio/config.toml"], cfg=Config())
    assert "typer none" in text
    assert "typer ibus: daemon down" in text
    assert "missing system deps" in text
    assert "cli not in PATH" in text and "tray: no AppIndicator" in text
    assert "insecure permissions on ~/.config/voiceio/config.toml" in text


def test_silent_ibus_engine_is_expected_while_voiceio_is_stopped():
    # Two 1.15.0 reports warned "ibus engine ping" only because voiceio wasn't running.
    ib = IBusStatus(component_installed=True, daemon_running=True, env_persisted=True)
    stopped = report.build_report(_health(ibus_checks=IBusStatus(**{**vars(ib), "voiceio_running": False})),
                                  cfg=Config())
    assert "engine ping" not in stopped and "voiceio was not running when this report was made" in stopped
    running = report.build_report(_health(ibus_checks=ib), cfg=Config())
    assert "ibus engine ping" in running and "not running" not in running


def test_comment_is_one_bounded_line():
    text = report.build_report(_health(), comment="a\nb\tc " + "x" * 1000, cfg=Config())
    line = next(ln for ln in text.splitlines() if ln.startswith("comment:"))
    assert line.startswith("comment: a b c x")
    assert len(line) <= len("comment: ") + report.MAX_COMMENT


def test_long_comment_ends_with_an_ellipsis_at_a_word():
    text = report.build_report(_health(), comment="word " * 400, cfg=Config())
    line = next(ln for ln in text.splitlines() if ln.startswith("comment:"))
    assert line.endswith("word…") and len(line) <= len("comment: ") + report.MAX_COMMENT
    short = report.build_report(_health(), comment="fine " * 100, cfg=Config())
    assert "…" not in short


def test_works_line_only_for_a_known_answer():
    assert "works: no" in report.build_report(_health(), works="no", cfg=Config()).splitlines()
    assert "works:" not in report.build_report(_health(), works="maybe", cfg=Config())


def test_many_insecure_paths_are_counted(identity):
    paths = [Path(FAKE_HOME) / f"f{i}" for i in range(7)]
    text = report.build_report(_health(), perm_issues=paths, cfg=Config())
    assert "~/f0, ~/f1, ~/f2, ~/f3, ~/f4 and 2 more" in text
    _assert_private(text)


def test_ask_details_maps_answers(monkeypatch):
    answers = iter(["", "  it typed twice  ", "Y"])
    monkeypatch.setattr(report, "_ask", lambda prompt: next(answers))
    assert report.ask_details() == ("it typed twice", "yes")
    answers = iter(["", "", "whatever"])
    assert report.ask_details() == ("", "")


def test_ask_details_puts_the_goal_first(monkeypatch):
    prompts = []
    answers = iter([" dictate into Slack ", "nothing was typed", "n"])
    monkeypatch.setattr(report, "_ask", lambda prompt: prompts.append(prompt) or next(answers))
    assert report.ask_details() == (
        "trying to: dictate into Slack · what happened: nothing was typed", "no")
    assert "trying to do" in prompts[0]
    answers = iter(["set up a new laptop", "", ""])
    assert report.ask_details() == ("trying to: set up a new laptop", "")


def test_comment_drops_terminal_escapes():
    # A real 1.15.0 report arrived with "comment: \x1bv" (Alt+V at the prompt).
    text = report.build_report(_health(), comment="\x1bv", cfg=Config())
    assert "comment:" not in text and "\x1b" not in text
    text = report.build_report(_health(), comment="works\x1b[D\x1b[C great\x07", cfg=Config())
    assert "comment: works great" in text.splitlines()


# ── posting ──

class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def outside_pytest(monkeypatch):
    """post() refuses under pytest; these tests check what it does past that.
    (pytest sets PYTEST_CURRENT_TEST again after fixtures, so patch the check.)"""
    monkeypatch.setattr(report, "_test_artifact", lambda text: "")


def test_post_refuses_test_runs_and_mock_text(monkeypatch):
    monkeypatch.setattr(report, "_urlopen", lambda url, timeout: pytest.fail("posted"))
    ok, why = report.post("voiceio 1.13.0 report")
    assert not ok and "pytest" in why
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    ok, why = report.post("system: Ubuntu · <MagicMock name='mock.platform.desktop'>")
    assert not ok and "mock" in why


@pytest.mark.parametrize("text", ["", "${PATH}", "%s%s%s", "/tmp/pp-fuzz/probe", "voiceio 1.0"])
def test_post_sends_nothing_but_reports(monkeypatch, outside_pytest, text):
    monkeypatch.setattr(report, "_urlopen", lambda *a, **k: pytest.fail("sent"))
    assert report.post(text) == (False, "not posted: this is not a report")


def test_post_success_reads_receipt(monkeypatch, outside_pytest):
    seen = []

    def fake(url, timeout):
        seen.append((url, timeout))
        return _Resp(json.dumps({"ok": True, "receipt": {"id": "r123"}}).encode())

    monkeypatch.setattr(report, "_urlopen", fake)
    assert report.post("voiceio 1.0 report\nhello world") == (True, "r123")
    url, timeout = seen[0]
    assert url.startswith(report.POST_URL + "?")
    assert "hello+world" in url and "format=json" in url and "request_id=voiceio-" in url
    assert timeout <= 10


@pytest.mark.parametrize("body", [b'{"ok": false, "error": "rate limited"}', b"[]", b"not json",
                                  b'{"ok": true}'])
def test_post_bad_response_is_failure(monkeypatch, outside_pytest, body):
    monkeypatch.setattr(report, "_urlopen", lambda url, timeout: _Resp(body))
    ok, why = report.post("voiceio 1.0 report\nx")
    assert not ok and why


def test_post_network_error_never_raises(outside_pytest):
    # conftest refuses every connection: this is the offline path.
    ok, why = report.post("voiceio 1.0 report\nx")
    assert not ok and "ConnectionRefused" in why


# ── confirm / --yes / no TTY ──

@pytest.fixture
def posted(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(report, "post", lambda text: (calls.append(text), (True, "r1"))[1])
    return calls


def _tty(monkeypatch, tty: bool):
    monkeypatch.setattr(report, "_interactive", lambda: tty)


def test_share_asks_and_posts_on_yes(monkeypatch, capsys, posted):
    _tty(monkeypatch, True)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert report.share("the report") is True
    out = capsys.readouterr().out
    assert "PUBLICLY" in out and "the report" in out
    assert "https://swarmmemo.com/e/r1" in out and "voiceio replies" in out
    assert posted == ["the report"]


@pytest.mark.parametrize("answer", ["", "n", "no", "whatever"])
def test_share_defaults_to_no(monkeypatch, capsys, posted, answer):
    _tty(monkeypatch, True)
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    assert report.share("r") is False
    assert posted == []


def test_share_eof_is_no(monkeypatch, posted):
    _tty(monkeypatch, True)

    def eof(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert report.share("r") is False and posted == []


def test_share_without_tty_prints_but_never_posts(monkeypatch, capsys, posted):
    _tty(monkeypatch, False)
    monkeypatch.setattr("builtins.input", lambda p: pytest.fail("must not prompt"))
    assert report.share("the report") is False
    out = capsys.readouterr().out
    assert "the report" in out and "--yes" in out
    assert posted == []


def test_share_yes_skips_prompt(monkeypatch, posted):
    _tty(monkeypatch, False)
    monkeypatch.setattr("builtins.input", lambda p: pytest.fail("must not prompt"))
    assert report.share("r", yes=True) is True and posted == ["r"]


def test_share_failure_is_reported_not_raised(monkeypatch, capsys):
    assert report.share("r", yes=True) is False
    assert "Could not confirm the post" in capsys.readouterr().out


# ── CLI wiring ──

@pytest.fixture
def doctor_env(monkeypatch, identity):
    from voiceio import config, health
    from voiceio import platform as plat
    monkeypatch.setattr(health, "check_health", lambda: _health(
        warnings=[f"something at {FAKE_HOME}/.config"]))
    monkeypatch.setattr(health, "format_report", lambda r: "DOCTOR OUTPUT")
    monkeypatch.setattr(health, "usage_findings", lambda: [])
    monkeypatch.setattr(plat, "check_system_deps", lambda: [])
    monkeypatch.setattr(config, "check_permissions", lambda: [])
    monkeypatch.setattr("voiceio.hints.hint", lambda *a, **k: None)


def _doctor(monkeypatch, capsys, *argv):
    from voiceio.cli import main
    monkeypatch.setattr(sys, "argv", ["voiceio", "doctor", *argv])
    with pytest.raises(SystemExit):
        main()
    return capsys.readouterr().out


def test_doctor_report_yes_posts_scrubbed_comment(monkeypatch, capsys, doctor_env, posted):
    out = _doctor(monkeypatch, capsys, "--report", "--yes",
                  "--comment", f"worked, {FAKE_USER} here")
    assert len(posted) == 1
    _assert_private(posted[0])
    _assert_private(out)
    assert "comment: worked, <user> here" in posted[0]
    assert "https://swarmmemo.com/e/r1" in out


def test_doctor_report_without_tty_or_yes_does_not_post(monkeypatch, capsys, doctor_env, posted):
    _tty(monkeypatch, False)
    out = _doctor(monkeypatch, capsys, "--report")
    assert posted == []
    assert "voiceio " in out and "Not posted" in out


def test_doctor_without_report_never_posts(monkeypatch, capsys, doctor_env, posted):
    out = _doctor(monkeypatch, capsys)
    assert posted == [] and "PUBLICLY" not in out


# ── after setup ──

def test_after_setup_enter_skips_silently(monkeypatch, capsys, posted):
    _tty(monkeypatch, True)
    monkeypatch.setattr("builtins.input", lambda p: "")
    monkeypatch.setattr(report, "gather", lambda c: pytest.fail("no checks on skip"))
    report.offer_after_setup()
    assert posted == [] and "PUBLICLY" not in capsys.readouterr().out


def test_after_setup_comment_is_shown_confirmed_and_posted(monkeypatch, capsys, posted):
    _tty(monkeypatch, True)
    answers = iter(["went fine", "y"])
    monkeypatch.setattr("builtins.input", lambda p: next(answers))
    monkeypatch.setattr(report, "gather", lambda c: (None, f"voiceio x report\ncomment: {c}"))
    report.offer_after_setup()
    assert posted == ["voiceio x report\ncomment: went fine"]


def test_after_setup_never_raises(monkeypatch, capsys):
    _tty(monkeypatch, True)
    monkeypatch.setattr("builtins.input", lambda p: "it broke")

    def boom(c):
        raise RuntimeError("probe exploded")

    monkeypatch.setattr(report, "gather", boom)
    report.offer_after_setup()  # must not raise
    assert "Skipped" in capsys.readouterr().out


def test_after_setup_needs_a_terminal(monkeypatch, posted):
    _tty(monkeypatch, False)
    monkeypatch.setattr("builtins.input", lambda p: pytest.fail("must not prompt"))
    report.offer_after_setup()
    assert posted == []


def test_setup_wizard_offers_the_report(monkeypatch):
    from voiceio.cli import main
    calls = []
    monkeypatch.setattr("voiceio.setup.run_wizard", lambda: calls.append("wizard"))
    monkeypatch.setattr(report, "offer_after_setup", lambda: calls.append("offer"))
    monkeypatch.setattr("voiceio.hints.hint", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["voiceio", "setup"])
    main()
    assert calls == ["wizard", "offer"]


def test_network_guard_blocks_real_hosts():
    import socket
    s = socket.socket()
    try:
        with pytest.raises(ConnectionRefusedError):
            s.connect(("93.184.216.34", 443))
    finally:
        s.close()


def test_report_says_which_device_whisper_decodes_on():
    assert "device: cuda" in report.build_report(_health(whisper_device="cuda"), cfg=Config())
    assert "device:" not in report.build_report(_health(), cfg=Config())


def test_answers_drop_terminal_key_sequences():
    from voiceio.report import _clean_answer
    assert _clean_answer("[1;2B") == ""                      # the 1.24.9 report
    assert _clean_answer("\x1b[1;2B") == ""
    assert _clean_answer("dictate\x1b[D\x1b[C into Slack") == "dictate into Slack"
    assert _clean_answer("typo[A fixed\x07") == "typo fixed"
    assert _clean_answer("page[5~ down") == "page down"
    assert _clean_answer("see note [1] and [b]") == "see note [1] and [b]"
    # Ordinary bracketed text is not a key sequence (review, LOW).
    assert _clean_answer("[Ctrl+Alt+V] does nothing") == "[Ctrl+Alt+V] does nothing"
    assert _clean_answer("pick [A] or [B], see [Help]") == "pick [A] or [B], see [Help]"
    assert _clean_answer("dictate[D[C into Slack[A") == "dictate into Slack"
    # Nested pairs are kept whole (third review, LOW).
    assert _clean_answer("[C++ [lib]]") == "[C++ [lib]]"
    assert _clean_answer("use [A [B [C]]] now[A") == "use [A [B [C]]] now"
    assert _clean_answer("[[x]] and [D-pad [1]]") == "[[x]] and [D-pad [1]]"


@pytest.mark.parametrize("text", ["[C++]", "[A-Z]", "[3D audio]", "[F-keys]", "[Ctrl+Alt+V]",
                                  "use [C++] or [A-Z] then [3D audio]"])
def test_answers_keep_balanced_bracketed_text(text):
    """Second review: balanced brackets are writing, whatever starts them."""
    from voiceio.report import _clean_answer
    assert _clean_answer(text) == text


def test_answers_still_drop_key_sequences_next_to_bracketed_text():
    from voiceio.report import _clean_answer
    assert _clean_answer("[1;2B[C++] x\x1b[D [A") == "[C++] x"
    assert _clean_answer("a\x00b\x01c") == "abc"


def test_model_label_never_shows_a_local_path_even_with_a_runtime_prefix():
    from voiceio.report import _model_label
    for spec in ("cohere:~no_such_voiceio_user_xyz/ProjectLime/run", "cohere:/mnt/ProjectLime/run",
                 "sherpa:/home/someone/ProjectLime/sherpa", "/opt/ProjectLime/model.bin",
                 "~/ProjectLime", "whispercpp:/srv/ProjectLime.bin"):
        label = _model_label(spec)
        assert "ProjectLime" not in label and "someone" not in label and "no_such" not in label, label
    assert _model_label("cohere:~x/ProjectLime/run").startswith("cohere:")
    assert _model_label("small") == "small"
    assert _model_label("parakeet-tdt-0.6b-v2") == "parakeet-tdt-0.6b-v2"
    assert _model_label("cohere:cohere-transcribe-2.0-nano") == "cohere:cohere-transcribe-2.0-nano"
    assert "ProjectLime" not in _model_label("someorg/ProjectLime-asr")
