"""Style per app: which app gets which, what a style may touch, and that it
never holds up a dictation or leaks what the user is doing."""
from __future__ import annotations

import json
import logging
import threading
from unittest.mock import MagicMock

import numpy as np
import pytest

from voiceio import config, focus, style
from voiceio.config import Config, StyleConfig
from voiceio.core.pipeline import Pipeline
from voiceio.focus import FocusedWindow

ON = StyleConfig(enabled=True)


# ── which app ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("app,title,wanted", [
    ("discord", "#general", "casual"),
    ("com.discordapp.Discord", "#general", "casual"),          # Flatpak
    ("Slack", "general", "casual"),
    ("org.telegram.desktop", "Anna", "casual"),
    ("org.signal.Signal", "Signal", "casual"),
    ("com.tinyspeck.slackmacgap", "", "casual"),               # macOS
    ("org.mozilla.Thunderbird", "Write: Hello", "formal"),
    ("libreoffice-writer", "a.odt", "formal"),
    ("code", "app.py - voiceio", "technical"),
    ("com.apple.Terminal", "", "technical"),
    ("org.gnome.Ptyxis", "~", "technical"),
    ("kitty", "~", "technical"),
    # browsers: the site, where the title names it
    ("firefox", "Inbox (3) - someone@example.com - Gmail — Mozilla Firefox", "formal"),
    ("google-chrome", "Inbox (3) - someone@example.com - Gmail - Google Chrome", "formal"),
    ("firefox", "(2) WhatsApp — Mozilla Firefox", "casual"),
    ("google-chrome", "(3) Discord | #general | Team - Google Chrome", "casual"),
    ("chromium", "general (Channel) - Team - Slack - Chromium", "casual"),
    ("google-chrome", "Notes - Google Docs - Google Chrome", "formal"),
    # everything else is left alone
    ("firefox", "Why Slack went down - Example News — Mozilla Firefox", "neutral"),
    ("firefox", "Slack went down today — Mozilla Firefox", "neutral"),
    ("firefox", "Discord: a history - Encyclopedia — Mozilla Firefox", "neutral"),
    ("firefox", "Mozilla Firefox", "neutral"),
    ("firefox", "", "neutral"),
    ("org.gnome.TextEditor", "Gmail", "neutral"),              # a title counts in a browser only
    ("org.example.Unknown", "Slack", "neutral"),
    ("", "", "neutral"),
])
def test_app_and_style(app, title, wanted):
    profile = style.profile_for(FocusedWindow(app, title), ON)
    assert profile.style == wanted, profile.reason


def test_unknown_desktop_is_neutral_and_a_terminal_field_is_a_terminal():
    assert style.profile_for(None, ON).style == "neutral"
    assert style.profile_for(FocusedWindow("", "", terminal=True), ON).style == "technical"


def test_the_users_own_entry_wins_and_may_name_a_level():
    cfg = StyleConfig(chat="casual polish", apps={"Slack": "neutral clean", "code": "typo"})
    own = style.profile_for(FocusedWindow("slack"), cfg)
    assert (own.style, own.level) == ("neutral", "clean")
    kind = style.profile_for(FocusedWindow("discord"), cfg)
    assert (kind.style, kind.level) == ("casual", "polish")
    wrong = style.profile_for(FocusedWindow("code"), cfg)
    assert wrong.style == "neutral" and "typo" in wrong.reason


# ── what a style touches ─────────────────────────────────────────────────

@pytest.mark.parametrize("name,said,written", [
    ("casual", "See you at eight.", "See you at eight"),
    ("casual", "The answer is no.", "The answer is no"),
    ("lowercase", "See you at eight.", "see you at eight"),
    ("technical", "Git push origin main.", "git push origin main"),
    ("technical", "Run “make test” — it’s quick.", 'Run "make test" - it\'s quick'),
])
def test_what_changes(name, said, written):
    assert style.apply(name, said, final=True) == written


@pytest.mark.parametrize("name", ["neutral", "formal", "casual", "technical"])
@pytest.mark.parametrize("text", [
    "", "Is it done?", "No!", "Wait...", "It works. Ship it.", "First.\nSecond.",
    "Bring pens, paper, etc.", "Vi ses kl.", "Äpfel, Birnen usw.", "Pane, vino ecc.", "Docker is down", "Git is a version control system",
    "Do not merge 3 of the 12 branches", "Ich komme nicht", "No vengas a las 5",
])
def test_what_does_not(name, text):
    assert style.apply(name, text, final=True) == text


@pytest.mark.parametrize("name", ["neutral", "formal"])
def test_full_sentences_keep_their_full_stop(name):
    assert style.apply(name, "See you at eight.", final=True) == "See you at eight."


def test_the_full_stop_stays_while_more_may_follow():
    assert style.apply("casual", "See you at eight.", final=False) == "See you at eight."


# ── in the pipeline ──────────────────────────────────────────────────────

def _process(profile=None, level="tidy", **parts):
    cfg = Config()
    cfg.polish.level = level
    return Pipeline.from_config(cfg, profile=profile, **parts)("um the the build works.", final=True).text


def test_style_and_level_come_from_the_profile():
    assert _process() == "The the build works."
    assert _process(style.Profile("casual")) == "The the build works"
    assert _process(style.Profile("casual", "clean")) == "The build works"
    assert _process(style.Profile("neutral", "raw")) == "um the the build works."
    assert _process(style.Profile("casual"), level="raw") == "um the the build works."


def test_a_model_hears_the_tone_and_its_full_stop_goes_too():
    seen = {}

    def edit(text, **kw):
        seen.update(kw)
        return "The build works now."
    editor = MagicMock(is_available=lambda: True, edit=edit)
    assert _process(style.Profile("casual", "polish"), postcorrect=editor) == "The build works now"
    assert "chat" in seen["tone"]
    assert _process(style.Profile("casual", "clean")).endswith("works")


# ── the daemon ───────────────────────────────────────────────────────────

def _daemon():
    from fakes import FakeDecoder
    from test_app_wiring import _make_vio
    decoder = FakeDecoder()
    decoder.transcribe.return_value = "see you at eight."
    return _make_vio(decoder)[0]


def test_off_by_default_no_app_is_looked_at(monkeypatch):
    looked = []
    monkeypatch.setattr(focus, "focused_app", lambda: looked.append(1))
    vio = _daemon()
    vio.on_hotkey()
    assert vio.recorder.is_recording and not looked
    assert not Config().style.enabled
    vio._session.cancel()


def test_recording_does_not_wait_for_the_app_and_its_name_is_not_logged(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    answer, asked = threading.Event(), threading.Event()

    def slow():
        asked.set()
        answer.wait(5)
        return FocusedWindow("discord", "quuxley")
    monkeypatch.setattr(focus, "focused_app", slow)
    vio = _daemon()
    vio.cfg.style.enabled = True
    vio.on_hotkey()
    assert asked.wait(5) and vio.recorder.is_recording
    session = vio._session
    general = session._pipeline
    answer.set()
    for _ in range(100):
        if session._pipeline is not general:
            break
        threading.Event().wait(0.02)
    assert session._pipeline("see you at eight.", final=True).text == "See you at eight"
    assert vio.engine.pipeline("see you at eight.", final=True).text == "See you at eight."
    assert "quuxley" not in caplog.text and "discord" not in caplog.text
    session.cancel()


def test_an_answer_too_late_never_styles_the_next_dictation(monkeypatch):
    monkeypatch.setattr(focus, "focused_app", lambda: FocusedWindow("discord"))
    vio = _daemon()
    vio.on_hotkey()
    general = vio._session._pipeline
    vio._apply_style(vio._recording - 1)
    assert vio._session._pipeline is general is vio._take(vio._recording).pipeline
    vio._session.cancel()


def test_without_streaming_the_style_reaches_the_final_text():
    vio = _daemon()
    audio = np.zeros(16000, dtype=np.float32)
    casual = vio.engine.pipeline_for(style.Profile("casual"))
    assert vio.engine.transcribe(audio, pipeline=casual).text == "See you at eight"
    assert vio.engine.transcribe(audio).text == "See you at eight."


def test_the_switch_applies_without_a_restart(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[polish]\nlevel = 'tidy'\n")
    cfg = config.load(path)
    config.set_value("style", "enabled", True, path)
    assert config.refresh_polish(cfg) and cfg.style.enabled


# ── where the desktop does not say ───────────────────────────────────────

@pytest.fixture
def gnome(monkeypatch):
    for var in ("HYPRLAND_INSTANCE_SIGNATURE", "SWAYSOCK", "NIRI_SOCKET"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(focus.sys, "platform", "linux")
    answers = {"x11": None, "engine": None}
    monkeypatch.setattr(focus, "_x11", lambda: answers["x11"])
    monkeypatch.setattr("voiceio.ibus.ask_engine", lambda query, timeout: answers["engine"])
    return answers


def test_gnome_asks_the_x_server_then_the_engine(gnome):
    assert focus.focused_app() is None
    gnome["engine"] = json.dumps({"app": "org.gnome.TextEditor", "title": "a", "terminal": False})
    assert focus.focused_app() == FocusedWindow("org.gnome.TextEditor", "a")
    gnome["engine"] = json.dumps({"app": "", "title": "", "terminal": True})
    assert focus.focused_app() == FocusedWindow("", "", terminal=True)
    gnome["x11"] = FocusedWindow("discord", "#general")
    assert focus.focused_app() == FocusedWindow("discord", "#general")


def test_the_compositors_own_nameless_x_window_is_no_app(gnome):
    gnome["x11"] = FocusedWindow("mutter guard window", "")
    assert focus.focused_app() is None
    gnome["engine"] = "not json"
    assert focus.focused_app() is None


def test_macos_asks_the_system(monkeypatch):
    monkeypatch.setattr(focus.sys, "platform", "darwin")
    replies = {"front": "ASN:0x0-0x12012:", "info": '"CFBundleIdentifier"="com.apple.TextEdit"\n'}
    monkeypatch.setattr(focus, "_run", lambda argv: replies[argv[1]])
    assert focus.focused_app() == FocusedWindow("com.apple.TextEdit")
    replies["front"] = ""
    assert focus.focused_app() is None


# ── voiceio style ────────────────────────────────────────────────────────

def test_the_command_says_what_and_why(monkeypatch, capsys, tmp_path):
    from voiceio.cli.style import cmd_style
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(focus, "focused_app", lambda: FocusedWindow("Slack", "general"))
    cmd_style(MagicMock(switch="on", secs=0.0))
    assert "is on" in capsys.readouterr().out
    cmd_style(MagicMock(switch=None, secs=0.0))
    out = capsys.readouterr().out
    assert "casual" in out and "Slack is a known chat app" in out


# ── a "." that is a word ─────────────────────────────────────────────────

@pytest.mark.parametrize("said,typed", [
    ("Git add .", "git add ."), ("cd ..", "cd .."), ("Git add . && git status", "git add . && git status"),
    ("Git push origin main.", "git push origin main"), ("The build is broken .", "The build is broken"),
])
def test_technical_text_keeps_a_dot_on_its_own(said, typed):
    pipeline = Pipeline.from_config(Config(), profile=style.Profile("technical"))
    assert pipeline(said, final=True).text == typed
    assert style.apply("technical", typed, final=True) == typed


# ── an app set to raw ────────────────────────────────────────────────────

@pytest.mark.parametrize("window,secs,allowed", [
    (FocusedWindow("Slack"), 0.0, True),
    (FocusedWindow("Slack"), 0.1, True),                # answered while the model waits
    (FocusedWindow("org.gnome.Console"), 0.1, False),
    (FocusedWindow("Slack"), 9.0, False),               # not in time
    (None, 0.0, False),                                 # this desktop does not say
])
def test_no_model_before_a_raw_app_is_ruled_out(monkeypatch, window, secs, allowed):
    from test_cancel import _make_app
    from voiceio import app as app_module
    app = _make_app()
    app.cfg = Config(style=StyleConfig(enabled=True, chat="casual", terminal="raw"))
    app._typers.typer.name = "xdotool"
    app._takes = {4: app_module._Take(app=app_module._AppLookup())}
    monkeypatch.setattr(app_module, "_APP_LOOKUP_SECS", 0.5)
    never = threading.Event()
    monkeypatch.setattr(focus, "focused_app", lambda: (never.wait(secs), window)[1])
    threading.Thread(target=app._apply_style, args=(4,), daemon=True).start()
    if secs == 0.0:
        app._takes[4].app.done.wait(2)
    assert app._may_use_model(4) is allowed
    never.set()
    app.cfg.style.terminal = "technical"        # no app is raw: nothing to wait for
    app._takes = {5: app_module._Take(app=app_module._AppLookup())}
    assert app._may_use_model(5)


def test_no_model_gets_what_was_said_into_a_password_field():
    from test_cancel import _make_app
    app = _make_app()
    app.cfg = Config()
    app._typers.typer.name = "ibus"
    app._typers.typer.into_password_field.return_value = True
    assert not app._may_use_model(4)
    app._typers.typer.into_password_field.return_value = False
    assert app._may_use_model(4)
