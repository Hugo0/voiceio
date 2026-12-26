"""voiceio paste-last / copy-last: the last dictation, again."""
from __future__ import annotations

import queue
import sys
import threading
from unittest.mock import MagicMock, patch

import pytest

from voiceio import history
from voiceio.app import _State
from voiceio.config import Config, HistoryConfig
from voiceio.typers.base import TyperBackend


def _dictate(*texts):
    for text in texts:
        history.append(text, cfg=HistoryConfig())


def test_last_text():
    assert history.last_text() is None
    _dictate("first one", "second one")
    assert history.last_text() == "second one"


def _make_app(typer_name="wtype"):
    hotkey = MagicMock()
    hotkey.name = "socket"
    typer = MagicMock(spec=TyperBackend)
    typer.name = typer_name
    with patch("voiceio.app.hotkey_chain.select", return_value=hotkey), \
         patch("voiceio.app.typer_chain.select", return_value=typer), \
         patch("voiceio.app.build_decoder", return_value=MagicMock()), \
         patch("voiceio.app.plat.detect") as detect:
        detect.return_value = MagicMock(display_server="wayland", desktop="gnome")
        from voiceio.app import VoiceIO
        vio = VoiceIO(Config())
    vio._typers = MagicMock()
    vio._typers.typer.name = typer_name
    vio.typed = threading.Event()
    return vio


def test_paste_last_types_through_the_active_typer():
    _dictate("hello again")
    vio = _make_app("wtype")
    vio._typers.type_with_fallback.side_effect = lambda text: vio.typed.set()
    vio.paste_last()
    assert vio.typed.wait(5)
    vio._typers.type_with_fallback.assert_called_once_with("hello again")


@pytest.fixture
def told(monkeypatch):
    told = queue.SimpleQueue()
    monkeypatch.setattr("voiceio.feedback.notify", lambda title, body, **k: told.put(title + ": " + body))
    return told


@pytest.mark.parametrize("enabled, says", [(True, "no dictation in the history"), (False, "history is off")])
def test_paste_last_without_a_dictation_says_so(told, enabled, says):
    vio = _make_app("wtype")
    vio.cfg.history.enabled = enabled
    vio.paste_last()
    assert says in told.get(timeout=5)


@pytest.mark.parametrize("copied, says", [(True, "Ctrl+V"), (False, "voiceio doctor")])
def test_paste_last_that_fails_says_where_the_text_is(told, monkeypatch, copied, says):
    _dictate("hello again")
    vio = _make_app("wtype")
    vio._typers.type_with_fallback.side_effect = OSError
    monkeypatch.setattr("voiceio.clipboard_read.copy_text", lambda text: copied)
    vio.paste_last()
    assert says in told.get(timeout=5)


def test_a_damaged_history_does_not_keep_an_untyped_text_from_being_pasted(monkeypatch):
    vio = _make_app("wtype")
    vio._untyped.texts[0, 1] = "hello again"
    monkeypatch.setattr(history, "last_text", lambda: b"\xff".decode())
    vio._typers.type_with_fallback.side_effect = lambda text: vio.typed.set()
    vio.paste_last()
    assert vio.typed.wait(5)


def test_paste_last_with_ibus_pastes_from_the_clipboard():
    """Idle, voiceio's IBus engine holds no input source to commit through."""
    _dictate("hello again")
    vio = _make_app("ibus")
    clip = MagicMock()
    clip.type_text.side_effect = lambda text: vio.typed.set()
    vio._typers.clipboard_fallback.return_value = clip
    vio.paste_last()
    assert vio.typed.wait(5)
    clip.type_text.assert_called_once_with("hello again")
    vio._typers.type_with_fallback.assert_not_called()


@pytest.mark.parametrize("answers,typed,notes", [
    (["password"], [], 1),
    (["unfocused", "password"], [], 1),     # the field says so a moment after the focus
    (["password", "focused"], ["hello again"], 0),      # what the engine still had from before
    (["focused"], ["hello again"], 0),
])
def test_paste_last_asks_the_text_field(monkeypatch, answers, typed, notes):
    from voiceio.typers.ibus import IBusTyper
    vio, told, sent = _make_app("ibus"), [], []
    typer, left = IBusTyper(), list(answers)
    vio._typers.typer = typer
    monkeypatch.setattr("voiceio.typers.ibus.ask_engine",
                        lambda query, secs: left.pop(0) if len(left) > 1 else left[0])
    monkeypatch.setattr(typer, "_copy_to_clipboard", lambda text: True)
    monkeypatch.setattr(typer, "_send", lambda msg: msg.startswith("commit:") and sent.append(msg[7:]) or True)
    monkeypatch.setattr("voiceio.feedback.notify", lambda title, body, **k: told.append(body))
    vio._untyped.texts[0, 1] = "hello again"
    vio._paste_now("hello again", dict(vio._untyped.texts))
    assert (sent, len(told)) == (typed, notes)
    assert bool(vio._untyped.texts) is not bool(typed)
    vio._typers.clipboard_fallback.assert_not_called()
    vio._typers.begin.assert_called_once()      # the engine hears of the field only with the input source
    vio._typers.end.assert_called_once()


@pytest.mark.parametrize("state", [_State.RECORDING, _State.FINALIZING])
def test_paste_last_waits_out_a_dictation(state):
    _dictate("hello again")
    vio = _make_app()
    vio._state = state
    with patch.object(vio, "_output_thread") as spawn:
        vio.paste_last()
    spawn.assert_not_called()


def test_paste_last_without_history_does_nothing():
    vio = _make_app()
    with patch.object(vio, "_output_thread") as spawn:
        vio.paste_last()
    spawn.assert_not_called()


def test_paste_last_is_a_control_socket_command():
    vio = _make_app()
    vio._start_hotkeys()
    vio._hotkey.handle.assert_any_call("paste-last", vio.paste_last)


def _cli(monkeypatch, *argv):
    from voiceio import cli
    monkeypatch.setattr(sys, "argv", ["voiceio", *argv])
    cli.main()


def test_cli_paste_last_asks_the_daemon(monkeypatch):
    _dictate("hello again")
    sent = []
    monkeypatch.setattr("voiceio.hotkeys.socket_backend.send_command",
                        lambda c: sent.append(c) or True)
    _cli(monkeypatch, "paste-last")
    assert sent == ["paste-last"]


def test_cli_copy_last(monkeypatch, capsys):
    _dictate("hello again")
    copied = []
    monkeypatch.setattr("voiceio.clipboard_read.copy_text", lambda t: copied.append(t) or True)
    _cli(monkeypatch, "copy-last")
    assert copied == ["hello again"]
    assert "2 words" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["copy-last"])
def test_cli_without_history_fails(monkeypatch, capsys, command):
    sent = []
    monkeypatch.setattr("voiceio.hotkeys.socket_backend.send_command",
                        lambda c: sent.append(c) or True)
    with pytest.raises(SystemExit) as exc:
        _cli(monkeypatch, command)
    assert exc.value.code == 1 and sent == []
    assert "No dictation" in capsys.readouterr().err


def test_paste_last_asks_the_daemon_with_an_empty_history(monkeypatch, capsys):
    """It may hold words refused by a password field, which are in no history."""
    import argparse

    from voiceio import cli
    from voiceio.cli.history import cmd_paste_last
    sent = []
    monkeypatch.setattr(cli, "_send", sent.append)
    cmd_paste_last(argparse.Namespace())
    assert sent == ["paste-last"] and "history is empty" in capsys.readouterr().out


@pytest.mark.parametrize("field", ["focused", "unfocused"])
def test_a_text_that_is_only_copied_is_told_and_kept(monkeypatch, field):
    vio, told = _make_app("ibus"), []
    typer = vio._typers.typer
    typer.claimed_field.return_value, typer.refused, typer.unfinished = field, False, False
    typer.in_clipboard = field == "focused"
    vio._typers.clipboard_fallback.return_value = MagicMock(in_clipboard=True)
    monkeypatch.setattr("voiceio.feedback.notify", lambda title, body, **k: told.append(body))
    vio._untyped.texts[0, 1] = "hello again"
    vio._paste_now("hello again", dict(vio._untyped.texts))
    assert len(told) == 1 and "Ctrl+V" in told[0] and vio._untyped.texts
