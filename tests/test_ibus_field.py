"""What the focused text field tells the IBus engine: that it is for a
password, and what is before the cursor."""
from __future__ import annotations

import importlib
import logging
import sys
import threading
import types
from unittest.mock import MagicMock

import pytest

from voiceio.ibus.joining import join
from voiceio.typers.ibus import IBusTyper

SECRET = "correct horse battery"


class _Text(str):
    @classmethod
    def new_from_string(cls, s):
        return cls(s)

    def get_text(self):
        return str(self)

    def append_attribute(self, *args):
        pass


class _Engine:
    """IBus.Engine, as far as the subclass uses it."""

    def __init__(self, **kwargs):
        self.out, self.asked = [], 0

    def hide_preedit_text(self):
        pass

    def update_preedit_text(self, text, cursor, visible):
        self.out.append(("preedit", str(text)))

    def commit_text(self, text):
        self.out.append(("commit", str(text)))

    def get_surrounding_text(self):
        self.asked += 1


@pytest.fixture
def module(monkeypatch):
    repository = types.ModuleType("gi.repository")
    repository.IBus = types.SimpleNamespace(
        Engine=_Engine, Factory=type("Factory", (), {}), Text=_Text,
        AttrType=types.SimpleNamespace(UNDERLINE=1), AttrUnderline=types.SimpleNamespace(SINGLE=1))
    repository.GLib = types.SimpleNamespace(idle_add=lambda fn, *a: fn(*a), timers=[],
                                            timeout_add=lambda ms, fn: repository.GLib.timers.append(fn))
    repository.GObject = types.SimpleNamespace()
    gi = types.ModuleType("gi")
    gi.require_version = lambda *a, **k: None
    gi.repository = repository
    monkeypatch.setitem(sys.modules, "gi", gi)
    monkeypatch.setitem(sys.modules, "gi.repository", repository)
    sys.modules.pop("voiceio.ibus.engine", None)
    module = importlib.import_module("voiceio.ibus.engine")
    monkeypatch.setattr(module, "_engine", module.VoiceIOEngine())
    yield module
    sys.modules.pop("voiceio.ibus.engine", None)


@pytest.fixture
def served(module, monkeypatch, tmp_path):
    """The engine behind its real socket."""
    path = tmp_path / "engine.sock"
    monkeypatch.setattr(module, "SOCKET_PATH", path)
    monkeypatch.setattr("voiceio.ibus.SOCKET_PATH", path)
    monkeypatch.setattr("voiceio.typers.ibus.SOCKET_PATH", path)
    stopping = threading.Event()
    thread = threading.Thread(target=module._socket_listener, args=(MagicMock(), stopping), daemon=True)
    thread.start()
    while not path.exists():
        stopping.wait(0.01)
    yield module._engine
    stopping.set()
    thread.join(3)


# ── password fields ──────────────────────────────────────────────────────

@pytest.mark.parametrize("purpose,hints", [(8, 0), (9, 0), (0, 4096)])   # PASSWORD, PIN, HIDDEN_TEXT
def test_nothing_is_shown_or_typed_in_a_password_field(module, purpose, hints):
    engine = module._engine
    engine.do_set_content_type(purpose, hints)
    engine.preedit("hello")
    engine.commit("hello")
    assert engine.out == []


def test_the_typer_knows_a_password_field_and_does_not_paste_into_it(served, monkeypatch):
    typer = IBusTyper()
    copied = []
    monkeypatch.setattr(typer, "_copy_to_clipboard", lambda text: copied.append(text) or True)
    monkeypatch.setattr(typer, "_simulate_paste", lambda: copied.append("pasted"))
    served.do_focus_in()
    served.do_set_content_type(8, 0)
    assert typer.into_password_field()
    typer.commit_text("hello")
    assert (served.out, copied, typer.refused) == ([], [], True)

    served.do_set_content_type(0, 0)
    assert not typer.into_password_field()
    typer.commit_text("hello")
    assert not typer.refused


def test_focus_moving_to_a_password_field_during_the_copy(served, monkeypatch):
    typer = IBusTyper()
    pasted = []
    monkeypatch.setattr(typer, "_copy_to_clipboard", lambda text: served.do_set_content_type(8, 0) or True)
    monkeypatch.setattr(typer, "_simulate_paste", lambda: pasted.append(1))
    served.do_focus_in()
    typer.commit_text("hello")
    assert (served.out, pasted, typer.refused) == ([], [], True)


@pytest.mark.parametrize("move", [
    lambda engine: engine.do_set_content_type(8, 0),
    lambda engine: (engine.do_focus_out(), engine.do_focus_in()),
], ids=["password", "another field"])
def test_the_rest_of_a_long_text_stays_out_of_another_field(module, move):
    engine, timers = module._engine, module.GLib.timers
    engine.do_focus_in()
    engine.commit("word " * 1500)
    assert timers[0]() and len(engine.out) == 2
    move(engine)
    assert not timers[0]() and len(engine.out) == 2


def test_a_deaf_engine_costs_half_a_second_not_a_whole_one(monkeypatch):
    asked = []
    monkeypatch.setattr("voiceio.typers.ibus.ask_engine", lambda query, secs: asked.append(secs))
    clock = iter([0.0, 0.5])
    monkeypatch.setattr("voiceio.typers.ibus.time.monotonic", lambda: next(clock))
    typer = IBusTyper()
    monkeypatch.setattr(typer, "_copy_to_clipboard", lambda text: True)
    monkeypatch.setattr(typer, "_simulate_paste", lambda: None)
    typer.commit_text("hello")
    assert asked == [0.5]


def test_a_field_that_says_so_a_moment_after_the_focus_is_still_seen(served):
    served.do_focus_in()
    threading.Timer(0.12, served.do_set_content_type, (8, 0)).start()
    assert IBusTyper().into_password_field(wait=1.0)


# ── continuing a sentence ────────────────────────────────────────────────

@pytest.mark.parametrize("before,text,joined", [
    ("Please send the", "Report by Friday.", " Report by Friday."),     # a name, for all we know
    ("I think that ", "The plan works.", "the plan works."),
    ("I think that", "The plan works.", " the plan works."),
    ("Apples, ", "And pears.", "and pears."),
    ("It is done.", "The next one is open.", " The next one is open."),
    ("Is it done?", "Yes.", " Yes."),
    ("Creo que ", "El plan funciona.", "el plan funciona."),
])
def test_text_is_fitted_to_the_sentence(before, text, joined):
    assert join(before, text) == joined


@pytest.mark.parametrize("before,text,after", [
    ("", "The plan works.", ""),
    ("First line.\n", "The plan works.", ""),
    ("Done. ", "The plan works.", ""),
    ("I met ", "Anna yesterday.", ""),
    ("I think ", "I'm late.", ""),
    ("I think ", "I am late.", ""),
    ("we work on ", "IT projects.", ""),
    ("Ich glaube, ", "Sie haben recht.", ""),
    ("say (", "The plan works.", ""),
    ('say "', "The plan works.", ""),
    ("https://example.com/", "report", ""),
    ("someone@example.", "com", ""),
    ("version 3.", "5", ""),
    ("wor", "king", "d"),
    ("これは", "ペンです", ""),
])
def test_text_stays_as_it_is_when_unsure(before, text, after):
    assert join(before, text, after) == text


def test_off_by_default_the_app_is_not_even_asked(served, module, monkeypatch):
    monkeypatch.setattr(module, "_continue_in", "en")   # left on by an earlier daemon
    typer = IBusTyper()
    typer.prepare()
    typer.into_password_field()     # answered after the line above was read
    served.do_focus_in()
    served.do_set_surrounding_text(_Text("I think that "), 13, 13)
    served.commit("The plan works.")
    assert served.asked == 0 and served._around == ("", "")
    assert served.out == [("commit", "The plan works.")]


def test_preview_and_final_text_are_fitted_alike(served, caplog):
    caplog.set_level(logging.DEBUG)
    typer = IBusTyper(continue_sentence="en")
    typer.prepare()
    typer.into_password_field()     # answered after the line above was read
    served.do_focus_in()
    assert served.asked
    served.do_set_surrounding_text(_Text(f"{SECRET} is OLD"), len(SECRET) + 4, len(SECRET) + 7)
    served.preedit("The plan")
    # an app that counts the preview as its own text
    served.do_set_surrounding_text(_Text(f"{SECRET} is the plan"), len(SECRET) + 12, len(SECRET) + 12)
    served.preedit("The plan works.")
    served.commit("The plan works.")
    assert served.out == [("preedit", "the plan"), ("preedit", "the plan works."),
                          ("commit", "the plan works.")]
    served.do_focus_out()
    assert served._around == ("", "")
    assert SECRET not in caplog.text


@pytest.mark.parametrize("purpose", [5, 6, 10])   # URL, e-mail address, terminal
def test_a_command_or_an_address_is_no_sentence(module, monkeypatch, purpose):
    monkeypatch.setattr(module, "_continue_in", "en")
    module._engine.do_set_content_type(purpose, 0)
    module._engine.do_set_surrounding_text(_Text("cd that"), 7, 7)
    module._engine.commit("The plan")
    assert module._engine.out == [("commit", "The plan")]


# ── the daemon ───────────────────────────────────────────────────────────

def _recording(rid):
    from test_cancel import _make_app
    from voiceio.app import _State
    app = _make_app()
    app._state, app._recording, app._session = _State.RECORDING, rid, MagicMock()
    return app, _State


def test_a_dictation_into_a_password_field_is_cancelled(monkeypatch):
    notes = []
    monkeypatch.setattr("voiceio.feedback.notify", lambda *a, **k: notes.append(a))
    app, State = _recording(4)
    session = app._session
    app._check_field(4, MagicMock(into_password_field=lambda wait: True))
    assert app._state == State.IDLE and len(notes) == 1
    session.cancel.assert_called_once()
    app.engine.commit.assert_not_called()


@pytest.mark.parametrize("rid,password", [(4, False), (3, True)])
def test_any_other_dictation_goes_on(rid, password):
    app, State = _recording(4)
    app._check_field(rid, MagicMock(into_password_field=lambda wait: password))
    assert app._state == State.RECORDING
