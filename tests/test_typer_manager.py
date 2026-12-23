"""TyperManager owns the per-recording input-source lease."""
from __future__ import annotations

import threading
from unittest.mock import MagicMock

from voiceio.platform import Platform
from voiceio.typers.base import TyperBackend
from voiceio.typers.manager import TyperManager


def _manager(name: str) -> tuple[TyperManager, MagicMock]:
    typer = MagicMock(spec=TyperBackend)
    typer.name = name
    ibus = MagicMock()
    mgr = TyperManager(Platform(os="linux", display_server="wayland", desktop="gnome"), typer,
                       ibus=ibus, method="auto", auto_fallback=True, lock=threading.Lock(),
                       is_idle=lambda: True, state=lambda: "IDLE",
                       shutdown=threading.Event())
    return mgr, ibus


def test_ibus_typer_claims_the_source_for_a_recording():
    mgr, ibus = _manager("ibus")
    mgr.begin(7)
    mgr.end(7)
    ibus.claim.assert_called_once_with(7)
    ibus.release.assert_called_once_with(7)


def test_other_typers_never_claim_ibus():
    mgr, ibus = _manager("ydotool")
    mgr.begin(1)
    ibus.claim.assert_not_called()
    assert not mgr.pastes_from_clipboard


def test_clipboard_typer_pastes_from_clipboard():
    assert _manager("clipboard")[0].pastes_from_clipboard


def _component(monkeypatch, tmp_path, installed: bool) -> None:
    from voiceio.ibus import install
    dest = tmp_path / "voiceio.xml"
    if installed:
        dest.write_text("x")
    monkeypatch.setattr(install, "COMPONENT_DEST", dest)
    monkeypatch.setattr(install, "refresh_stale_launcher", lambda: False)


def test_start_never_waits_for_ibus(monkeypatch, tmp_path):
    """The hotkey and the mic start after prepare(): waiting for ibus-daemon
    there kept them dead for 15 s on every start without IBus."""
    _component(monkeypatch, tmp_path, installed=True)
    mgr, ibus = _manager("ydotool")
    came, swapped = threading.Event(), threading.Event()
    ibus.wait_for_daemon.side_effect = lambda: came.wait(5)
    mgr.try_upgrade = lambda reason: swapped.set()
    mgr.prepare()                   # returns while the wait still runs
    assert not swapped.is_set()
    came.set()
    assert swapped.wait(5)


def test_ibus_is_not_awaited_where_it_cannot_come(monkeypatch, tmp_path):
    _component(monkeypatch, tmp_path, installed=False)
    assert not _manager("ydotool")[0]._ibus_may_come()      # never set up
    _component(monkeypatch, tmp_path, installed=True)
    mgr, _ = _manager("ydotool")
    assert mgr._ibus_may_come()
    mgr._method = "ydotool"                                 # the user chose another
    assert not mgr._ibus_may_come()


def test_a_chosen_typer_that_failed_sits_out_too(monkeypatch):
    """output.method = "clipboard", and its paste fails: the next health check
    went straight back to it, for every dictation to fail first."""
    from voiceio.backends import ProbeResult
    from voiceio.typers import manager as m

    def make(name, *a, **k):
        typer = MagicMock(spec=TyperBackend)
        typer.name = name
        typer.probe.return_value = ProbeResult(ok=name != "ibus")
        return typer
    monkeypatch.setattr("voiceio.typers.create_typer_backend", make)
    now = [1000.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: now[0])
    mgr, _ = _manager("clipboard")
    mgr._method = "clipboard"
    mgr.typer.type_text.side_effect = OSError("paste failed")
    mgr.type_with_fallback("hi")
    fallback = mgr.typer.name
    assert fallback != "clipboard"
    mgr.try_upgrade("health-check")
    assert mgr.typer.name == fallback
    now[0] += m.DEMOTE_SECS + 1
    mgr.try_upgrade("health-check")
    assert mgr.typer.name == "clipboard"
