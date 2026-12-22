"""What the daemon does every 10 s while nobody dictates: next to nothing.

It used to start `systemctl` and two rounds of typer probes on every tick for
as long as a fallback typer was in use or one session variable was missing.
"""
from __future__ import annotations

import logging
import threading
from unittest.mock import MagicMock

import pytest

from voiceio import platform as plat
from voiceio.platform import Platform
from voiceio.typers import chain
from voiceio.typers.base import TyperBackend
from voiceio.typers.manager import TyperManager


def _backend(name, ok=True):
    b = MagicMock(spec=TyperBackend)
    b.name = name
    b.probe.return_value = MagicMock(ok=ok, reason="" if ok else "not installed")
    return b


@pytest.fixture
def backends(monkeypatch):
    made = {"ibus": _backend("ibus", ok=False), "ydotool": _backend("ydotool"),
            "clipboard": _backend("clipboard")}
    monkeypatch.setattr("voiceio.typers.create_typer_backend",
                        lambda name, platform, **kw: made[name])
    return made


def _mgr(typer, method="auto"):
    platform = Platform(os="linux", display_server="wayland", desktop="kde")
    return TyperManager(platform, typer, ibus=MagicMock(), method=method, auto_fallback=True,
                        lock=threading.Lock(), is_idle=lambda: True, state=lambda: "IDLE",
                        shutdown=threading.Event())


def test_an_upgrade_check_probes_only_better_typers_once(backends):
    assert "ydotool" in chain._get_chain(_mgr(backends["ydotool"]).platform)
    _mgr(backends["ydotool"]).try_upgrade("health-check")
    assert backends["ibus"].probe.call_count == 1
    backends["ydotool"].probe.assert_not_called()
    backends["clipboard"].probe.assert_not_called()


def test_a_chosen_typer_is_never_probed_for_an_upgrade(backends):
    assert _mgr(backends["ydotool"], method="ydotool").try_upgrade("health-check") is False
    backends["ibus"].probe.assert_not_called()


def test_an_upgrade_still_happens_when_a_better_typer_appears(backends):
    mgr = _mgr(backends["ydotool"])
    assert mgr.try_upgrade("health-check") is False
    backends["ibus"].probe.return_value = MagicMock(ok=True)
    assert mgr.try_upgrade("health-check") is True
    assert mgr.typer is backends["ibus"]


def test_the_same_answer_is_logged_once(backends, caplog):
    mgr = _mgr(backends["ydotool"])
    with caplog.at_level(logging.INFO, logger="voiceio"):
        mgr.try_upgrade("health-check")
        first = len(caplog.records)
        mgr.try_upgrade("health-check")
    assert first and len(caplog.records) == first


@pytest.fixture
def env(monkeypatch):
    """A session with none of the variables, and a count of systemctl calls."""
    for v in plat._GRAPHICAL_ENV_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(plat, "_graphical_env_complete", False)
    monkeypatch.setattr(plat, "_env_retry_secs", 10.0)
    monkeypatch.setattr(plat, "_env_next_check", 0.0)
    clock = [1000.0]
    monkeypatch.setattr(plat.time, "monotonic", lambda: clock[0])
    calls = []

    def show(*a, **k):
        calls.append(clock[0])
        return ""
    monkeypatch.setattr("subprocess.check_output", show)

    def hour():
        calls.clear()
        for _ in range(360):
            clock[0] += 10
            plat.import_graphical_env(periodic=True)
        return len(calls)
    return hour


def test_a_variable_that_never_comes_is_not_asked_for_forever(env, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")     # X11: WAYLAND_DISPLAY never comes
    assert env() < 15


def test_before_a_display_is_known_every_check_asks(env):
    """Started at boot, before anyone logged in."""
    assert env() == 360


def test_other_callers_always_ask(env, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")
    env()
    asked = MagicMock(return_value="XAUTHORITY=/run/x\n")
    monkeypatch.setattr("subprocess.check_output", asked)
    monkeypatch.setenv("XAUTHORITY", "")    # restored by monkeypatch afterwards
    monkeypatch.delenv("XAUTHORITY")
    plat.import_graphical_env()             # resume, start, a broken typer
    asked.assert_called_once()
