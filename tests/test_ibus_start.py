"""The IBus engine takes 1 to 4 s to start. The hotkey doesn't wait for it: a
dictation that begins before it is up is typed by the next working typer, to
its end, and the one after that by IBus."""
from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from voiceio.core.engine import Transcript
from voiceio.platform import Platform
from voiceio.typers.base import TyperBackend
from voiceio.typers.manager import TyperManager


def _until(cond, secs=5.0):
    deadline = time.monotonic() + secs
    while not cond():
        assert time.monotonic() < deadline, "never happened"
        time.sleep(0.005)


class _IBus:
    """IBusSession as the manager sees it. The engine starts when `launch` is
    set, and has its socket (is up) once `engine` is "up"."""

    def __init__(self):
        self.engine = "none"          # none | starting | up | crashed
        self.launch = threading.Event()
        self.ensured = 0
        self.claimed: list[int] = []

    def ensure_engine(self, activate=True):
        assert activate is False, "claimed the input source with no recording"
        self.ensured += 1
        assert self.launch.wait(5)
        if self.engine == "none":
            self.engine = "starting"

    def starting(self):
        return self.engine == "starting"

    def up(self):
        return self.engine == "up"

    def claim(self, rid):
        assert self.up(), "claimed for an engine that isn't there"
        self.claimed.append(rid)

    def release(self, rid):
        pass


class _Daemon:
    """The daemon's side: idle or in a dictation, under the hotkey lock."""

    def __init__(self, monkeypatch, *, others=("ydotool", "clipboard"), auto_fallback=True,
                 method="auto"):
        self.typers = {}
        for name in ("ibus", *others):
            t = self.typers[name] = MagicMock(spec=TyperBackend)
            t.name = name
            t.probe.return_value = MagicMock(ok=True, reason="")
            t.can_paste = MagicMock(return_value=True)
        missing = MagicMock(ok=False, reason="not installed", fix_hint="")
        absent = MagicMock(probe=MagicMock(return_value=missing))
        monkeypatch.setattr("voiceio.typers.create_typer_backend",
                            lambda name, platform, **kw: self.typers.get(name, absent))
        self.idle, self.lock, self.shutdown = True, threading.Lock(), threading.Event()
        self.ibus = _IBus()
        self.mgr = TyperManager(
            Platform(os="linux", display_server="wayland", desktop="gnome"),
            self.typers["ibus"], ibus=self.ibus, method=method, auto_fallback=auto_fallback,
            lock=self.lock, is_idle=lambda: self.idle,
            state=lambda: "idle" if self.idle else "recording", shutdown=self.shutdown)

    def start_dictation(self, rid) -> str:
        with self.lock:
            self.idle = False
            self.mgr.begin(rid)
            return self.mgr.typer.name

    def end_dictation(self, rid, text) -> None:
        self.mgr.type_with_fallback(text)
        self.mgr.end(rid)
        with self.lock:
            self.idle = True

    def typed(self) -> dict[str, list[str]]:
        return {n: [c.args[0] for c in t.type_text.call_args_list]
                for n, t in self.typers.items() if t.type_text.call_args_list}


@pytest.fixture
def daemon(monkeypatch):
    made = []

    def make(**kw):
        made.append(_Daemon(monkeypatch, **kw))
        return made[-1]
    yield make
    for d in made:
        d.shutdown.set()
        d.ibus.launch.set()


def test_start_does_not_wait_and_the_first_dictation_keeps_its_typer(daemon):
    d = daemon()
    d.mgr.prepare()                                   # returns: the engine isn't launched yet
    assert d.start_dictation(1) == "ydotool"
    d.ibus.launch.set()
    d.ibus.engine = "up"                              # in the middle of the dictation
    time.sleep(0.3)
    assert d.mgr.typer.name == "ydotool"
    d.end_dictation(1, "one")
    _until(lambda: d.mgr.typer.name == "ibus")
    assert d.mgr.typer is d.typers["ibus"]
    assert d.start_dictation(2) == "ibus"
    d.end_dictation(2, "two")
    assert d.typed() == {"ydotool": ["one"], "ibus": ["two"]}
    assert d.ibus.claimed == [2] and d.ibus.ensured == 1


def test_the_first_dictation_uses_ibus_when_it_is_up_in_time(daemon):
    d = daemon()
    d.ibus.launch.set()
    d.mgr.prepare()
    _until(d.ibus.starting)
    time.sleep(0.15)
    assert d.mgr.typer.name == "ydotool"              # launched is not up
    d.ibus.engine = "up"
    _until(lambda: d.mgr.typer.name == "ibus")
    assert d.start_dictation(1) == "ibus"


@pytest.mark.parametrize("kw", [{"others": ()}, {"others": ("clipboard",)},
                                {"auto_fallback": False}])
def test_with_no_other_typer_the_start_waits(daemon, kw):
    """Words said before IBus is up would go nowhere. Clipboard's probe
    passes with wtype installed, which cannot paste on GNOME or KDE."""
    d = daemon(**kw)
    threading.Timer(0.2, d.ibus.launch.set).start()
    d.mgr.prepare()
    assert d.ibus.launch.is_set() and d.mgr.typer.name == "ibus"


def test_an_engine_that_crashes_leaves_the_working_typer(daemon):
    d = daemon()
    d.ibus.engine = "crashed"
    d.ibus.launch.set()
    d.mgr.prepare()
    _until(lambda: not any(t.name == "ibus-start" for t in threading.enumerate()))
    assert d.mgr.typer.name == "ydotool"
    assert d.mgr.try_upgrade("health-check") is False  # started again, still not up
    assert d.ibus.ensured == 2 and d.mgr.typer.name == "ydotool"
    d.ibus.engine = "up"
    assert d.mgr.try_upgrade("health-check") is True
    assert d.mgr.typer.name == "ibus"


def test_a_chosen_ibus_outside_the_desktops_chain_waits(daemon):
    """KDE on X11: upkeep never comes back to an IBus that is not in the chain,
    so a first start that failed left it on xdotool until a restart."""
    d = daemon(method="ibus", others=("xdotool", "clipboard"))
    d.mgr.platform = Platform(os="linux", display_server="x11", desktop="kde")
    d.ibus.engine = "crashed"
    d.ibus.launch.set()
    d.mgr.prepare()
    assert d.mgr.typer.name == "ibus" and d.ibus.ensured == 1


def test_a_health_check_never_restarts_an_engine_that_is_starting(daemon):
    """A second launch kills the first: on a busy machine it never came up."""
    d = daemon()
    d.ibus.launch.set()
    d.mgr.prepare()
    _until(d.ibus.starting)
    assert d.mgr.try_upgrade("health-check") is False
    assert d.ibus.ensured == 1 and d.mgr.typer.name == "ydotool"


def test_a_typer_that_fails_meanwhile_hands_over_to_one_that_types(daemon):
    """Not to IBus: no recording has claimed the input source for it."""
    d = daemon()
    d.mgr.prepare()
    d.typers["ydotool"].type_text.side_effect = OSError("no /dev/uinput")
    d.start_dictation(1)
    d.end_dictation(1, "one")
    assert d.typed() == {"ydotool": ["one"], "clipboard": ["one"]}
    d.ibus.engine = "starting"
    d.mgr.typer = d.typers["ydotool"]
    assert d.mgr.reselect("streaming-failure") is True
    assert d.mgr.typer.name == "clipboard"


def test_text_no_typer_could_type_is_not_delivered(daemon):
    d = daemon(others=("ydotool",))
    d.mgr.prepare()
    d.typers["ydotool"].type_text.side_effect = OSError("no /dev/uinput")
    d.start_dictation(1)
    with pytest.raises(RuntimeError, match="no typer works"):
        d.mgr.type_with_fallback("one")


def test_an_engine_that_died_meanwhile_is_not_switched_to(daemon):
    d = daemon()
    d.mgr.prepare()
    d.start_dictation(1)
    d.ibus.launch.set()
    d.ibus.engine = "up"
    time.sleep(0.2)                                   # the thread now waits for idle
    d.ibus.engine = "crashed"
    d.end_dictation(1, "one")
    time.sleep(0.3)
    assert d.mgr.typer.name == "ydotool"


def test_ydotool_with_nothing_to_paste_with_is_no_stand_in(daemon):
    """Its probe passes, but on a German layout it can only paste."""
    d = daemon()
    d.typers["ydotool"].can_paste.return_value = False
    d.idle = False                                    # a later switch can't hide it
    d.ibus.launch.set()
    d.ibus.engine = "up"
    d.mgr.prepare()
    assert d.mgr.typer.name == "ibus" and d.ibus.ensured == 1


@pytest.mark.parametrize("setting", ["final", "off"])
@pytest.mark.parametrize("again", [False, True], ids=["batch", "paste-last"])
def test_the_app_says_so_and_leaves_the_text_on_the_clipboard(monkeypatch, daemon, again, setting):
    from test_robustness import _make_vio
    d = daemon(others=("ydotool",))
    d.typers["ydotool"].type_text.side_effect = OSError("no /dev/uinput")
    d.mgr.typer = d.typers["ydotool"]
    vio, _, _ = _make_vio()
    vio._typers, vio._streaming = d.mgr, False
    vio.cfg.output.copy_to_clipboard = setting
    copied, kept, told = [], [], []
    monkeypatch.setattr("voiceio.clipboard_read.copy_text", lambda t: copied.append(t) or True)
    monkeypatch.setattr(vio, "_notify_delivery_failed", lambda part=False: told.append(1))
    monkeypatch.setattr(vio, "_play_feedback", lambda t: pytest.fail("chimed"))
    monkeypatch.setattr(vio.engine, "transcribe", lambda a, bias=None, pipeline=None: Transcript("one", "one"))
    monkeypatch.setattr(vio.engine, "commit", lambda t, **k: kept.append(k["extra"]))
    if again:
        vio._untyped.texts[0, 1] = "one"
        vio._paste_now("one", dict(vio._untyped.texts))
        assert vio._untyped.texts == {(0, 1): "one"}      # until it is typed
    else:
        sm = vio._get_sm()
        sm.begin_recording()
        gen, rid, _ = sm.stop_recording(streaming=False)
        sm.begin_batch(gen)
        vio._finish(np.zeros(16000, np.float32), gen, rid, 1.0)
        assert kept[0]["delivery_failed"] is True and told and list(vio._untyped.texts.values()) == ["one"]
    assert copied == ([] if setting == "off" else ["one"])


def test_output_counts_from_the_moment_it_is_handed_over(monkeypatch):
    """Batch mode is idle again before its thread types: a swap to IBus in
    between would commit through a source nobody claimed."""
    from test_robustness import _make_vio
    vio, _, _ = _make_vio()
    monkeypatch.setattr(threading.Thread, "start", lambda self: None)   # not run yet
    with vio._hotkey_lock:
        vio._output_thread(lambda: None)
    ibus = MagicMock(spec=TyperBackend)
    ibus.name = "ibus"
    assert vio._typers.swap_typer(ibus, "ibus-ready") is False
