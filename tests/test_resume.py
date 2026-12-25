"""A suspend is noticed: time.monotonic() alone cannot see one."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from voiceio import power, watchdog
from voiceio.config import Config


def _watchdog(recording=False, **kw):
    return watchdog.Watchdog(
        Config(), decoder=MagicMock(), recorder=MagicMock(is_parked=False), typers=MagicMock(),
        ibus=MagicMock(), session=lambda: None, is_idle=lambda: not recording,
        is_recording=lambda: recording, on_decoder_failed=MagicMock(), on_hotkey=MagicMock(),
        **{"shutdown": threading.Event(), **kw})


@pytest.mark.parametrize("asleep,resumes", [([5, 5, 5, 5], 0), ([5, 5, 600, 600], 1),
                                            ([0, 20, 20, 40], 2)])
def test_each_suspend_is_followed_by_one_new_probe(monkeypatch, asleep, resumes):
    """The checks themselves come 10 s apart on the clock that stands still."""
    readings = iter(asleep)
    monkeypatch.setattr(power, "asleep_secs", lambda: next(readings))
    checks = iter([False, False] * 3 + [True] * 9)
    wd = _watchdog(shutdown=SimpleNamespace(wait=lambda secs: None, is_set=lambda: next(checks)))
    wd.on_resume, wd.check = MagicMock(), MagicMock()
    wd._loop()
    assert wd.on_resume.call_count == resumes and wd.check.call_count == 3


@pytest.mark.parametrize("mac,clock", [(False, "CLOCK_BOOTTIME"), (True, "CLOCK_MONOTONIC")])
def test_the_clock_that_counts_sleep(monkeypatch, mac, clock):
    ids = {"CLOCK_BOOTTIME": 7, "CLOCK_MONOTONIC": 6}
    if mac:
        del ids["CLOCK_BOOTTIME"]
    monkeypatch.setattr(power, "_IS_MAC", mac)
    monkeypatch.setattr(power, "time", SimpleNamespace(
        monotonic=lambda: 100.0, clock_gettime={ids[clock]: 700.0}.__getitem__, **ids))
    assert power.asleep_secs() == 600.0
    monkeypatch.setattr(power, "time", SimpleNamespace(monotonic=lambda: 100.0))    # Windows
    assert power.asleep_secs() == 0.0


def test_the_real_clocks_agree_while_awake():
    before = power.asleep_secs()
    time.sleep(0.01)
    assert abs(power.asleep_secs() - before) < 0.005


def test_a_resume_reopens_the_mic_but_not_under_a_recording():
    wd = _watchdog()
    wd._next_stream_retry = time.monotonic() + 300      # backing off since before
    wd.on_resume()
    wd._recorder.reopen_stream.assert_called_once()
    assert wd._next_stream_retry == 0
    wd = _watchdog(recording=True)
    wd.on_resume()
    wd._recorder.reopen_stream.assert_not_called()


@pytest.mark.parametrize("ask", ["check", "on_resume"])
def test_the_mic_of_a_recording_begun_meanwhile_is_left_alone(ask):
    wd = _watchdog()
    mic = wd._recorder
    mic.seen = (1, 1)

    def look(*a):                       # a press comes right after it
        mic.seen = (2, 2)
        return False, "no audio"
    mic.stream_health = look
    wd._is_recording = lambda: ask == "on_resume" and not look()
    getattr(wd, ask)()
    mic.reopen_stream.assert_called_once_with((1, 1))
