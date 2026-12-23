"""The setup/doctor mic test (`_streaming_test`): when it stops listening.

Runs the real loop on a fake clock and a fake sounddevice stream, so a
"delayed audio path" (IP-KVM, remote desktop) is seconds of silence first.
"""
from __future__ import annotations

import os
import signal
import sys
import types

import numpy as np
import pytest

from voiceio.core.decoders.base import Bias, DecodeError, DecodeResult
from voiceio.setup import speech

SR = 16000
CHUNK = 0.5


class _Clock:
    """time.time/sleep for the speech module; sleeping feeds the stream."""

    def __init__(self):
        self.now = 0.0
        self.stream = None

    def time(self):
        return self.now

    def sleep(self, secs):
        self.now += secs
        if self.stream is not None:
            self.stream.feed(self.now)


def _fake_sd(clock: _Clock, level, deliver: bool = True):
    """A sounddevice whose InputStream delivers 0.5 s chunks in clock time;
    `level(t)` is the speech amplitude of the audio recorded at t."""

    class InputStream:
        def __init__(self, samplerate, channels, dtype, blocksize, callback, device=None):
            self.cb = callback
            self.sent = 0
            clock.stream = self

        def start(self):
            pass

        def feed(self, now):
            while deliver and (self.sent + 1) * CHUNK <= now:
                t0 = self.sent * CHUNK
                n = int(SR * CHUNK)
                t = t0 + np.arange(n) / SR
                amp = level(t0)
                data = (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
                self.cb(data.reshape(-1, 1), n, None, None)
                self.sent += 1

        def stop(self):
            pass

        def close(self):
            pass

    return types.SimpleNamespace(InputStream=InputStream)


class _Model:
    """Recognizes "hello world" in any audio that holds a tone."""

    def __init__(self):
        self.calls = 0

    def decode(self, audio, *, final=False, bias=Bias()):
        assert final   # the text the user would keep
        self.calls += 1
        if np.max(np.abs(audio), initial=0.0) > 1e-3:
            return DecodeResult("hello world")
        return DecodeResult("")


@pytest.fixture
def run(monkeypatch):
    def _run(level, deliver=True):
        clock = _Clock()
        monkeypatch.setattr(speech, "time", clock)
        monkeypatch.setitem(__import__("sys").modules, "sounddevice",
                            _fake_sd(clock, level, deliver))
        text = speech._streaming_test(model=_Model(), language="en")
        return text, clock.now
    return _run


def _speech(start, length, amp=0.1):
    return lambda t: amp if start <= t < start + length else 0.0


def test_delayed_speech_is_waited_for(run, capsys):
    # The KVM case: 6 s of silence, then 3 s of speech.
    text, ended = run(_speech(6.0, 3.0))
    assert "hello world" in text.lower()
    assert ended >= 9.0 + speech._STOP_SILENCE_SECS - 1.0
    assert ended < 9.0 + speech._STOP_SILENCE_SECS + 2.0
    assert "No speech" not in capsys.readouterr().out


def test_prompt_speech_stops_soon_after_it_ends(run):
    # The normal case is no slower: speech at once, stop ~1.5 s after.
    text, ended = run(_speech(0.0, 2.0))
    assert text
    assert ended < 2.0 + speech._STOP_SILENCE_SECS + 1.5


def test_silence_waits_then_says_nothing_arrived(run, capsys):
    text, ended = run(lambda t: 0.0)
    assert text == ""
    assert speech._WAIT_FOR_SPEECH_SECS <= ended < speech._WAIT_FOR_SPEECH_SECS + 1.0
    out = capsys.readouterr().out
    assert f"No speech arrived within {speech._WAIT_FOR_SPEECH_SECS}s" in out
    assert "IP-KVM" in out and "keep talking" in out


def test_quiet_mic_recognized_words_count_as_speech(run):
    # Below the RMS threshold for its whole length, yet decodable: the words
    # alone keep the test going and end it once they stop changing.
    text, ended = run(_speech(5.0, 3.0, amp=0.005))
    assert text
    assert ended < speech._WAIT_FOR_SPEECH_SECS + speech._MAX_SPEECH_SECS


def test_long_speech_is_capped(run):
    text, ended = run(_speech(1.0, 60.0))
    assert text
    assert ended < 1.0 + speech._MAX_SPEECH_SECS + 1.5


def test_stream_with_no_audio_says_so(run, capsys):
    text, _ = run(lambda t: 0.0, deliver=False)
    assert text == ""
    assert "delivered no audio" in capsys.readouterr().out


@pytest.mark.parametrize("elapsed,heard_at,silent,stop", [
    (1.6, None, 1.6, False),     # initial silence alone never stops it
    (11.9, None, 11.9, False),
    (12.0, None, 12.0, True),
    (7.0, 6.0, 1.0, False),
    (8.0, 6.0, 1.5, True),
    (16.0, 6.0, 0.0, True),      # speech cap
])
def test_should_stop(elapsed, heard_at, silent, stop):
    assert speech._test_should_stop(elapsed, heard_at, silent) is stop


def test_late_voice_suggests_input_latency(run, capsys):
    run(_speech(2.5, 2.0))
    out = capsys.readouterr().out
    assert "voiceio config set audio.input_latency_ms 1900" in out


@pytest.mark.parametrize("start", [0.5, 1.5])   # normal reaction times
def test_prompt_voice_has_no_latency_hint(run, capsys, start):
    run(_speech(start, 2.0))
    assert "input_latency_ms" not in capsys.readouterr().out


def test_no_sound_has_no_latency_hint(run, capsys):
    run(lambda t: 0.0)
    assert "input_latency_ms" not in capsys.readouterr().out


@pytest.mark.parametrize("onset,ms", [
    (None, None), (0.4, None), (1.5, None), (1.8, None),
    (1.84, 1200), (2.06, 1500), (2.6, 2000), (9.0, 5000),
])
def test_latency_hint_value(onset, ms):
    hint = speech._latency_hint(onset)
    if ms is None:
        assert hint is None
    else:
        assert hint.endswith(f"audio.input_latency_ms {ms}")


def test_first_loud_sample_inside_a_block():
    block = np.zeros(SR // 2, dtype=np.float32)
    block[4000:] = 0.1
    assert speech._first_loud_sample(block.reshape(-1, 1), 0.01, SR) == 3840  # its 20 ms frame


# ── A mic that won't open ────────────────────────────────────────────────

class _PortAudioError(Exception):
    pass


def _failing_sd(fail_on: str, seen: dict):
    class InputStream:
        def __init__(self, samplerate, channels, dtype, blocksize, callback, device=None):
            seen["device"] = device
            if fail_on == "open":
                raise _PortAudioError("Error opening InputStream: Device unavailable [PaErrorCode -9985]")
            self.closed = False
            seen["stream"] = self

        def start(self):
            if fail_on == "start":
                raise _PortAudioError("Error starting stream: Invalid sample rate [PaErrorCode -9997]")

        def stop(self):
            pass

        def close(self):
            self.closed = True

    return types.SimpleNamespace(InputStream=InputStream, PortAudioError=_PortAudioError)


@pytest.mark.parametrize("fail_on", ["open", "start"])
def test_mic_that_wont_open_fails_the_test_without_crashing(monkeypatch, capsys, fail_on):
    seen: dict = {}
    monkeypatch.setitem(__import__("sys").modules, "sounddevice", _failing_sd(fail_on, seen))
    model = _Model()
    assert speech._streaming_test(model=model, language="en") == ""
    out = capsys.readouterr().out
    assert "Couldn't open the default microphone" in out
    assert "PaErrorCode" in out
    assert "voiceio doctor" in out and "pipewire-alsa" in out
    assert "audio.device" in out
    assert "Speak now" not in out
    assert model.calls == 0
    if fail_on == "start":
        assert seen["stream"].closed


def test_mic_test_uses_the_configured_device(monkeypatch, capsys, tmp_path):
    from voiceio import config
    cfg = tmp_path / "config.toml"
    cfg.write_text('[audio]\ndevice = "USB Mic"\n')
    monkeypatch.setattr(config, "CONFIG_PATH", cfg)
    seen: dict = {}
    monkeypatch.setitem(__import__("sys").modules, "sounddevice", _failing_sd("open", seen))
    speech._streaming_test(model=_Model(), language="en")
    assert seen["device"] == "USB Mic"
    assert "Couldn't open the microphone 'USB Mic'" in capsys.readouterr().out


@pytest.mark.parametrize("given,device", [("default", None), ("", None), ("hw:1", "hw:1")])
def test_mic_device_explicit(given, device):
    assert speech._mic_device(given) == device


def test_mic_device_defaults_to_the_default_input(monkeypatch, tmp_path):
    from voiceio import config
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "none.toml")
    assert speech._mic_device(None) is None


# ── Ctrl-C and a model that fails ────────────────────────────────────────

@pytest.mark.skipif(sys.platform == "win32", reason="os.kill sends no Ctrl-C there")
def test_ctrl_c_ends_the_test_but_not_a_decode(monkeypatch):
    """It cut a decode short, whose answer the next one then waited for."""
    before = signal.getsignal(signal.SIGINT)

    class Model(_Model):
        whole = 0

        def decode(self, audio, **kw):
            if self.calls == 0:
                os.kill(os.getpid(), signal.SIGINT)
            out = super().decode(audio, **kw)
            self.whole += 1
            return out
    clock, model = _Clock(), Model()
    monkeypatch.setattr(speech, "time", clock)
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sd(clock, _speech(0.0, 60.0)))
    assert "hello world" in speech._streaming_test(model=model, language="en").lower()
    assert model.whole == model.calls == 2      # the one under way, and the final one
    assert clock.now < 3
    assert signal.getsignal(signal.SIGINT) is before


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill sends no Ctrl-C there")
def test_nothing_said_after_ctrl_c_is_kept(monkeypatch):
    clock, heard = _Clock(), []

    class Model(_Model):
        def decode(self, audio, **kw):
            heard.append(len(audio))
            if len(heard) == 1:
                os.kill(os.getpid(), signal.SIGINT)
                clock.sleep(5)      # the microphone goes on while this decodes
            return super().decode(audio, **kw)
    monkeypatch.setattr(speech, "time", clock)
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sd(clock, _speech(0.0, 60.0)))
    speech._streaming_test(model=Model(), language="en")
    assert heard[1:] == heard[:1]


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill sends no Ctrl-C there")
def test_a_second_ctrl_c_leaves(monkeypatch):
    class Model(_Model):
        def decode(self, audio, **kw):
            os.kill(os.getpid(), signal.SIGINT)
            return super().decode(audio, **kw)
    clock, model = _Clock(), Model()
    monkeypatch.setattr(speech, "time", clock)
    # A test run started in the background is told to ignore Ctrl-C.
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sd(clock, _speech(0.0, 60.0)))
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    with pytest.raises(KeyboardInterrupt):
        speech._streaming_test(model=model, language="en")
    signal.signal(signal.SIGINT, before)


@pytest.mark.parametrize("bad_call", [1, 2])
@pytest.mark.parametrize("error", [DecodeError("decode timed out after 60s"),
                                   RuntimeError("worker crashed 3 times")])
def test_a_model_that_fails_ends_the_test_not_setup(monkeypatch, capsys, bad_call, error):
    class Model(_Model):
        def decode(self, audio, **kw):
            out = super().decode(audio, **kw)
            if self.calls == bad_call:
                raise error
            return out
    clock = _Clock()
    monkeypatch.setattr(speech, "time", clock)
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sd(clock, _speech(0.0, 0.6)))
    assert speech._streaming_test(model=Model(), language="en") == ""
    out = capsys.readouterr().out
    assert str(error) in out and "voiceio doctor" in out and "Transcribed successfully" not in out
