"""Input gain follows the recordings: down on clipping, up when very quiet,
never back to a level that clipped."""
from __future__ import annotations

import pytest

from voiceio import mic_gain
from voiceio.mic_gain import MicGain


class FakeSource:
    """Several microphones, one of them the default."""

    def __init__(self, volume, name="laptop"):
        self.name = name
        self.volumes = {name: volume}
        self.sets = []

    @property
    def volume(self):
        return self.volumes[self.name]

    @volume.setter
    def volume(self, v):
        self.volumes[self.name] = v

    def default(self):
        return self.name, self.name

    def get(self, source):
        return self.volumes[source]

    def set(self, source, v):
        self.sets.append((source, v))
        self.volumes[source] = v
        return True

    def plug_in(self, name, volume):
        self.volumes[name] = volume
        self.name = name


def _gain(volume=0.5):
    g = MicGain(enabled=False)
    g._source = FakeSource(volume)
    return g


def test_clipping_lowers_by_a_fifth():
    g = _gain(0.5)
    change = g.after_recording(peak=1.0, clip_ratio=0.02, secs=10)
    assert change.reason == "clipping" and g._source.volume == 0.4


def test_never_below_the_floor():
    g = _gain(0.11)
    g.after_recording(1.0, 0.02, 10)
    assert g._source.volume == mic_gain.FLOOR


def test_three_quiet_recordings_raise_but_not_to_a_level_that_clipped():
    g = _gain(0.5)
    g.after_recording(1.0, 0.02, 10)                 # 0.5 clipped -> 0.4
    for _ in range(2):
        assert g.after_recording(0.05, 0.0, 10) is None
    assert g.after_recording(0.05, 0.0, 10) is None  # third quiet one: would reach 0.5
    assert g._source.volume == 0.4                  # capped at 0.5 * 0.8: no oscillation


def test_quiet_without_any_clipping_history_raises():
    g = _gain(0.3)
    for _ in range(3):
        change = g.after_recording(0.05, 0.0, 10)
    assert change.new == round(0.3 / mic_gain.STEP, 2)


def test_short_or_dead_recordings_dont_count():
    g = _gain(0.3)
    for _ in range(5):
        assert g.after_recording(0.05, 0.0, 1.0) is None   # too short
        assert g.after_recording(0.0, 0.0, 10) is None     # muted mic: not a gain problem
    assert g._source.sets == []


def test_normal_level_resets_the_quiet_streak():
    g = _gain(0.3)
    g.after_recording(0.05, 0.0, 10)
    g.after_recording(0.05, 0.0, 10)
    g.after_recording(0.5, 0.0, 10)
    assert g.after_recording(0.05, 0.0, 10) is None


def test_a_chosen_device_is_left_alone():
    assert not MicGain(enabled=True, device="hw:1").active


def test_off_without_volume_tools(monkeypatch):
    # conftest: quiet_audio._which finds nothing in tests
    assert not MicGain(enabled=True).active


def test_failures_never_raise():
    g = _gain(0.5)
    g._source.get = lambda source: (_ for _ in ()).throw(RuntimeError("boom"))
    assert g.after_recording(1.0, 0.02, 10) is None


def test_before_recording_restores_when_external_app_raises_above_clip_ceiling():
    g = _gain(0.8)
    assert g.before_recording() is None

    # First recording clips at 0.8 -> lowered to 0.64, remembered as ceiling & last_good.
    g.after_recording(peak=1.0, clip_ratio=0.02, secs=5)
    assert g._source.volume == 0.64

    # Still below ceiling: untouched.
    g._source.volume = 0.70
    assert g.before_recording() is None
    assert g._source.volume == 0.70

    # Browser WebRTC AGC cranks it to 1.0 (above 0.8 ceiling): restored to 0.64.
    g._source.volume = 1.0
    change = g.before_recording()
    assert change is not None
    assert change.reason == "restored" and change.old == 1.0 and change.new == 0.64
    assert g._source.volume == 0.64


def test_another_microphone_starts_fresh_and_the_first_keeps_what_it_learned():
    g = _gain(0.14)
    g.before_recording()
    g.after_recording(1.0, 0.02, 10)                 # the laptop's clips at 14 %
    assert g._source.volume == 0.11

    g._source.plug_in("usb", 1.0)
    assert g.before_recording() is None
    for _ in range(3):
        g.after_recording(0.5, 0.0, 10)
        assert g.before_recording() is None
    assert g._source.volumes == {"laptop": 0.11, "usb": 1.0}

    g._source.name = "laptop"
    g._source.volume = 1.0                           # a browser raised it
    change = g.before_recording()
    assert change.reason == "restored" and g._source.volume == 0.11
    assert g._source.volumes["usb"] == 1.0


def test_quiet_recordings_on_two_microphones_are_not_added_up():
    g = _gain(0.3)
    g.after_recording(0.05, 0.0, 10)
    g.after_recording(0.05, 0.0, 10)
    g._source.plug_in("usb", 0.3)
    assert g.after_recording(0.05, 0.0, 10) is None
    assert g._source.sets == []


def test_a_microphone_switched_while_recording_is_not_judged():
    g = _gain(0.5)
    g.before_recording()
    g._source.plug_in("usb", 0.5)
    assert g.after_recording(1.0, 0.02, 10) is None
    assert g._source.sets == []


def test_a_microphone_without_a_name_is_lowered_but_not_remembered():
    g = _gain(0.5)
    g._source.default = lambda: ("laptop", None)
    assert g.after_recording(1.0, 0.02, 10).new == 0.4
    g._source.volume = 1.0
    assert g.before_recording() is None


WPCTL_INSPECT = """id 53, type PipeWire:Interface:Node
    alsa.card = "1"
  * device.id = "47"
  * node.description = "Wireless Microphone RX"
  * node.name = "alsa_input.usb-DJI.analog-stereo"
    node.nick = "RX"
"""


@pytest.mark.parametrize("tool, answers, asked, name", [
    ("wpctl", {"inspect": WPCTL_INSPECT, "get-volume": "Volume: 0.50\n"},
     ["set-volume", "53", "0.40"], "alsa_input.usb-DJI.analog-stereo"),
    ("pactl", {"get-default-source": "alsa_input.usb-DJI\n",
               "get-source-volume": "Volume: front-left: 32768 /  50% / -18.06 dB\n"},
     ["set-source-volume", "alsa_input.usb-DJI", "40%"], "alsa_input.usb-DJI"),
])
def test_the_tools_change_the_microphone_that_was_looked_at(monkeypatch, tool, answers, asked, name):
    import subprocess

    from voiceio import quiet_audio

    monkeypatch.setattr(quiet_audio, "_which", lambda t: t if t == tool else None)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=answers.get(argv[1], ""), stderr="")

    g = MicGain(run=run)
    assert g._source.default()[1] == name
    assert g.after_recording(1.0, 0.02, 10).new == 0.4
    assert calls[-1] == [tool, *asked]


def test_current_volume_and_doctor_mic_level_finding(monkeypatch, tmp_path):
    import subprocess
    import wave

    import numpy as np

    from voiceio import health, quiet_audio

    def _write_wav(path, samples):
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm.tobytes())

    monkeypatch.setattr(quiet_audio, "_which", lambda name: "/usr/bin/wpctl" if name == "wpctl" else None)

    def _fake_run(vol_str):
        def _run(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 0, stdout=f"Volume: {vol_str}\n", stderr="")
        return _run

    assert mic_gain.current_volume(run=_fake_run("0.65")) == 0.65

    # Clean recording + healthy volume -> ok
    _write_wav(tmp_path / "clean.wav", np.full(1600, 0.3, dtype=np.float32))
    ok, finding, hint = health.mic_level_finding(run=_fake_run("0.65"), recordings_dir=tmp_path)
    assert ok and "65%" in finding and "clip 0.0%" in finding and hint == ""

    # Software boost >100% -> flagged with PipeWire quirk hint
    ok, finding, hint = health.mic_level_finding(run=_fake_run("1.25"), recordings_dir=tmp_path)
    assert not ok and "125%" in finding and "software boost" in finding
    assert "block-source-volume" in hint

    # Clipped latest recording -> flagged with PipeWire quirk hint
    clipped = np.zeros(1600, dtype=np.float32)
    clipped[:400] = 1.0
    _write_wav(tmp_path / "clipped.wav", clipped)
    # Ensure clipped.wav has strictly newer mtime
    import os
    os.utime(tmp_path / "clipped.wav", (2000000000, 2000000000))
    ok, finding, hint = health.mic_level_finding(run=_fake_run("0.65"), recordings_dir=tmp_path)
    assert not ok and "clipped" in finding and "block-source-volume" in hint
