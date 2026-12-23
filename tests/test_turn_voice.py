"""The model that hears whether a turn has ended, without the model."""
from __future__ import annotations

import hashlib
import time

import numpy as np
import pytest

from voiceio.core.decoders import fetch
from voiceio.core.decoders.catalog import HubFiles
from voiceio.server.runtime import ServerRuntime
from voiceio.server.turn_voice import TurnVoice, VoiceStream, voice_kind


class Model:
    """Scores a frame by its loudness; its state is how much it has heard."""

    start = {"heard": 0}

    def step(self, audio, state):
        assert len(audio) == 2560
        return np.abs(audio).reshape(8, 320).mean(axis=1), {"heard": state["heard"] + 2560}


@pytest.mark.parametrize("size", [43, 512, 2560, 7000])
def test_the_score_is_of_the_latest_whole_frame(size):
    """Whatever the pieces, and asking changes nothing."""
    audio = np.repeat(np.arange(1, 41, dtype=np.float32) / 100, 320)    # 5 steps
    stream = VoiceStream(Model())
    for i in range(0, len(audio), size):
        stream.add(audio[i:i + size])
        frames = min(i + size, len(audio)) // 320
        assert stream.score() == stream.score() == pytest.approx(frames / 100)
    assert stream._state["heard"] == len(audio)


def test_kinds():
    assert [voice_kind(s) for s in (1.0, 0.4, 0.39, 0.3, 0.29, 0.0)] == [
        "finished", "finished", "unclear", "unclear", "trailing", "trailing"]


@pytest.fixture
def runtime():
    runtime = ServerRuntime.__new__(ServerRuntime)
    runtime._turn_voice = runtime._turn_voice_loading = None
    return runtime


def test_a_conversation_does_not_wait_for_the_model(runtime, monkeypatch):
    monkeypatch.setattr(TurnVoice, "fetch", classmethod(lambda cls: type("M", (), {
        "stream": lambda self: "a stream"})()))
    assert runtime.new_turn_voice() is None     # it is being loaded
    runtime._turn_voice_loading.join(10)
    assert runtime.new_turn_voice() == "a stream"


def test_without_the_model_the_text_decides(runtime, monkeypatch, caplog):
    tried = []

    def fetch_(cls):
        tried.append(time.monotonic())
        raise OSError("offline")
    monkeypatch.setattr(TurnVoice, "fetch", classmethod(fetch_))
    for _ in range(2):      # and the next conversation tries again
        assert runtime.new_turn_voice() is None
        runtime._turn_voice_loading.join(10)
    assert len(tried) == 2 and "the text decides" in caplog.text


def test_a_model_may_have_a_repository_only(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "models_dir", lambda: tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.onnx").write_bytes(b"weights")
    good, bad = hashlib.sha256(b"weights").hexdigest(), "0" * 64
    monkeypatch.setattr(HubFiles, "url", lambda self, name: (tmp_path / "src" / "a.onnx").as_uri())

    def get(name, sha256):
        hub = HubFiles("someone/model", "rev", (("onnx/a.onnx", sha256, 7),))
        return fetch.download_archive(name, "", "", 0, lambda d: (d / "onnx" / "a.onnx").is_file(),
                                      what="a.onnx", hub=hub)
    assert (get("m", good) / "onnx" / "a.onnx").read_bytes() == b"weights"
    with pytest.raises(OSError, match="checksum mismatch"):
        get("n", bad)
    assert not (tmp_path / "n").exists()
