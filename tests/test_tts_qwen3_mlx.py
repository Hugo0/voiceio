"""Qwen3-TTS on Apple Silicon: which model and voice a request uses."""
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from voiceio.config import TTSConfig
from voiceio.tts import chain
from voiceio.tts import qwen3_mlx_engine as q
from voiceio.tts.base import SynthesisStopped


@pytest.fixture
def mlx():
    """A fake mlx-audio: records the models loaded and the generate() calls."""
    seen = SimpleNamespace(loaded=[], calls=[])

    def generate(**kw):
        seen.calls.append(kw)
        yield SimpleNamespace(audio=[0.0, 0.5], sample_rate=24000)
        yield SimpleNamespace(audio=[-2.0], sample_rate=24000)

    def load_model(name, revision=None):
        seen.loaded.append(name)
        assert (revision is None) == (name not in (q.BASE_MODEL, q.DESIGN_MODEL)), "ours are pinned"
        return SimpleNamespace(generate=generate)

    utils = SimpleNamespace(load_model=load_model)
    with patch.dict("sys.modules", {"mlx_audio": MagicMock(), "mlx_audio.tts": MagicMock(),
                                    "mlx_audio.tts.utils": utils}):
        yield seen


def test_a_description_designs_the_voice(mlx):
    engine = q.Qwen3MLXEngine(language="en")
    audio, rate = engine.synthesize("Hello.", "A calm man", 1.0)
    engine.synthesize("Hello.", "", 1.0)
    assert mlx.loaded == [q.DESIGN_MODEL]           # loaded once, then reused
    assert [c["instruct"] for c in mlx.calls] == ["A calm man", q.DEFAULT_VOICE]
    assert mlx.calls[0]["lang_code"] == "english"
    assert rate == 24000 and audio.dtype == np.int16
    assert audio.tolist() == [0, 16383, -32767]     # clipped, not wrapped


def test_a_recording_is_cloned_with_its_words(mlx, tmp_path):
    ref = tmp_path / "me.wav"
    ref.write_bytes(b"")
    engine = q.Qwen3MLXEngine()
    with pytest.raises(FileNotFoundError, match="me.txt"):
        engine.synthesize("Hello.", str(ref), 1.0)
    ref.with_suffix(".txt").write_text("What I said.\n")
    engine.synthesize("Hello.", str(ref), 1.0)
    assert mlx.loaded == [q.BASE_MODEL]
    assert mlx.calls[0]["ref_audio"] == str(ref) and mlx.calls[0]["ref_text"] == "What I said."


def test_a_missing_recording_is_an_error_not_a_description(mlx, tmp_path):
    with pytest.raises(FileNotFoundError):
        q.Qwen3MLXEngine().synthesize("Hello.", str(tmp_path / "gone.wav"), 1.0)
    assert not mlx.loaded


def test_it_stops_at_the_next_piece(mlx):
    stop = threading.Event()
    engine = q.Qwen3MLXEngine()
    engine._ensure(q.DESIGN_MODEL)

    def generate(**kw):
        assert kw["stream"]
        yield SimpleNamespace(audio=[0.0], sample_rate=24000)
        stop.set()
        yield SimpleNamespace(audio=[0.0], sample_rate=24000)
        pytest.fail("went on after stop")

    engine._tts = SimpleNamespace(generate=generate)
    with pytest.raises(SynthesisStopped):
        engine.synthesize("Two pieces.", "", 1.0, stop=stop)
    assert not engine._lock.locked()


def test_a_model_name_of_another_engine_is_ignored():
    assert chain._create("qwen3-mlx", TTSConfig(model="en_US-lessac-medium"))._model == ""
    mine = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"
    assert chain._create("qwen3-mlx", TTSConfig(model=mine))._model == mine


@pytest.mark.parametrize("system, machine, ok", [
    ("darwin", "arm64", True), ("darwin", "x86_64", False), ("linux", "aarch64", False)])
def test_probe_needs_apple_silicon(system, machine, ok):
    with patch.object(q.sys, "platform", system), patch.object(q.platform, "machine", lambda: machine), \
            patch.object(q.importlib.util, "find_spec", lambda name: object()):
        assert q.Qwen3MLXEngine().probe().ok is ok


def test_auto_never_picks_it():
    assert "qwen3-mlx" not in chain._AUTO_ORDER     # several GB: only when asked for


def test_a_configured_model_is_used_only_for_the_voice_it_can_do(mlx, tmp_path):
    ref = tmp_path / "me.wav"
    ref.write_bytes(b"")
    ref.with_suffix(".txt").write_text("What I said.")
    small = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"
    engine = q.Qwen3MLXEngine(model=small)
    engine.synthesize("Hello.", str(ref), 1.0)
    engine.synthesize("Hello.", "A calm man", 1.0)   # Base cannot design a voice
    assert mlx.loaded == [small, q.DESIGN_MODEL]


def test_a_stop_after_the_last_piece_still_counts(mlx):
    stop = threading.Event()
    engine = q.Qwen3MLXEngine()
    engine._ensure(q.DESIGN_MODEL)

    def generate(**kw):
        yield SimpleNamespace(audio=[0.0], sample_rate=24000)
        stop.set()

    engine._tts = SimpleNamespace(generate=generate)
    with pytest.raises(SynthesisStopped):
        engine.synthesize("One piece.", "", 1.0, stop=stop)


def test_a_request_stopped_early_loads_no_model(mlx):
    stop = threading.Event()
    stop.set()
    with pytest.raises(SynthesisStopped):
        q.Qwen3MLXEngine().synthesize("Hello.", "", 1.0, stop=stop)
    assert not mlx.loaded
