"""ZONOS3-Mini on Apple Silicon: voices, long texts and stopping."""
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from voiceio.config import TTSConfig
from voiceio.tts import chain
from voiceio.tts import zonos3_mlx_engine as z
from voiceio.tts.base import SynthesisStopped


@pytest.fixture
def mlx():
    """A fake mlx-audio: records the models loaded and the generate() calls."""
    seen = SimpleNamespace(loaded=[], calls=[])

    def generate(**kw):
        seen.calls.append(kw)
        yield SimpleNamespace(audio=[0.0, 0.5], sample_rate=44100)
        yield SimpleNamespace(audio=[-2.0], sample_rate=44100)

    def load_model(name, revision=None):
        seen.loaded.append(name)
        assert (revision is None) == (name != z.MODEL), "ours is pinned"
        return SimpleNamespace(generate=generate, voices=["jett", "savannah"])

    utils = SimpleNamespace(load_model=load_model)
    with patch.dict("sys.modules", {"mlx_audio": MagicMock(), "mlx_audio.tts": MagicMock(),
                                    "mlx_audio.tts.utils": utils}):
        yield seen


def test_a_built_in_voice(mlx):
    engine = z.Zonos3MLXEngine()
    audio, rate = engine.synthesize("Hello.", "", 1.0)
    engine.synthesize("Hello.", "Jett", 1.2)
    assert mlx.loaded == [z.MODEL]                  # loaded once, then reused
    assert [c["voice"] for c in mlx.calls] == ["savannah", "jett"]
    assert mlx.calls[1]["speed"] == 1.2
    assert rate == 44100 and audio.dtype == np.int16
    assert audio.tolist() == [0, 16383, -32767]     # clipped, not wrapped


def test_an_unknown_voice_names_the_ones_there_are(mlx):
    with pytest.raises(ValueError, match="jett, savannah"):
        z.Zonos3MLXEngine().synthesize("Hello.", "nobody", 1.0)
    assert not mlx.calls


def test_a_recording_needs_no_transcript(mlx, tmp_path):
    ref = tmp_path / "me.wav"
    with pytest.raises(FileNotFoundError):
        z.Zonos3MLXEngine().synthesize("Hello.", str(ref), 1.0)
    assert not mlx.loaded                           # said before the model loads
    ref.write_bytes(b"")
    z.Zonos3MLXEngine().synthesize("Hello.", str(ref), 1.0)
    assert mlx.calls[0]["ref_audio"] == str(ref) and "voice" not in mlx.calls[0]


def test_a_long_text_is_read_in_parts_and_loses_nothing(mlx):
    text = " ".join(f"This is sentence number {n}." for n in range(60)) + " " + "word " * 300
    parts = z._parts(text)
    assert len(parts) > 2 and max(map(len, parts)) <= z.MAX_CHARS
    assert " ".join(parts).split() == text.split()
    assert z._parts("x" * 1300) == ["x" * 600, "x" * 600, "x" * 100]
    audio, rate = z.Zonos3MLXEngine().synthesize(text, "", 1.0)
    assert len(mlx.calls) == len(parts)
    assert len(audio) == 3 * len(parts) + int(rate * z._PAUSE) * (len(parts) - 1)


def test_a_paragraph_is_read_on_its_own_and_followed_by_a_rest(mlx):
    audio, rate = z.Zonos3MLXEngine().synthesize("One. Two.\n\nThree.\n", "", 1.0)
    assert [c["text"] for c in mlx.calls] == ["One. Two.", "Three."]
    assert len(audio) == 6 + int(rate * z._PARAGRAPH)


def test_blank_text_loads_no_model(mlx):
    audio, _ = z.Zonos3MLXEngine().synthesize(" \n", "", 1.0)
    assert len(audio) == 0 and not mlx.loaded


def test_someones_own_model_loads_unpinned(mlx):
    z.Zonos3MLXEngine(model="me/my-zonos3").synthesize("Hello.", "", 1.0)
    assert mlx.loaded == ["me/my-zonos3"]


def test_a_stop_while_the_model_loads_reads_nothing(mlx):
    stop = threading.Event()
    engine = z.Zonos3MLXEngine()
    ensure = engine._ensure
    engine._ensure = lambda: (ensure(), stop.set())
    with pytest.raises(SynthesisStopped):
        engine.synthesize("Hello.", "", 1.0, stop)
    assert not mlx.calls


def test_it_stops_at_the_next_piece(mlx):
    stop = threading.Event()
    engine = z.Zonos3MLXEngine()
    engine._ensure()

    def generate(**kw):
        assert kw["stream"]
        yield SimpleNamespace(audio=[0.0], sample_rate=44100)
        stop.set()
        yield SimpleNamespace(audio=[0.0], sample_rate=44100)
        pytest.fail("went on after stop")

    engine._tts.generate = generate
    with pytest.raises(SynthesisStopped):
        engine.synthesize("Two pieces.", "", 1.0, stop=stop)
    assert not engine._lock.locked()


def test_a_model_name_of_another_engine_is_ignored():
    assert chain._create("zonos3-mlx", TTSConfig(model="en_US-lessac-medium"))._model == z.MODEL
    assert chain._create("zonos3-mlx", TTSConfig(model="me/ZONOS3-tuned"))._model == "me/ZONOS3-tuned"


@pytest.mark.parametrize("system, machine, missing, ok", [
    ("darwin", "arm64", "", True), ("darwin", "x86_64", "", False),
    ("linux", "aarch64", "", False), ("darwin", "arm64", "mlx_audio", False),
    ("darwin", "arm64", "mlx_audio.tts.models.zonos3", False)])
def test_probe(system, machine, missing, ok):
    with patch.object(z.sys, "platform", system), patch.object(z.platform, "machine", lambda: machine), \
            patch.object(z.importlib.util, "find_spec", lambda name: None if name == missing else object()):
        assert z.Zonos3MLXEngine().probe().ok is ok


def test_auto_never_picks_it():
    assert "zonos3-mlx" not in chain._AUTO_ORDER    # a download: only when asked for
