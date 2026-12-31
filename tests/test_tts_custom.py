"""Tests for custom-voice TTS: Piper local .onnx paths, OpenAI-compat TTS engine,
and voiceio.learn.qwen3_tts (dataset prep + HTTP speech server)."""
from __future__ import annotations

import json
import os
import threading
from http.server import HTTPServer
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from voiceio.config import TTSConfig
from voiceio.learn.qwen3_tts import (
    TARGET_SR,
    _write_mono_wav,
    estimate_snr_db,
    make_speech_handler,
    prepare_dataset,
    speech_duration_secs,
)
from voiceio.tts import chain
from voiceio.tts.openai_engine import OpenAITTSEngine
from voiceio.tts.piper_engine import PiperEngine


def _sine_wav(secs: float, sr: int = TARGET_SR, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(secs * sr), dtype=np.float32) / sr
    return (amp * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


# ── OpenAI-compatible HTTP TTS engine ────────────────────────────────────


def test_openai_tts_local_end_to_end_with_qwen3_handler():
    """OpenAITTSEngine talks cleanly to qwen3_tts.make_speech_handler over loopback."""
    expected_sr = 24000
    calls: list[tuple[str, str]] = []

    def fake_synth(text: str, lang: str):
        calls.append((text, lang))
        return _sine_wav(0.25, sr=expected_sr), expected_sr

    server = HTTPServer(("127.0.0.1", 0), make_speech_handler(fake_synth))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cfg = TTSConfig(engine="openai", base_url=f"http://127.0.0.1:{port}/v1")
        with patch.dict(os.environ, {}, clear=True):
            engine = chain.select(cfg, allow_network=False)
            assert isinstance(engine, OpenAITTSEngine)
            audio, sr = engine.synthesize("Tests are green.", voice="custom", speed=1.0)
        assert sr == expected_sr
        assert audio.dtype == np.int16
        assert len(audio) == int(0.25 * expected_sr)
        assert calls == [("Tests are green.", "")]
    finally:
        server.shutdown()
        server.server_close()


def test_openai_tts_blocks_remote_when_network_disallowed():
    cfg = TTSConfig(
        engine="openai",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
    )
    assert chain.select(cfg, allow_network=False) is None


def test_openai_tts_remote_requires_api_key():
    with patch.dict(os.environ, {}, clear=True):
        engine = OpenAITTSEngine(base_url="https://api.openai.com/v1", api_key="")
        probe = engine.probe()
        assert probe.ok is False
        assert "api_key" in probe.reason


@pytest.mark.parametrize("url, key", [
    ("https://api.openai.com/v1", "sk-proj-env"), ("https://tts.example.org/v1", ""),
    ("http://localhost:8880/v1", "local"),
])
def test_openai_tts_sends_the_env_key_to_openai_only(url, key):
    with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-proj-env"}, clear=True):
        engine = OpenAITTSEngine(base_url=url)
        assert engine._resolve_key() == key
        assert engine.probe().ok is bool(key)


# ── Custom local Piper .onnx path ────────────────────────────────────────


def test_piper_loads_explicit_local_onnx_without_downloading(tmp_path):
    onnx_file = tmp_path / "custom_voice.onnx"
    json_file = tmp_path / "custom_voice.onnx.json"
    onnx_file.write_bytes(b"fake-onnx")
    json_file.write_text("{}", encoding="utf-8")

    fake_voice = MagicMock()
    fake_voice.config.sample_rate = 22050
    fake_piper = MagicMock()
    fake_piper.PiperVoice.load.return_value = fake_voice
    fake_dl = MagicMock()

    with patch.dict("sys.modules", {"piper": fake_piper, "piper.download_voices": fake_dl}):
        eng = PiperEngine(model=str(onnx_file))
        eng._ensure_voice()
        fake_dl.download_voice.assert_not_called()
        fake_piper.PiperVoice.load.assert_called_once()
        assert fake_piper.PiperVoice.load.call_args[0][0] == onnx_file
        assert fake_piper.PiperVoice.load.call_args.kwargs["config_path"] == json_file


def test_piper_missing_sidecar_raises_clear_error(tmp_path):
    onnx_file = tmp_path / "custom_voice.onnx"
    onnx_file.write_bytes(b"fake-onnx")

    fake_piper = MagicMock()
    fake_dl = MagicMock()
    with patch.dict("sys.modules", {"piper": fake_piper, "piper.download_voices": fake_dl}):
        eng = PiperEngine(model=str(onnx_file))
        with pytest.raises(FileNotFoundError, match="sidecar"):
            eng._ensure_voice()


# ── Qwen3-TTS dataset preparation (pure stdlib + NumPy, no GPU) ──────────


def test_qwen3_prepare_dataset_from_manifest(tmp_path):
    src = tmp_path / "src"
    out = tmp_path / "prepared"
    src.mkdir()

    # 3 good clips (4s, 6s, 8s at ~2.5 wps) + 1 too-short clip (0.5s) + 1 silent clip
    good_clips = [
        ("c1.wav", 4.0, "this is a clean four second sample with ten words"),
        ("c2.wav", 6.0, "this is a clean six second studio clip that should be picked as the reference"),
        ("c3.wav", 8.0, "another steady recording with clear pacing and enough words to pass the filter cleanly today"),
    ]
    rows = []
    for name, dur, text in good_clips:
        _write_mono_wav(src / name, _sine_wav(dur), TARGET_SR)
        rows.append({"audio": name, "text": text})
    _write_mono_wav(src / "short.wav", _sine_wav(0.5), TARGET_SR)
    rows.append({"audio": "short.wav", "text": "too short"})
    _write_mono_wav(src / "silent.wav", np.zeros(int(4 * TARGET_SR), dtype=np.float32), TARGET_SR)
    rows.append({"audio": "silent.wav", "text": "silent clip with enough words here today"})

    (src / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    meta = prepare_dataset(src, out)
    assert meta["clips"] == 3
    assert meta["skipped"]["duration"] == 1
    assert meta["skipped"]["silent"] == 1
    assert (out / "ref.wav").is_file()
    assert (out / "ref.txt").is_file()
    assert (out / "dataset.jsonl").is_file()
    assert (out / "meta.json").is_file()


def test_audio_metrics_helpers():
    wav = _sine_wav(2.0, sr=TARGET_SR)
    assert speech_duration_secs(wav, TARGET_SR) > 1.8
    # Pure tone over silence tail yields positive SNR
    padded = np.concatenate([np.zeros(TARGET_SR, dtype=np.float32), wav])
    assert estimate_snr_db(padded, TARGET_SR) > 20.0
