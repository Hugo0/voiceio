"""Tests for personal Qwen3-TTS dataset export (`voiceio learn tts`)."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from voiceio import config
from voiceio.learn import store, tts_voice


def _write_pcm16(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _clean_speech(secs: float, *, sr: int = 16000, noise: float = 0.001) -> np.ndarray:
    """Alternating active speech bursts + quiet pauses → high SNR."""
    rng = np.random.default_rng(1)
    n = int(secs * sr)
    t = np.arange(n, dtype=np.float32) / sr
    x = rng.normal(0, noise, n).astype(np.float32)
    # 70% speech tone, 30% quiet pause
    active = int(n * 0.7)
    x[:active] += 0.25 * np.sin(2.0 * np.pi * 220.0 * t[:active])
    return x


def test_measure_quality_distinguishes_clean_from_noisy():
    clean = _clean_speech(4.0, noise=0.001)
    noisy = _clean_speech(4.0, noise=0.15)
    qc = tts_voice.measure_quality(clean)
    qn = tts_voice.measure_quality(noisy)
    assert qc.snr_db > 25.0
    assert qn.snr_db < 15.0
    assert qc.clipped_frac == 0.0
    assert qc.voiced_frac >= 0.65


def test_resample_linear_preserves_duration_and_bounds():
    x = _clean_speech(2.0, sr=16000)
    y = tts_voice.resample_linear(x, 16000, 24000)
    assert len(y) == 48000
    assert y.dtype == np.float32
    assert np.max(np.abs(y)) <= 1.0


def test_export_qwen_tts_selects_clean_desktop_clips_and_writes_manifest(tmp_path):
    rec = config.RECORDINGS_DIR
    rec.mkdir(parents=True, exist_ok=True)
    _write_pcm16(rec / "clean.wav", _clean_speech(6.0, noise=0.001))
    _write_pcm16(rec / "noisy.wav", _clean_speech(6.0, noise=0.18))
    _write_pcm16(rec / "phone.wav", _clean_speech(6.0, noise=0.001))

    config.HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"audio": "clean.wav", "ts": 1.0, "duration": 6.0, "text": "hello world from my clean studio mic", "source": "desktop"},
        {"audio": "noisy.wav", "ts": 2.0, "duration": 6.0, "text": "hello world from a very noisy room", "source": "desktop"},
        {"audio": "phone.wav", "ts": 3.0, "duration": 6.0, "text": "hello world from my mobile phone", "source": "phone"},
    ]
    config.HISTORY_PATH.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    for r in rows:
        store.add_label(r["audio"], [store.Segment(0.0, 6.0, r["text"])], "teacher:test")

    out = tmp_path / "tts-exp"
    stats = tts_voice.export_qwen_tts(out, target_minutes=5.0, min_snr_db=20.0)
    assert stats.clips == 1
    assert (out / "ref.wav").is_file()
    manifest_rows = [json.loads(ln) for ln in (out / "train_raw.jsonl").read_text().splitlines()]
    assert len(manifest_rows) == 1
    assert manifest_rows[0]["ref_audio"] == "ref.wav"
    assert "clean studio mic" in manifest_rows[0]["text"]
    with wave.open(str(out / manifest_rows[0]["audio"])) as wf:
        assert wf.getframerate() == tts_voice.TARGET_SR

    recipe = tts_voice.remote_recipe(out, speaker="hugo")
    assert "prepare_data.py" in recipe and "sft_12hz.py" in recipe and "hugo" in recipe


def test_export_qwen_tts_errors_when_no_clips_meet_snr(tmp_path):
    with pytest.raises(RuntimeError, match="no clean desktop clips"):
        tts_voice.export_qwen_tts(tmp_path / "empty", min_snr_db=25.0)
