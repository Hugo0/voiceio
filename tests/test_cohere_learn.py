"""Unit tests for voiceio.learn.cohere (standalone LoRA trainer + run_model_spec)."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from voiceio.learn import cohere, train


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def test_base_detection_and_resolution():
    assert cohere.is_cohere_base("cohere-transcribe-2.0-nano") is True
    assert cohere.is_cohere_base("cohere-transcribe-2.0") is True
    assert cohere.is_cohere_base("CohereLabs/cohere-transcribe-2.0-nano") is True
    assert cohere.is_cohere_base("cohere:/tmp/my-run") is True
    assert cohere.is_cohere_base("small") is False
    assert cohere.is_cohere_base("parakeet-tdt-0.6b-v2") is False

    assert cohere.resolve_base_id("cohere-transcribe-2.0-nano") == "CohereLabs/cohere-transcribe-2.0-nano"
    assert cohere.resolve_base_id("cohere:cohere-transcribe-2.0-nano") == "CohereLabs/cohere-transcribe-2.0-nano"
    assert cohere.resolve_base_id("cohere:/tmp/custom") == "/tmp/custom"


def test_load_wav_16k_and_read_dataset_rows(tmp_path: Path):
    wav_path = tmp_path / "clip.wav"
    _write_wav(wav_path, np.zeros(16000, dtype=np.float32), sr=16000)
    arr = cohere.load_wav_16k(wav_path)
    assert arr.dtype == np.float32
    assert arr.shape == (16000,)

    # Resampling 8 kHz -> 16 kHz
    wav_8k = tmp_path / "clip8k.wav"
    _write_wav(wav_8k, np.zeros(8000, dtype=np.float32), sr=8000)
    arr2 = cohere.load_wav_16k(wav_8k)
    assert arr2.shape == (16000,)

    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        json.dumps({"file_name": "clip.wav", "text": "SwarmRider"}) + "\n"
        + json.dumps({"file_name": "missing.wav", "text": "ignored"}) + "\n"
        + json.dumps({"file_name": "clip8k.wav", "text": "  "}) + "\n",
        encoding="utf-8",
    )
    rows = cohere.read_dataset_rows(tmp_path, "train")
    assert len(rows) == 1
    assert rows[0]["text"] == "SwarmRider"
    assert rows[0]["file_name"] == str(wav_path)


def test_run_model_spec_recognizes_cohere_run(tmp_path: Path):
    run_dir = tmp_path / "v0007-cohere-transcribe-2.0-nano-20261207-1530"
    cohere_dir = run_dir / "cohere"
    cohere_dir.mkdir(parents=True)
    assert train.run_model_spec(run_dir, strict=True) is None
    assert train.run_model_spec(run_dir, strict=False) == f"cohere:{cohere_dir}"

    (cohere_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert train.run_model_spec(run_dir, strict=True) == f"cohere:{cohere_dir}"
