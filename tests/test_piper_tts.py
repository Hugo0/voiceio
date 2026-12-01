"""Tests for voiceio.learn.piper_tts — local CPU Piper VITS voice trainer."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from voiceio.learn.piper_tts import (
    TARGET_SR,
    _write_wav22,
    build_train_argv,
    find_latest_checkpoint,
    parse_checkpoint_epoch,
    prepare_from_folder,
    resolve_base_checkpoint,
)


def _sine_wav(secs: float, sr: int = TARGET_SR, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(secs * sr), dtype=np.float32) / sr
    return (amp * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


def test_prepare_from_folder_manifest_and_filters(tmp_path):
    src = tmp_path / "src"
    out = tmp_path / "prepared"
    src.mkdir()

    # 2 clean clips (3.0s and 4.5s at ~2.5 wps), 1 too-short clip, 1 silent clip
    _write_wav22(src / "a.wav", _sine_wav(3.0))
    _write_wav22(src / "b.wav", _sine_wav(4.5))
    _write_wav22(src / "short.wav", _sine_wav(0.4))
    _write_wav22(src / "silent.wav", np.zeros(int(3.0 * TARGET_SR), dtype=np.float32))

    rows = [
        {"audio": "a.wav", "text": "hello | world this is a clean three second clip"},
        {"audio": "b.wav", "text": "this is another clear recording with steady pacing for piper training today"},
        {"audio": "short.wav", "text": "too short clip"},
        {"audio": "silent.wav", "text": "completely silent recording with enough words"},
    ]
    (src / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    stats = prepare_from_folder(src, out)
    assert stats.clips == 2
    assert stats.skipped["duration"] == 1
    assert stats.skipped["quality"] == 1
    assert (out / "metadata.csv").is_file()
    assert (out / "meta.json").is_file()

    lines = (out / "metadata.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    # Pipe characters inside transcripts must be sanitized so CSV stays 2-column
    assert lines[0].count("|") == 1
    assert "hello , world" in lines[0]
    for ln in lines:
        fname = ln.split("|", 1)[0]
        assert (out / "wavs" / fname).is_file()


def test_parse_checkpoint_epoch_and_train_argv(tmp_path):
    ckpt = tmp_path / "epoch=1499-step=1380000.ckpt"
    ckpt.write_bytes(b"ckpt")
    assert parse_checkpoint_epoch(ckpt) == 1499
    assert parse_checkpoint_epoch(tmp_path / "last.ckpt", fallback=42) == 42

    argv = build_train_argv(
        tmp_path / "ds",
        tmp_path / "out",
        voice_name="custom",
        ckpt_path=ckpt,
        base_epoch=1499,
        extra_epochs=120,
        batch_size=16,
    )
    assert "--trainer.max_epochs" in argv
    idx = argv.index("--trainer.max_epochs")
    assert argv[idx + 1] == str(1499 + 120)
    assert "--ckpt_path" in argv
    assert "--data.voice_name" in argv


def test_resolve_base_checkpoint_local_and_download(tmp_path):
    local = tmp_path / "epoch=200-step=5000.ckpt"
    local.write_bytes(b"local-ckpt")
    path, ep = resolve_base_checkpoint(str(local), tmp_path / "cache")
    assert path == local.resolve()
    assert ep == 200

    cache = tmp_path / "cache"

    def fake_retrieve(url, dest):
        Path(dest).write_bytes(b"downloaded")

    with patch("urllib.request.urlretrieve", side_effect=fake_retrieve) as mock_dl:
        dl_path, dl_ep = resolve_base_checkpoint("male", cache)
        assert dl_path.is_file()
        assert dl_ep == 1499
        mock_dl.assert_called_once()
        # Second call uses cached file
        dl_path2, _ = resolve_base_checkpoint("male", cache)
        assert dl_path2 == dl_path
        assert mock_dl.call_count == 1


def test_find_latest_checkpoint_picks_highest_epoch(tmp_path):
    ck = tmp_path / "lightning_logs" / "version_0" / "checkpoints"
    ck.mkdir(parents=True)
    p1 = ck / "epoch=1520-step=100.ckpt"
    p2 = ck / "epoch=1600-step=200.ckpt"
    p1.write_bytes(b"1")
    p2.write_bytes(b"2")
    os.utime(p1, (1000, 1000))
    os.utime(p2, (900, 900))  # even with older mtime, higher epoch wins
    assert find_latest_checkpoint(tmp_path) == p2
