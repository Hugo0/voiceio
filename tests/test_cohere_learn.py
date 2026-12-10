"""Unit tests for voiceio.learn.cohere (standalone LoRA trainer + run_model_spec)."""
from __future__ import annotations

import json
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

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
        + json.dumps({"audio": "clip8k.wav", "text": "voiceio"}) + "\n"
        + json.dumps({"file_name": "missing.wav", "text": "ignored"}) + "\n"
        + json.dumps({"file_name": "clip8k.wav", "text": "  "}) + "\n",
        encoding="utf-8",
    )
    rows = cohere.read_dataset_rows(tmp_path, "train")
    assert len(rows) == 2
    assert rows[0]["text"] == "SwarmRider"
    assert rows[0]["file_name"] == str(wav_path)
    assert rows[1]["text"] == "voiceio"
    assert rows[1]["file_name"] == str(wav_8k)


def test_run_model_spec_recognizes_cohere_run(tmp_path: Path):
    run_dir = tmp_path / "v0007-cohere-transcribe-2.0-nano-20261207-1530"
    cohere_dir = run_dir / "cohere"
    cohere_dir.mkdir(parents=True)
    assert train.run_model_spec(run_dir, strict=True) is None
    assert train.run_model_spec(run_dir, strict=False) == f"cohere:{cohere_dir}"

    (cohere_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert train.run_model_spec(run_dir, strict=True) == f"cohere:{cohere_dir}"


def test_augment_waveform_and_remote_recipe(tmp_path: Path):
    rng = np.random.default_rng(42)
    wav = np.sin(np.linspace(0, 100, 16000, dtype=np.float32)) * 0.3
    for _ in range(6):
        out = cohere.augment_waveform(wav, rng)
        assert out.shape == wav.shape
        assert out.dtype == np.float32
        assert np.all(out >= -1.0) and np.all(out <= 1.0)

    recipe = cohere.remote_recipe(tmp_path / "v0008", tmp_path / "run-001")
    assert "transformers>=5.27.0" in recipe
    assert "voiceio learn promote run-001" in recipe
    assert "cohere-transcribe-2.0-nano" in recipe


def test_colab_remote_script_wipes_personal_data():
    from voiceio.learn.colab import _remote_train_script
    cfg = cohere.CohereTrainConfig(base="cohere-transcribe-2.0-nano", epochs=4, lora_r=64, lora_alpha=128)
    script = _remote_train_script(cfg)
    assert "transformers>=5.27.0" in script
    assert "--lora-r 64" in script
    assert "finally:" in script
    assert 'shutil.rmtree("/content/voiceio_ds", ignore_errors=True)' in script


def test_per_clip_language_roundtrip(tmp_path: Path):
    from voiceio.learn.store import Label, Segment

    lab = Label("a.wav", (Segment(0.0, 1.0, "hola mundo"),), "teacher:large-v3-turbo", 1.0, language="es")
    restored = Label.from_json(lab.to_json())
    assert restored.language == "es"

    # Backwards-compatible with older labels lacking `language`
    old = Label.from_json(json.dumps({"audio": "b.wav", "source": "human", "ts": 2.0, "segments": []}))
    assert old.language is None

    assert cohere._clip_language("es", "en") == "es"
    assert cohere._clip_language("pt", "en") == "pt"
    assert cohere._clip_language(None, "en") == "en"
    assert cohere._clip_language("xx", "en") == "en"

    wav = tmp_path / "es.wav"
    _write_wav(wav, np.zeros(16000, dtype=np.float32))
    (tmp_path / "train.jsonl").write_text(
        json.dumps({"audio": "es.wav", "text": "hola mundo", "language": "es"}) + "\n",
        encoding="utf-8",
    )
    rows = cohere.read_dataset_rows(tmp_path, "train")
    assert rows[0]["language"] == "es"


# ── where it trains: CUDA, an Apple GPU (MPS), or the CPU ────────────────

def _fake_torch(*, cuda: bool = False, mps: bool = False, emptied: list | None = None):
    """A torch that reports these accelerators, whatever the test machine has.
    `emptied` gets an entry each time the Metal memory pool is released."""
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
        mps=types.SimpleNamespace(empty_cache=lambda: emptied.append("pool")),
    )


@pytest.mark.parametrize("cuda, mps, want", [
    (True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_train_device_is_cuda_then_the_apple_gpu_then_the_cpu(monkeypatch, cuda, mps, want):
    monkeypatch.delenv("VOICEIO_TRAIN_DEVICE", raising=False)
    assert cohere._train_device(_fake_torch(cuda=cuda, mps=mps)) == want


@pytest.mark.parametrize("forced, want", [
    ("cpu", "cpu"), ("mps", "mps"), (" cuda:1 ", "cuda:1"), ("", "cuda"), ("  ", "cuda")])
def test_train_device_env_overrides_the_hardware(monkeypatch, forced, want):
    monkeypatch.setenv("VOICEIO_TRAIN_DEVICE", forced)
    assert cohere._train_device(_fake_torch(cuda=True, mps=True)) == want


@pytest.mark.parametrize("device, kind", [
    ("cuda", "cuda"), ("cuda:0", "cuda"), ("cuda:1", "cuda"), ("mps", "mps"), ("cpu", "cpu")])
def test_device_kind_ignores_the_index(device, kind):
    assert cohere._device_kind(device) == kind


_NO_MPS_KERNEL = ("The operator 'aten::_fake_op' is not currently implemented for the MPS device. "
                  "If you want this op to be considered for addition please comment on the issue.")


def _train_with_fake_runs(monkeypatch, tmp_path, *, device: str, broken: str):
    """Run `cohere.train` with `_train_on` replaced: it records the device and
    fails as PyTorch does for a missing kernel when the device is `broken`.
    The record also shows when the Metal memory pool was released."""
    monkeypatch.setenv("VOICEIO_TRAIN_DEVICE", device)
    devices: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(emptied=devices))

    def fake_train_on(dev, dataset_dir, out_dir, cfg):
        devices.append(dev)
        if dev == broken:
            raise NotImplementedError(_NO_MPS_KERNEL)
        return {"device": dev, "out": out_dir}

    monkeypatch.setattr(cohere, "_train_on", fake_train_on)
    return devices, lambda: cohere.train(tmp_path, tmp_path / "run", cohere.CohereTrainConfig())


def test_an_op_without_an_mps_kernel_moves_the_run_to_the_cpu(monkeypatch, tmp_path, capsys):
    devices, run = _train_with_fake_runs(monkeypatch, tmp_path, device="mps", broken="mps")
    assert run() == {"device": "cpu", "out": tmp_path / "run"}
    assert devices == ["mps", "pool", "cpu"]   # the GPU's memory is back before the CPU run
    said = capsys.readouterr().out
    assert "aten::_fake_op" in said and "training on the CPU instead" in said
    assert "please comment" not in said   # the reason, not PyTorch's whole advice


def test_a_run_on_the_apple_gpu_gives_its_memory_pool_back(monkeypatch, tmp_path, capsys):
    """The pool outlives the tensors, and `voiceio learn` evaluates in the same process."""
    devices, run = _train_with_fake_runs(monkeypatch, tmp_path, device="mps", broken="")
    assert run()["device"] == "mps"
    assert devices == ["mps", "pool"]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "cpu"])
def test_other_devices_have_no_metal_pool_to_release(monkeypatch, tmp_path, device):
    devices, run = _train_with_fake_runs(monkeypatch, tmp_path, device=device, broken="")
    assert run()["device"] == device
    assert devices == [device]


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "cpu"])
def test_a_missing_op_on_another_device_is_an_error(monkeypatch, tmp_path, device):
    devices, run = _train_with_fake_runs(monkeypatch, tmp_path, device=device, broken=device)
    with pytest.raises(NotImplementedError):
        run()
    assert devices == [device]


@pytest.mark.parametrize("kind, decoder_only, batch, accum, want", [
    ("mps", False, 16, 1, (4, 4)),     # 20 GB of Metal memory at batch 8 on a 48 GB Mac
    ("mps", False, 8, 2, (4, 4)),
    ("mps", False, 6, 1, (4, 2)),
    ("mps", False, 4, 8, (4, 8)),
    ("mps", True, 16, 1, (16, 1)),     # cached encoder states: 8 GB at batch 16, nothing to fit
    ("cuda", False, 16, 1, (16, 1)),
    ("cpu", False, 8, 2, (8, 2)),
])
def test_full_training_on_an_apple_gpu_takes_smaller_steps_of_the_same_batch(
        kind, decoder_only, batch, accum, want):
    cfg = cohere.CohereTrainConfig(batch_size=batch, grad_accum=accum)
    fitted = cohere._fit_batch(cfg, kind, decoder_only)
    assert (fitted.batch_size, fitted.grad_accum) == want
    assert fitted.batch_size * fitted.grad_accum >= batch * accum   # never a smaller update


@pytest.mark.parametrize("kind, asked, want", [
    ("cuda", None, False),    # full encoder+decoder LoRA
    ("mps", None, True),      # measured: full LoRA scored no better there, at 5x the time
    ("cpu", None, True),
    ("mps", False, False),    # --full
    ("cpu", False, False),
    ("cuda", True, True),
])
def test_only_cuda_trains_the_encoder_unless_asked(kind, asked, want):
    assert cohere._decoder_only(cohere.CohereTrainConfig(decoder_only=asked), kind) is want


def test_retrain_base_and_whisper_unused_for_cohere(monkeypatch, tmp_path):
    from voiceio.cli import learn as learn_cli
    from voiceio.config import Config

    cfg = Config()
    cfg.model.name = "cohere-transcribe-2.0-nano"
    monkeypatch.setattr(learn_cli, "_cfg", lambda: cfg)

    assert learn_cli._retrain_base(cfg.learn) == "cohere-transcribe-2.0-nano"
    msg = learn_cli._whisper_unused()
    assert "Cohere" in msg and "maintain" in msg

    run_dir = tmp_path / "v0008-cohere-transcribe-2.0-nano-20261208-1200"
    (run_dir / "cohere").mkdir(parents=True)
    (run_dir / "train.json").write_text(
        json.dumps({"base": "cohere-transcribe-2.0-nano"}), encoding="utf-8"
    )
    cfg.model.name = f"cohere:{run_dir / 'cohere'}"
    assert learn_cli._retrain_base(cfg.learn) == "cohere-transcribe-2.0-nano"
