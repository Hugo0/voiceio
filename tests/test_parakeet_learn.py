"""Parakeet fine-tuning support: manifests, multi-device augmentation, sherpa
run discovery, label collision avoidance, promotion, and stop-tail trimming."""
from __future__ import annotations

import argparse
import json
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from voiceio import config
from voiceio.core.decoders import catalog
from voiceio.learn import evaluate, metrics, parakeet, teacher, train


def _write_wav(path: Path, secs: float, *, sr: int = 16000, amp: float = 0.2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(secs * sr)
    t = np.arange(n, dtype=np.float32) / sr
    samples = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _fake_sherpa_run(models_root: Path, run_name: str) -> Path:
    sherpa_dir = models_root / run_name / "sherpa"
    sherpa_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        (sherpa_dir / fname).write_text("x", encoding="utf-8")
    return models_root / run_name


# ── base detection & catalog labels ──────────────────────────────────────

def test_parakeet_base_and_sherpa_dir_detection(tmp_path):
    assert parakeet.is_parakeet_base("parakeet-tdt-0.6b-v2")
    assert parakeet.is_parakeet_base("parakeet-tdt-0.6b-v3")
    assert parakeet.is_parakeet_base("nvidia/parakeet-tdt-0.6b-v2")
    assert parakeet.is_parakeet_base("/tmp/custom.nemo")
    assert not parakeet.is_parakeet_base("small")
    assert not parakeet.is_parakeet_base("openai/whisper-small")

    incomplete = tmp_path / "run-a" / "sherpa"
    incomplete.mkdir(parents=True)
    (incomplete / "tokens.txt").write_text("x")
    assert not parakeet.is_sherpa_model_dir(incomplete)
    assert train.run_model_spec(tmp_path / "run-a") is None

    run = _fake_sherpa_run(tmp_path, "v0008-parakeet-tdt-0.6b-v2-20261128-2200")
    assert parakeet.is_sherpa_model_dir(run / "sherpa")
    assert train.run_model_spec(run) == f"sherpa:{run / 'sherpa'}"


def test_sherpa_label_uses_run_name_and_avoids_collisions(tmp_path):
    run_a = _fake_sherpa_run(tmp_path, "v0008-parakeet-tdt-0.6b-v2-20261128-2200")
    (run_a / "train.json").write_text(json.dumps({"base": "parakeet-tdt-0.6b-v2"}))
    a = f"sherpa:{run_a / 'sherpa'}"
    b = "sherpa:/home/u/.local/share/voiceio/learn/models/v0009-parakeet-tdt-0.6b-v2-20261129-0100/sherpa"
    assert catalog.sherpa_label(a) == "v0008-parakeet-tdt-0.6b-v2-20261128-2200"
    assert catalog.sherpa_label(b) == "v0009-parakeet-tdt-0.6b-v2-20261129-0100"
    assert catalog.sherpa_label(a) != catalog.sherpa_label(b)
    assert catalog.sherpa_label("sherpa:/custom/my-transducer") == "my-transducer"
    assert catalog.sherpa_label(catalog.PARAKEET) == catalog.PARAKEET
    assert catalog.family(a) == "parakeet"
    assert catalog.is_parakeet(a)
    # Arbitrary user directory names must NOT leak into telemetry family.
    assert catalog.family("sherpa:/home/alice/models/parakeet-custom-sherpa-onnx") == "sherpa-onnx"


# ── multi-device acoustic augmentation ───────────────────────────────────

@pytest.mark.parametrize("profile", ["home", "laptop", "phone"])
def test_augment_waveform_profiles_are_finite_and_bounded(profile):
    rng = np.random.default_rng(42)
    t = np.arange(16000, dtype=np.float32) / 16000
    clean = (0.3 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    out = parakeet.augment_waveform(clean, rng, profile=profile)
    assert out.dtype == np.float32
    assert len(out) > 14000
    assert np.all(np.isfinite(out))
    assert np.max(np.abs(out)) <= 1.0
    assert not np.allclose(out[:min(len(out), len(clean))], clean[:min(len(out), len(clean))])


def test_augment_waveform_handles_empty_and_is_deterministic():
    empty = np.zeros(0, dtype=np.float32)
    assert len(parakeet.augment_waveform(empty, np.random.default_rng(0))) == 0
    x = np.linspace(-0.2, 0.2, 8000, dtype=np.float32)
    a = parakeet.augment_waveform(x, np.random.default_rng(7), profile="phone")
    b = parakeet.augment_waveform(x, np.random.default_rng(7), profile="phone")
    np.testing.assert_array_equal(a, b)


# ── NeMo manifest export ─────────────────────────────────────────────────

def test_export_nemo_manifests_filters_short_and_empty(tmp_path):
    _write_wav(tmp_path / "train" / "000000.wav", 2.0)
    _write_wav(tmp_path / "train" / "000001.wav", 0.1)   # too short
    _write_wav(tmp_path / "train" / "000002.wav", 1.5)   # empty text
    _write_wav(tmp_path / "dev" / "000000.wav", 3.0)
    (tmp_path / "train.jsonl").write_text(
        json.dumps({"audio": "train/000000.wav", "text": "Hello   Kalshi."}) + "\n"
        + json.dumps({"audio": "train/000001.wav", "text": "too short"}) + "\n"
        + json.dumps({"audio": "train/000002.wav", "text": "   "}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "dev.jsonl").write_text(
        json.dumps({"audio": "dev/000000.wav", "text": "Dev clip."}) + "\n",
        encoding="utf-8",
    )
    tr, dv, counts = parakeet.export_nemo_manifests(tmp_path)
    assert counts == {"train": 1, "dev": 1}
    row = json.loads(tr.read_text(encoding="utf-8").strip())
    assert row["text"] == "Hello Kalshi."
    assert row["duration"] == pytest.approx(2.0, abs=0.02)
    assert Path(row["audio_filepath"]).is_absolute()
    assert len(dv.read_text(encoding="utf-8").splitlines()) == 1


# ── trailing silence trimming (teacher data hygiene) ─────────────────────

def test_trim_trailing_silence_cuts_stop_tail_but_keeps_quiet_clips():
    class FakeVad:
        def __init__(self, speech_until_samples: int):
            self._until = speech_until_samples
            self._pos = 0

        def reset(self):
            self._pos = 0

        def is_speech(self, chunk):
            start = self._pos
            self._pos += len(chunk)
            return start < self._until

    audio = np.zeros(16000 * 6, dtype=np.float32)  # 6s clip
    # Speech ends at 2.0s → keep 2.0 + 0.4 = 2.4s (trims 3.6s tail).
    trimmed = teacher.trim_trailing_silence(audio, FakeVad(16000 * 2))
    assert len(trimmed) == pytest.approx(int(2.4 * 16000), abs=512)
    # Speech ends at 5.8s → <0.3s to trim, leave untouched.
    untouched = teacher.trim_trailing_silence(audio, FakeVad(int(5.8 * 16000)))
    assert len(untouched) == len(audio)
    # No speech detected → leave untouched (never wipe a quiet clip).
    silent = teacher.trim_trailing_silence(audio, FakeVad(0))
    assert len(silent) == len(audio)


# ── eval matching, source breakdown, models list, health & promote ───────

def test_eval_matches_parakeet_finetune_by_run_name_and_prints_sources(monkeypatch, tmp_path):
    run = _fake_sherpa_run(tmp_path / "models", "v0008-parakeet-tdt-0.6b-v2-20261128-2200")
    spec = f"sherpa:{run / 'sherpa'}"
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "eval-20261128-221000.json").write_text(json.dumps({
        "decoder": "sherpa:v0008-parakeet-tdt-0.6b-v2-20261128-2200",
        "dataset": "v0008", "mode": "offline",
        "metrics": metrics.METRICS_VERSION, "wer": 0.045, "term_recall": 0.88,
        "repetitions": 0, "clips": 10,
    }))
    monkeypatch.setattr(evaluate, "learn_dir", lambda: tmp_path)
    assert evaluate.latest(spec, "v0008")["wer"] == 0.045

    res = evaluate.EvalResult(
        decoder="sherpa:test", dataset="v0008", clips=2, ref_words=20, errors=2,
        terms_spoken=4, terms_recalled=3, audio_secs=10.0, decode_secs=1.0,
        per_clip=[
            {"file": "a.wav", "source": "desktop", "wer": 0.0, "errors": 0, "ref_words": 10,
             "terms": [2, 2], "secs": 0.5},
            {"file": "b.wav", "source": "phone", "wer": 0.2, "errors": 2, "ref_words": 10,
             "terms": [2, 1], "secs": 0.5},
        ],
    )
    summary = res.summary()
    assert "by source:" in summary and "desktop (1): WER 0.0%" in summary
    assert "phone (1): WER 20.0%" in summary


def test_models_and_health_and_promote_support_parakeet_finetunes(monkeypatch, tmp_path):
    from voiceio.cli import learn as learn_cli
    from voiceio.cli import models as models_cli
    from voiceio.health import _learning_status

    run = _fake_sherpa_run(tmp_path / "models", "v0008-parakeet-tdt-0.6b-v2-20261128-2200")
    spec = f"sherpa:{run / 'sherpa'}"
    monkeypatch.setattr("voiceio.learn.store.learn_dir", lambda: tmp_path)

    assert models_cli._fine_tunes() == [spec]

    cfg = config.Config()
    cfg.model.name = spec
    status = _learning_status(cfg)
    assert "fine-tuned on you (v0008-parakeet-tdt-0.6b-v2-20261128-2200)" in status["Voice model"]

    saved = {}
    monkeypatch.setattr(config, "set_value", lambda sec, key, val: saved.update({(sec, key): val}))
    monkeypatch.setattr(learn_cli, "_cfg", lambda: types.SimpleNamespace(
        model=config.ModelConfig(name=catalog.PARAKEET),
        learn=config.LearnConfig(on_promote=""),
    ))
    learn_cli.cmd_promote(argparse.Namespace(run=run.name, force=True))
    assert saved[("model", "name")] == spec


def test_remote_recipe_mentions_parakeet_module_and_eval(tmp_path):
    recipe = parakeet.remote_recipe(tmp_path / "exp", tmp_path / "run", "parakeet-tdt-0.6b-v2", lora_r=64)
    assert "--lora-r 64" in recipe
    assert "python -m voiceio.learn.parakeet" in recipe
    assert "sherpa:" in recipe
    assert "voiceio learn promote" in recipe


def test_stop_press_sample_flows_from_history_to_teacher(monkeypatch, tmp_path):
    from voiceio.learn import store

    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    _write_wav(rec_dir / "clip1.wav", 2.0)
    hist = tmp_path / "history.jsonl"
    hist.write_text(json.dumps({
        "audio": "clip1.wav", "ts": 1.0, "duration": 2.0,
        "text": "hello", "raw": "hello", "stop_press_sample": 24000,
    }) + "\n", encoding="utf-8")

    monkeypatch.setattr(config, "RECORDINGS_DIR", rec_dir)
    monkeypatch.setattr(config, "HISTORY_PATH", hist)
    monkeypatch.setattr(store, "learn_dir", lambda: tmp_path / "learn")

    found = list(store.clips())
    assert len(found) == 1
    assert found[0].stop_press_sample == 24000

    seen = []

    class _FakeTeacher:
        name = "teacher:fake"

        def transcribe(self, audio, *, stop_press_sample=None):
            seen.append(stop_press_sample)
            return (store.Segment(0.0, 1.0, "hello"),)

    n = teacher.label_clips(found, _FakeTeacher())
    assert n == 1
    assert seen == [24000]


class _FakeTensor:
    """Stands in for a tensor on `device`; MPS before PyTorch 2.9 has no logcumsumexp."""

    def __init__(self, device_type: str, supported: bool, log: list | None = None):
        self.device = types.SimpleNamespace(type=device_type)
        self.supported, self.log = supported, log if log is not None else []

    def logcumsumexp(self, dim):
        self.log.append((self.device.type, dim))
        if not self.supported:
            raise NotImplementedError("The operator 'aten::_logcumsumexp' is not currently implemented for the MPS device")
        return self

    def cpu(self):
        return _FakeTensor("cpu", True, self.log)

    def to(self, device):
        return f"moved to {device.type}"


def test_logcumsumexp_runs_on_cpu_when_mps_has_no_kernel():
    log: list = []
    x = _FakeTensor("mps", False, log)
    assert parakeet._logcumsumexp(x) == "moved to mps"
    assert log == [("mps", 1), ("cpu", 1)]


def test_logcumsumexp_stays_on_the_device_when_supported():
    log: list = []
    x = _FakeTensor("mps", True, log)
    assert parakeet._logcumsumexp(x) is x
    assert log == [("mps", 1)]


def test_logcumsumexp_does_not_hide_other_devices_errors():
    with pytest.raises(NotImplementedError):
        parakeet._logcumsumexp(_FakeTensor("cuda", False))


@pytest.mark.parametrize("device,kind", [
    ("cuda", "cuda"), ("cuda:0", "cuda"), ("cuda:1", "cuda"), ("mps", "mps"), ("cpu", "cpu")])
def test_device_kind_ignores_the_index(device, kind):
    assert parakeet._device_kind(device) == kind


# ── training in another interpreter ([learn] python) ────────────────────

def test_the_trainer_runs_in_an_interpreter_without_voiceio():
    """[learn] python may have only torch and NeMo: parakeet.py imports
    nothing from voiceio and runs as an isolated script."""
    import ast
    import subprocess
    import sys
    tree = ast.parse(Path(parakeet.__file__).read_text(encoding="utf-8"))
    imported = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    imported += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [m for m in imported if m.split(".")[0] == "voiceio"]
    done = subprocess.run([sys.executable, "-I", parakeet.__file__, "--help"],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "--lora-r" in done.stdout


def test_train_command_gives_the_script_the_same_config(monkeypatch, tmp_path):
    cfg = parakeet.ParakeetTrainConfig(base="parakeet-tdt-0.6b-v2", epochs=3, lr=1e-5, lora_r=0,
                                       lora_alpha=16, device_augment=False)
    argv = parakeet.train_command("/venvs/nemo/bin/python", tmp_path / "x", tmp_path / "run", cfg)
    assert argv[:4] == ["/venvs/nemo/bin/python", "-I", "-u", parakeet.__file__]
    got = {}
    monkeypatch.setattr(parakeet, "train", lambda folder, out, c: got.update(f=folder, o=out, c=c)
                        or out / "sherpa")
    parakeet.main(argv[4:])
    assert (got["f"], got["o"], got["c"]) == (tmp_path / "x", tmp_path / "run", cfg)


def _fake_python(tmp_path: Path, *, missing: str = "", code: int = 0) -> Path:
    """An interpreter stand-in: answers the package probe (`-I -c`) with
    `missing`; otherwise records its arguments and exits with `code`."""
    exe = tmp_path / "bin" / "python"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text(f'#!/bin/sh\nif [ "$2" = -c ]; then echo "{missing}"; exit 0; fi\n'
                   f'echo "$@" > "{tmp_path}/argv"\nexit {code}\n')
    exe.chmod(0o755)
    return exe


def test_missing_parakeet_deps_asks_the_training_python(tmp_path):
    import sys
    assert parakeet.missing_parakeet_deps(str(_fake_python(tmp_path))) == []
    assert parakeet.missing_parakeet_deps(str(_fake_python(tmp_path, missing="nemo"))) == ["nemo"]
    assert parakeet.missing_parakeet_deps(str(tmp_path / "nope")) == list(parakeet._DEPS)
    assert parakeet.missing_parakeet_deps(sys.executable) == parakeet.missing_parakeet_deps()


def test_learn_train_runs_parakeet_in_the_training_python(monkeypatch, tmp_path):
    from voiceio.cli import learn as cli
    from voiceio.learn import store
    monkeypatch.setattr(store, "learn_dir", lambda: tmp_path / "learn")
    ds = tmp_path / "learn" / "datasets" / "v0001"
    ds.mkdir(parents=True)
    monkeypatch.setattr(store, "read_split", lambda ds, split: [])
    monkeypatch.setattr(train, "export", lambda ds, folder, **k: {"train": 1})
    monkeypatch.setattr(cli, "_live_hotwords", lambda: "")
    config.set_value("learn", "python", str(_fake_python(tmp_path)))

    run = cli._train(ds, base="parakeet-tdt-0.6b-v2", epochs=2)
    argv = (tmp_path / "argv").read_text().split()
    assert argv[:2] == ["-I", "-u"] and argv[2] == parakeet.__file__
    assert argv[3:5] == [str(tmp_path / "learn" / "exports" / "v0001"), str(run)]
    assert argv[argv.index("--epochs") + 1] == "2"

    config.set_value("learn", "python", str(_fake_python(tmp_path, code=3)))
    with pytest.raises(RuntimeError, match="exited with 3"):
        cli._train(ds, base="parakeet-tdt-0.6b-v2", epochs=2)
    config.set_value("learn", "python", str(_fake_python(tmp_path, missing="torch nemo")))
    with pytest.raises(SystemExit, match="needs torch, nemo: install them .* \\[learn\\] python"):
        cli._train(ds, base="parakeet-tdt-0.6b-v2", epochs=2)


@pytest.mark.parametrize("kind, batch, accum, want", [
    ("mps", 16, 2, (4, 8)),        # 26 GB at batch 4 on a 48 GB Mac: 16 would swap
    ("mps", 6, 1, (4, 2)),
    ("mps", 4, 2, (4, 2)),
    ("cuda", 16, 2, (16, 2)),
    ("cpu", 16, 2, (16, 2)),
])
def test_an_apple_gpu_trains_in_smaller_steps_of_the_same_batch(kind, batch, accum, want):
    cfg = parakeet._fit_batch(parakeet.ParakeetTrainConfig(batch_size=batch, grad_accum=accum), kind)
    assert (cfg.batch_size, cfg.grad_accum) == want


# ── Parakeet Ultra: no NeMo checkpoint ───────────────────────────────────

def test_ultra_users_train_from_v3(monkeypatch):
    from types import SimpleNamespace

    from voiceio.cli import learn as cli
    from voiceio.config import Config
    cfg = Config()
    cfg.model.name = "parakeet-tdt-0.6b-ultra"
    monkeypatch.setattr(cli, "_cfg", lambda: cfg)
    assert cli._retrain_base(cfg.learn) == "parakeet-tdt-0.6b-v3"
    monkeypatch.setattr(cli, "_yield_cpu", lambda: None)
    with pytest.raises(SystemExit, match="--base parakeet-tdt-0.6b-v3"):
        cli.cmd_train(SimpleNamespace(base="parakeet-tdt-0.6b-ultra"))
