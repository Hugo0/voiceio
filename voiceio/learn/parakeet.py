"""Fine-tune NVIDIA Parakeet-TDT on the user's own speech, export for sherpa-onnx.

    export_nemo_manifests   exported voiceio dataset → NeMo JSONL manifests
    augment_waveform        multi-device acoustic simulation (home/laptop/phone)
    train                   LoRA (merged cleanly) or low-LR fine-tune of a NeMo
                            Parakeet-TDT checkpoint on a CUDA or Apple (MPS) GPU
    export_sherpa           encoder/decoder/joiner ONNX + int8 quantization +
                            tokens.txt with exact sherpa-onnx metadata, so
                            #4088 pre-tokenized BPE hotwords keep working

Heavy dependencies (`torch`, `nemo_toolkit[asr]`, `onnx`, `onnxruntime`) are
imported lazily so desktop/server installs stay lightweight. Fine-tuning
Parakeet needs a GPU: CUDA (e.g. a rented GPU or Google Colab) or an Apple
Silicon Mac (MPS, fp32, with a plain-PyTorch TDT loss); inference runs
on CPU via `sherpa-onnx` at the same latency as the stock model because LoRA
weights are merged directly back into the base `nn.Linear` layers before export.

A stopped LoRA run carries on where it was: every two minutes the state of the
training is saved under `<out>/resume` until the model is there.

A fine-tuned Parakeet model inherits NVIDIA's CC-BY-4.0 base model license.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000

# Catalog names mapped to their Hugging Face / NeMo pretrained identifiers.
PARAKEET_HF = {
    "parakeet-tdt-0.6b-v2": "nvidia/parakeet-tdt-0.6b-v2",
    "parakeet-tdt-0.6b-v3": "nvidia/parakeet-tdt-0.6b-v3",
}

PARAKEET_HINT = "pip install 'nemo_toolkit[asr]' onnx onnxruntime"


@dataclass
class ParakeetTrainConfig:
    base: str = "parakeet-tdt-0.6b-v2"
    epochs: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-3
    batch_size: int = 16
    grad_accum: int = 2
    # LoRA rank; 0 runs a low-LR full fine-tune. LoRA merges cleanly back into
    # the base Linear layers before ONNX export: zero runtime overhead and far
    # less catastrophic forgetting on a few hours of personal dictation.
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    warmup_frac: float = 0.1
    max_grad_norm: float = 1.0
    # Simulate home desk mic, laptop built-in mic, and phone narrowband/noise
    # so one fine-tune generalizes across all devices the user dictates from.
    device_augment: bool = True
    augment_prob: float = 0.65
    seed: int = 0
    min_secs: float = 0.4
    max_secs: float = 28.0
    quantize: bool = True


def is_parakeet_base(base: str) -> bool:
    """Whether `base` names a NeMo Parakeet model (catalog, HF id, or .nemo)."""
    b = base.strip()
    if b in PARAKEET_HF:
        return True
    lower = Path(b).name.lower()
    return "parakeet" in lower or lower.endswith(".nemo")


def into_place(tmp: Path, out: Path) -> None:
    """Replace the folder `out` by `tmp`, its files safely on disk first: after
    a power loss an empty model.bin would look finished."""
    for path in tmp.rglob("*"):
        if path.is_file():
            with open(path, "rb+") as f:
                os.fsync(f.fileno())
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)


RESUME_DIR = "resume"
SAVE_SECS = 60.0


# The same class as in cohere.py: both files also run on their own.
def _files_state(path: Path) -> list:
    """Changes when a model on this disk is replaced; empty for a name."""
    files = sorted(path.rglob("*")) if path.is_dir() else [path] if path.is_file() else []
    return [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files]


def _fingerprint(cfg: ParakeetTrainConfig, manifests: list[Path], *resolved) -> str:
    """What saved progress is valid for: these windows and settings."""
    windows = [json.loads(ln) for m in manifests for ln in m.read_text(encoding="utf-8").splitlines()]
    sound = [hashlib.sha256(Path(w["audio_filepath"]).read_bytes()).hexdigest() for w in windows]
    what = json.dumps([dataclasses.asdict(cfg), windows, sound, [str(r) for r in resolved]], sort_keys=True)
    return hashlib.sha256(what.encode()).hexdigest()


class _Progress:
    """The files a stopped training carries on from. None of them is ever half
    written, and one that can't be read or saved costs time, never the run."""

    def __init__(self, folder: Path, fingerprint: str):
        self.folder = folder
        self._saved = -math.inf     # the first save right away: the next stop may be near
        mark = folder / "for.txt"
        try:
            same = mark.read_text(encoding="utf-8") == fingerprint
        except OSError:
            same = False
        if not same:
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
            mark.write_text(fingerprint, encoding="utf-8")

    def load(self, name: str):
        import torch
        path = self.folder / name
        if not path.exists():
            return None
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001 - whatever is wrong with it: do that part again
            log.warning("ignoring unreadable progress in %s: %s", path, e)
            return None

    def save(self, name: str, what) -> None:
        import torch
        tmp = self.folder / f"{name}.tmp"
        try:
            with open(tmp, "wb") as f:
                torch.save(what, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.folder / name)
        except (OSError, RuntimeError) as e:    # a full disk, most likely
            log.warning("could not save the training's progress: %s", e)
            tmp.unlink(missing_ok=True)
        self._saved = time.monotonic()

    def due(self) -> bool:
        return time.monotonic() - self._saved >= SAVE_SECS


def is_sherpa_model_dir(path: Path) -> bool:
    """Whether `path` holds a complete sherpa-onnx transducer export."""
    if not path.is_dir() or not (path / "tokens.txt").is_file():
        return False
    return all(any(path.glob(f"{stem}*.onnx")) for stem in ("encoder", "decoder", "joiner"))


_DEPS = ("torch", "nemo", "onnx", "onnxruntime")


def missing_parakeet_deps(python: str | None = None) -> list[str]:
    """Packages needed to fine-tune and export Parakeet that `python` (default:
    this interpreter) can't import. An interpreter that doesn't run has none."""
    if python is None or python == sys.executable:
        return [m for m in _DEPS if importlib.util.find_spec(m) is None]
    probe = "import importlib.util as u, sys; print(*[m for m in sys.argv[1:] if u.find_spec(m) is None])"
    try:
        done = subprocess.run([python, "-I", "-c", probe, *_DEPS],
                              capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return list(_DEPS)
    return done.stdout.split() if done.returncode == 0 else list(_DEPS)


def require_parakeet_deps() -> None:
    missing = missing_parakeet_deps()
    if missing:
        raise RuntimeError(f"Parakeet fine-tuning needs {', '.join(missing)}: {PARAKEET_HINT}")


# ── pure multi-device acoustic augmentation (NumPy, zero extra deps) ─────

def _one_pole_highpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    if len(x) < 2 or cutoff_hz <= 0:
        return x
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = rc / (rc + dt)
    # Vectorized FFT approximation for fast, exact zero-phase high-pass tilt.
    freqs = np.fft.rfftfreq(len(x), d=dt)
    gain = freqs / np.sqrt(freqs * freqs + cutoff_hz * cutoff_hz)
    # Blend slightly with RC slope for natural roll-off.
    gain = np.clip(gain * (0.5 + 0.5 * alpha) / max(0.5, alpha), 0.0, 1.0)
    return np.fft.irfft(np.fft.rfft(x) * gain, n=len(x)).astype(np.float32)


def _band_filter(x: np.ndarray, low_hz: float, high_hz: float, sr: int) -> np.ndarray:
    """Smooth frequency-domain bandpass for mic / telephony response simulation."""
    if len(x) < 4:
        return x
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    hp = freqs / np.sqrt(freqs * freqs + max(low_hz, 1.0) ** 2) if low_hz > 0 else 1.0
    lp = 1.0 / np.sqrt(1.0 + (freqs / max(high_hz, 100.0)) ** 4) if high_hz > 0 else 1.0
    return np.fft.irfft(np.fft.rfft(x) * (hp * lp), n=len(x)).astype(np.float32)


def _add_reverb(x: np.ndarray, rt60: float, wet: float,
                rng: np.random.Generator, sr: int) -> np.ndarray:
    """Lightweight synthetic room impulse response (exponentially decaying noise)."""
    rir_len = max(16, min(int(rt60 * sr), sr // 2))
    t = np.arange(rir_len, dtype=np.float32) / sr
    decay = np.exp(-6.9078 * t / max(rt60, 0.05))
    rir = rng.standard_normal(rir_len).astype(np.float32) * decay
    rir[0] = 1.0
    rir /= np.sqrt(np.sum(rir * rir) + 1e-12)
    n_fft = 1 << (len(x) + rir_len - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(x, n_fft) * np.fft.rfft(rir, n_fft), n_fft)[:len(x)]
    return ((1.0 - wet) * x + wet * conv).astype(np.float32)


def _add_noise(x: np.ndarray, snr_db: float, pink: bool,
               rng: np.random.Generator) -> np.ndarray:
    sig_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if sig_rms < 1e-5:
        return x
    noise = rng.standard_normal(len(x)).astype(np.float32)
    if pink:
        freqs = np.fft.rfftfreq(len(x), d=1.0)
        scale = 1.0 / np.sqrt(np.maximum(freqs, 1e-3))
        scale[0] = 0.0
        noise = np.fft.irfft(np.fft.rfft(noise) * scale, n=len(x)).astype(np.float32)
    noise_rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
    target_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
    return (x + noise * (target_rms / noise_rms)).astype(np.float32)


def _speed_perturb(x: np.ndarray, rate: float) -> np.ndarray:
    if len(x) < 16 or abs(rate - 1.0) < 1e-3:
        return x
    new_len = max(16, int(round(len(x) / rate)))
    pos = np.linspace(0.0, len(x) - 1, new_len, dtype=np.float32)
    return np.interp(pos, np.arange(len(x), dtype=np.float32), x).astype(np.float32)


def augment_waveform(audio: np.ndarray, rng: np.random.Generator, *,
                     sr: int = SAMPLE_RATE, profile: str | None = None) -> np.ndarray:
    """Apply a realistic microphone / environment perturbation to a 16 kHz clip.

    Profiles model the three real dictation environments:
      - ``home``: close desk condenser/dynamic mic (gain jitter, mild tilt)
      - ``laptop``: built-in laptop mic (high-pass, short room reverb, fan hum)
      - ``phone``: mobile handset / codec (bandpass 250-3800/6500 Hz, soft
        compression, ambient street/room pink noise)
    """
    x = np.asarray(audio, dtype=np.float32)
    if len(x) == 0:
        return x
    if rng.random() < 0.30:
        x = _speed_perturb(x, float(rng.uniform(0.95, 1.05)))
    chosen = profile or str(rng.choice(("home", "laptop", "phone"), p=(0.25, 0.40, 0.35)))
    if chosen == "home":
        gain_db = float(rng.uniform(-6.0, 5.0))
        x = x * (10.0 ** (gain_db / 20.0))
        if rng.random() < 0.5:
            x = _band_filter(x, float(rng.uniform(40.0, 100.0)), 0.0, sr)
    elif chosen == "laptop":
        x = _band_filter(x, float(rng.uniform(110.0, 230.0)),
                         float(rng.uniform(5500.0, 7600.0)), sr)
        x = _add_reverb(x, float(rng.uniform(0.14, 0.38)),
                        float(rng.uniform(0.15, 0.35)), rng, sr)
        x = _add_noise(x, float(rng.uniform(20.0, 32.0)), pink=True, rng=rng)
        gain_db = float(rng.uniform(-10.0, 4.0))
        x = x * (10.0 ** (gain_db / 20.0))
    else:  # phone
        high_hz = float(rng.uniform(3300.0, 4200.0) if rng.random() < 0.5
                        else rng.uniform(5000.0, 7200.0))
        x = _band_filter(x, float(rng.uniform(200.0, 350.0)), high_hz, sr)
        if rng.random() < 0.4:
            x = _add_reverb(x, float(rng.uniform(0.10, 0.25)),
                            float(rng.uniform(0.10, 0.22)), rng, sr)
        # Subtle dynamic range compression like mobile AGC / Opus encoding.
        x = np.tanh(x * float(rng.uniform(1.1, 2.2))).astype(np.float32)
        x = _add_noise(x, float(rng.uniform(16.0, 28.0)), pink=True, rng=rng)
        gain_db = float(rng.uniform(-8.0, 4.0))
        x = x * (10.0 ** (gain_db / 20.0))
    return np.clip(x, -1.0, 1.0).astype(np.float32)


# ── NeMo manifest export ─────────────────────────────────────────────────

def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        return wf.getnframes() / rate if rate else 0.0


def export_nemo_manifests(folder: Path, *, min_secs: float = 0.4,
                          max_secs: float = 28.0) -> tuple[Path, Path, dict[str, int]]:
    """Convert a voiceio exported folder (`train.jsonl`, `dev.jsonl`) into NeMo
    ASR manifests (`nemo_train.json`, `nemo_dev.json`) with exact durations."""
    counts: dict[str, int] = {}
    out_paths: dict[str, Path] = {}
    for split in ("train", "dev"):
        src = folder / f"{split}.jsonl"
        dst = folder / f"nemo_{split}.json"
        out_paths[split] = dst
        lines: list[str] = []
        if src.exists():
            for raw in src.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                row = json.loads(raw)
                text = " ".join(str(row.get("text", "")).split())
                if not text:
                    continue
                wav = (folder / row["audio"]).resolve()
                if not wav.is_file():
                    continue
                dur = _wav_duration(wav)
                if dur < min_secs or dur > max_secs:
                    continue
                lines.append(json.dumps(
                    {"audio_filepath": str(wav), "duration": round(dur, 3), "text": text},
                    ensure_ascii=False))
        dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[split] = len(lines)
    return out_paths["train"], out_paths["dev"], counts


# ── LoRA injection & merge (clean ONNX graph after merge) ────────────────

# Linear submodules in Parakeet-TDT (FastConformer encoder + LSTM/pred decoder
# + joint network) that carry speaker acoustics and vocabulary spelling.
_DEFAULT_LORA_SUFFIXES = (
    "linear_q", "linear_k", "linear_v", "linear_out", "linear_pos",
    "linear1", "linear2",
    "enc", "pred", "joint_net.2",
)


def _make_lora_linear_cls():
    import torch
    import torch.nn as nn

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float):
            super().__init__()
            self.base = base
            self.r = r
            self.scale = alpha / r
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.lora_a = nn.Parameter(
                torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
            self.lora_b = nn.Parameter(
                torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)

        def forward(self, x):
            out = self.base(x)
            delta = (self.drop(x.float()) @ self.lora_a.t() @ self.lora_b.t()) * self.scale
            return out + delta.to(out.dtype)

        def merge(self) -> nn.Linear:
            with torch.no_grad():
                delta = (self.lora_b @ self.lora_a) * self.scale
                self.base.weight.data.add_(delta.to(self.base.weight.dtype))
            return self.base

    return LoRALinear


def inject_lora(module, *, r: int = 16, alpha: int = 32, dropout: float = 0.05,
                target_suffixes: tuple[str, ...] = _DEFAULT_LORA_SUFFIXES) -> int:
    """Freeze `module` and wrap matching `nn.Linear` layers with LoRA adapters.
    Returns the number of adapted layers."""
    import torch.nn as nn

    LoRALinear = _make_lora_linear_cls()
    for p in module.parameters():
        p.requires_grad_(False)
    targets: list[tuple[str, nn.Linear]] = []
    for name, child in module.named_modules():
        if isinstance(child, nn.Linear) and any(
            name == s or name.endswith("." + s) for s in target_suffixes
        ):
            targets.append((name, child))
    for name, linear in targets:
        parent_name, _, attr = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, attr, LoRALinear(linear, r=r, alpha=alpha, dropout=dropout))
    return len(targets)


def merge_lora(module) -> int:
    """Fold every LoRA adapter back into its base `nn.Linear` and unwrap it so
    the module tree is identical to the stock model for ONNX export."""
    merged = 0
    to_replace = [(name, child) for name, child in module.named_modules()
                  if hasattr(child, "merge") and hasattr(child, "lora_a")]
    for name, wrapper in to_replace:
        parent_name, _, attr = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, attr, wrapper.merge())
        merged += 1
    return merged


# ── sherpa-onnx ONNX export & quantization ───────────────────────────────

def _add_onnx_metadata(filename: Path, meta_data: dict[str, object], *,
                       external_data: bool = False) -> None:
    import onnx
    model = onnx.load(str(filename))
    while len(model.metadata_props):
        model.metadata_props.pop()
    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = str(key)
        meta.value = str(value)
    if external_data:
        onnx.save(
            model, str(filename), save_as_external_data=True,
            all_tensors_to_one_file=True, location=filename.stem + ".weights",
        )
    else:
        onnx.save(model, str(filename))


def export_sherpa(asr_model, out: Path, *, base_url: str = "",
                  quantize: bool = True) -> Path:
    """Export a NeMo Parakeet-TDT model into a sherpa-onnx transducer directory.

    Follows upstream `k2-fsa/sherpa-onnx/scripts/nemo/parakeet-tdt-0.6b-v2`:
    separate encoder/decoder/joiner ONNX graphs, `QUInt8` encoder and `QInt8`
    decoder/joiner quantization, exact `tokens.txt` (preserving #4088 BPE
    hotword matching), and required NeMo TDT metadata on the encoder.
    """
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    asr_model.eval()
    asr_model.to("cpu")

    tokens_path = tmp / "tokens.txt"
    vocab = list(asr_model.joint.vocabulary)
    with open(tokens_path, "w", encoding="utf-8") as f:
        for i, piece in enumerate(vocab):
            f.write(f"{piece} {i}\n")
        f.write(f"<blk> {len(vocab)}\n")

    with torch.no_grad():
        asr_model.encoder.export(str(tmp / "encoder.onnx"))
        asr_model.decoder.export(str(tmp / "decoder.onnx"))
        asr_model.joint.export(str(tmp / "joiner.onnx"))

    normalize_type = str(asr_model.cfg.preprocessor.normalize)
    if normalize_type == "NA":
        normalize_type = ""
    feat_dim = int(getattr(asr_model.cfg.preprocessor, "features", 128))
    subsampling = int(getattr(asr_model.cfg.encoder, "subsampling_factor", 8))
    meta_data = {
        "vocab_size": int(asr_model.decoder.vocab_size),
        "normalize_type": normalize_type,
        "pred_rnn_layers": int(asr_model.decoder.pred_rnn_layers),
        "pred_hidden": int(asr_model.decoder.pred_hidden),
        "subsampling_factor": subsampling,
        "model_type": "EncDecRNNTBPEModel",
        "version": "2",
        "model_author": "NeMo",
        "url": base_url or "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2",
        "comment": "Only the transducer branch is exported",
        "feat_dim": feat_dim,
    }

    if quantize:
        for stem in ("encoder", "decoder", "joiner"):
            quantize_dynamic(
                model_input=str(tmp / f"{stem}.onnx"),
                model_output=str(tmp / f"{stem}.int8.onnx"),
                weight_type=QuantType.QUInt8 if stem == "encoder" else QuantType.QInt8,
            )
            (tmp / f"{stem}.onnx").unlink(missing_ok=True)
        # Drop all fp32 ONNX + PyTorch external tensor shards so only the
        # self-contained int8 files + tokens.txt remain (~630 MB vs ~3 GB).
        keep = {"encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"}
        for p in list(tmp.iterdir()):
            if p.name not in keep:
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
        _add_onnx_metadata(tmp / "encoder.int8.onnx", meta_data, external_data=False)
    else:
        _add_onnx_metadata(tmp / "encoder.onnx", meta_data, external_data=True)

    into_place(tmp, out)
    return out


# ── GPU training loop ────────────────────────────────────────────────────

def _train_device(torch) -> str:
    """CUDA, then Apple's MPS, then CPU; `VOICEIO_TRAIN_DEVICE` overrides."""
    forced = os.environ.get("VOICEIO_TRAIN_DEVICE", "").strip()
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _device_kind(device: str) -> str:
    """The backend of a device string: "cuda" for "cuda:0"."""
    return device.partition(":")[0]


# Measured on a 48 GB M4 Pro: batch 4 peaks near 26 GB of unified memory,
# so the default 16 would swap the Mac.
MPS_MAX_BATCH = 4


def _fit_batch(cfg: ParakeetTrainConfig, kind: str) -> ParakeetTrainConfig:
    """`cfg` with a batch an Apple GPU holds and the same effective batch:
    fewer clips per step, more steps per update."""
    if kind != "mps" or cfg.batch_size <= MPS_MAX_BATCH:
        return cfg
    steps = math.ceil(cfg.batch_size / MPS_MAX_BATCH)
    return dataclasses.replace(cfg, batch_size=MPS_MAX_BATCH, grad_accum=cfg.grad_accum * steps)


def _logcumsumexp(x):
    """``x.logcumsumexp(1)``. PyTorch before 2.9 has no MPS kernel for it, so
    run that one op on the CPU there."""
    try:
        return x.logcumsumexp(1)
    except NotImplementedError:
        if x.device.type != "mps":
            raise
        return x.cpu().logcumsumexp(1).to(x.device)


_LOG_ZERO = -1e30  # finite log(0): a real -inf turns logsumexp gradients into NaN


def _make_tdt_loss_cls():
    import torch
    import torch.nn as nn

    class TDTLossTorch(nn.Module):
        """NeMo's TDT loss (per-utterance negative log-likelihood) in plain
        PyTorch. NeMo ships it only as a numba CUDA kernel, so CPU and MPS
        training swap this in. Same arcs, durations and logit under-normalization
        (sigma); NeMo's omega (sometimes using the plain RNN-T loss) is left out."""

        def __init__(self, blank: int, durations: list[int], sigma: float):
            super().__init__()
            self.blank, self.durations, self.sigma = blank, list(durations), float(sigma)
            self.reduction = None  # NeMo's RNNTLoss sets this around each call

        def forward(self, acts, labels, act_lens, label_lens):
            # acts: [B, T, U+1, tokens + blank + durations] joint logits.
            B, T, U1, _ = acts.shape
            n_dur = len(self.durations)
            tok = acts[..., :-n_dur]
            denom = tok.logsumexp(-1)
            dur = acts[..., -n_dur:].log_softmax(-1)
            blank_lp = tok[..., self.blank] - denom - self.sigma
            idx = labels[:, None, :U1 - 1, None].expand(B, T, U1 - 1, 1)
            emit_lp = tok[:, :, :-1].gather(-1, idx).squeeze(-1) - denom[:, :, :-1] - self.sigma
            blank_arc = blank_lp.unsqueeze(-1) + dur             # [B, T, U+1, D]
            emit_arc = emit_lp.unsqueeze(-1) + dur[:, :, :-1]    # [B, T, U, D]
            log_zero = acts.new_full((B, 1), _LOG_ZERO)
            alphas: list = []
            for t in range(T):
                if t == 0:
                    a = torch.cat([acts.new_zeros(B, 1), log_zero.expand(B, U1 - 1)], 1)
                else:
                    terms = []
                    for i, d in enumerate(self.durations):
                        if 0 < d <= t:
                            prev = alphas[t - d]
                            terms.append(prev + blank_arc[:, t - d, :, i])
                            terms.append(torch.cat([log_zero, prev[:, :-1] + emit_arc[:, t - d, :, i]], 1))
                    a = torch.stack(terms).logsumexp(0)
                if 0 in self.durations:
                    # Duration-0 emissions stay on frame t: a[u] = logaddexp(a[u], a[u-1] + c[u-1]).
                    # A cumulative sum turns that chain into one logcumsumexp over u.
                    c = emit_arc[:, t, :, self.durations.index(0)]
                    s = torch.cat([acts.new_zeros(B, 1), c.cumsum(1)], 1)
                    a = s + _logcumsumexp(a - s)
                alphas.append(a)
            alpha = torch.stack(alphas, 1)                       # [B, T, U+1]
            b = torch.arange(B, device=acts.device)
            ends = []
            for i, d in enumerate(self.durations):
                if d > 0:
                    t_end = (act_lens - d).clamp(min=0)
                    end = alpha[b, t_end, label_lens] + blank_arc[b, t_end, label_lens, i]
                    ends.append(torch.where(act_lens >= d, end, torch.full_like(end, _LOG_ZERO)))
            return -torch.stack(ends).logsumexp(0)

    return TDTLossTorch


def _load_pcm16(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def _tdt_step(asr_model, batch, device: str, *, train_mode: bool):
    """Run one TDT forward + loss step directly through NeMo's modules."""
    signal, signal_len, tokens, tokens_len = (t.to(device) for t in batch)
    processed, processed_len = asr_model.preprocessor(
        input_signal=signal, length=signal_len)
    if train_mode and getattr(asr_model, "spec_augmentation", None) is not None:
        processed = asr_model.spec_augmentation(
            input_spec=processed, length=processed_len)
    encoded, encoded_len = asr_model.encoder(
        audio_signal=processed, length=processed_len)
    decoder_out, target_len, _ = asr_model.decoder(
        targets=tokens, target_length=tokens_len)
    if getattr(asr_model.joint, "fuse_loss_wer", False):
        loss, _, _, _ = asr_model.joint(
            encoder_outputs=encoded,
            decoder_outputs=decoder_out,
            encoder_lengths=encoded_len,
            transcripts=tokens,
            transcript_lengths=tokens_len,
            compute_wer=False,
        )
        return loss
    joint_out = asr_model.joint(encoder_outputs=encoded, decoder_outputs=decoder_out)
    return asr_model.loss(
        log_probs=joint_out, targets=tokens,
        input_lengths=encoded_len, target_lengths=target_len)


def train(folder: Path, out: Path, cfg: ParakeetTrainConfig = ParakeetTrainConfig()) -> Path:
    """Fine-tune Parakeet-TDT on an exported voiceio folder and write the
    quantized sherpa-onnx model under `out / "sherpa"`. Returns `out / "sherpa"`."""
    require_parakeet_deps()
    import nemo.collections.asr as nemo_asr
    import torch
    from torch.utils.data import DataLoader, Dataset, Sampler

    torch.manual_seed(cfg.seed)
    device = _train_device(torch)
    kind = _device_kind(device)   # backend decisions; transfers keep the full device
    if kind == "cpu":
        log.warning("Parakeet fine-tuning on CPU will be very slow; use a CUDA or Apple GPU")
    if (fitted := _fit_batch(cfg, kind)) is not cfg:
        print(f"batch {fitted.batch_size} x {fitted.grad_accum} steps per update on {device} "
              f"(the same as {cfg.batch_size} x {cfg.grad_accum})", flush=True)
        cfg = fitted

    train_manifest, dev_manifest, counts = export_nemo_manifests(
        folder, min_secs=cfg.min_secs, max_secs=cfg.max_secs)
    if counts["train"] == 0:
        raise RuntimeError(f"no usable training windows in {folder}")

    base_id = PARAKEET_HF.get(cfg.base, cfg.base)
    t0 = time.monotonic()
    if Path(base_id).is_file():
        asr_model = nemo_asr.models.ASRModel.restore_from(base_id)
    else:
        asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name=base_id)
    asr_model = asr_model.to(device)
    if kind != "cuda":
        nemo_loss = asr_model.loss._loss
        asr_model.loss._loss = _make_tdt_loss_cls()(
            blank=nemo_loss.blank, durations=nemo_loss.durations, sigma=nemo_loss.sigma)

    if getattr(asr_model.joint, "fuse_loss_wer", False):
        # Cap fused sub-batch size so long 28s windows fit comfortably on 16-24 GB GPUs.
        cur_fbs = getattr(asr_model.joint, "_fused_batch_size", None)
        if cur_fbs is None or cur_fbs > 2:
            asr_model.joint._fused_batch_size = 2

    adapted = 0
    if cfg.lora_r > 0:
        adapted = inject_lora(
            asr_model, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)
        # Keep the joint output bias/layer norms frozen; train LoRA adapters only.
        trainable = [(n, p) for n, p in asr_model.named_parameters() if p.requires_grad]
    else:
        for p in asr_model.parameters():
            p.requires_grad_(True)
        trainable = [(n, p) for n, p in asr_model.named_parameters() if p.requires_grad]

    n_trainable = sum(p.numel() for _, p in trainable)
    n_total = sum(p.numel() for p in asr_model.parameters())
    print(f"Parakeet {base_id} on {device}: {counts['train']} train / {counts['dev']} dev "
          f"windows, {'LoRA r=' + str(cfg.lora_r) + f' ({adapted} layers)' if cfg.lora_r else 'full FT'} "
          f"({n_trainable:,}/{n_total:,} params = {n_trainable / max(n_total, 1):.2%})",
          flush=True)

    tokenizer = asr_model.tokenizer

    class _ManifestDataset(Dataset):
        """Training windows are asked for as (epoch, index): what a window sounds
        like in an epoch is the same whichever worker loads it, or loads it again
        after a stop."""

        def __init__(self, manifest_path: Path, *, augment: bool):
            self.rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines()
                         if ln.strip()]
            self.augment = augment

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, key):
            epoch, idx = key if self.augment else (0, key)
            r = self.rows[idx]
            audio = _load_pcm16(r["audio_filepath"])
            if self.augment and cfg.device_augment:
                rng = np.random.default_rng([cfg.seed, 101, epoch, idx])
                if rng.random() < cfg.augment_prob:
                    audio = augment_waveform(audio, rng)
            ids = tokenizer.text_to_ids(r["text"])
            return audio, ids

    def _collate(batch):
        max_audio = max(len(a) for a, _ in batch)
        max_tok = max(max(len(t), 1) for _, t in batch)
        sig = torch.zeros(len(batch), max_audio, dtype=torch.float32)
        sig_len = torch.zeros(len(batch), dtype=torch.long)
        toks = torch.zeros(len(batch), max_tok, dtype=torch.long)
        tok_len = torch.zeros(len(batch), dtype=torch.long)
        for i, (a, t) in enumerate(batch):
            sig[i, :len(a)] = torch.from_numpy(a)
            sig_len[i] = len(a)
            if t:
                toks[i, :len(t)] = torch.tensor(t, dtype=torch.long)
                tok_len[i] = len(t)
        return sig, sig_len, toks, tok_len

    class _Order(Sampler):
        """The windows of one epoch in a random order that is the same each
        time, without the first `skip`."""

        def __init__(self, n: int):
            self.n, self.epoch, self.skip = n, 1, 0

        def __len__(self) -> int:
            return self.n - self.skip

        def __iter__(self):
            order = np.random.default_rng([cfg.seed, self.epoch]).permutation(self.n)
            return iter([(self.epoch, int(i)) for i in order[self.skip:]])

    # Spawned workers (macOS, Windows) cannot pickle these local classes.
    workers = 2 if torch.multiprocessing.get_start_method() == "fork" else 0
    # A generator of their own: a loader draws a seed each time it starts, which
    # after a stop would shift every random number of the training.
    train_set = _ManifestDataset(train_manifest, augment=True)
    order = _Order(len(train_set))
    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, sampler=order, collate_fn=_collate, num_workers=workers,
        generator=torch.Generator(), persistent_workers=workers > 0, pin_memory=(kind == "cuda"))
    n_steps = len(train_loader)
    dev_loader = DataLoader(
        _ManifestDataset(dev_manifest, augment=False),
        batch_size=cfg.batch_size, shuffle=False, collate_fn=_collate, num_workers=workers,
        generator=torch.Generator(), pin_memory=(kind == "cuda")) if counts["dev"] else None

    params = [p for _, p in trainable]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    opt_steps_per_epoch = max(1, math.ceil(n_steps / max(1, cfg.grad_accum)))
    total_steps = opt_steps_per_epoch * cfg.epochs
    warm_steps = max(1, int(total_steps * cfg.warmup_frac))

    def _lr_factor(step: int) -> float:
        if step < warm_steps:
            return (step + 1) / warm_steps
        progress = (step - warm_steps) / max(1, total_steps - warm_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_factor)
    use_bf16 = kind == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(kind == "cuda" and not use_bf16))

    def _eval_dev() -> float:
        if dev_loader is None:
            return float("nan")
        asr_model.eval()
        losses = []
        with torch.no_grad():
            for batch in dev_loader:
                with torch.amp.autocast(kind, dtype=amp_dtype, enabled=(kind == "cuda")):
                    loss = _tdt_step(asr_model, batch, device, train_mode=False)
                if torch.isfinite(loss):
                    losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else float("inf")

    out.mkdir(parents=True, exist_ok=True)
    # Not for a full fine-tune: its state is ten gigabytes, and nothing runs one unattended.
    progress = _Progress(out / RESUME_DIR / kind, _fingerprint(
        cfg, [train_manifest, dev_manifest], base_id, _files_state(Path(base_id)), amp_dtype)
    ) if cfg.lora_r > 0 else None
    first_epoch, done, running, n_batches, secs_before = 1, 0, 0.0, 0, 0.0
    if state := progress.load("training.pt") if progress else None:
        with torch.no_grad():
            for n, p in trainable:
                p.copy_(state["params"][n])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["random"])
        if kind == "cuda":
            torch.cuda.set_rng_state_all(state["device_random"])
        elif kind == "mps":
            torch.mps.set_rng_state(state["device_random"])
        dev_before, best_dev, best_state = state["dev_before"], state["best_dev"], state["best"]
        first_epoch, done, secs_before = state["epoch"], state["batch"], state["secs"]
        running, n_batches = state["running"], state["n_batches"]
        print(f"  resuming at epoch {first_epoch}/{cfg.epochs} after batch {done}/{n_steps}"
              if first_epoch <= cfg.epochs else "  resuming: training had finished", flush=True)
    else:
        dev_before = _eval_dev()
        best_dev = dev_before
        best_state = {n: p.detach().cpu().clone() for n, p in trainable}
        print(f"  epoch 0/{cfg.epochs}: baseline dev loss {dev_before:.4f}", flush=True)

    def save_progress(epoch: int, batch: int) -> None:
        """Between two updates, when no gradients are pending."""
        progress.save("training.pt", {
            "epoch": epoch, "batch": batch, "running": running, "n_batches": n_batches,
            "secs": secs_before + time.monotonic() - t0,
            "dev_before": dev_before, "best_dev": best_dev, "best": best_state,
            "params": {n: p.detach() for n, p in trainable},
            "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict(), "random": torch.get_rng_state(),
            "device_random": torch.cuda.get_rng_state_all() if kind == "cuda"
            else torch.mps.get_rng_state() if kind == "mps" else None,
        })

    for epoch in range(first_epoch, cfg.epochs + 1):
        asr_model.train()
        # BatchNorm running stats are buffers, not in `best_state`: in train mode
        # they drift every epoch, and restoring the best epoch's LoRA weights
        # would export them next to the last epoch's stats.
        for m in asr_model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
        opt.zero_grad(set_to_none=True)
        order.epoch, order.skip = epoch, done * cfg.batch_size
        et0 = time.monotonic()
        for step, batch in enumerate(train_loader, done + 1):
            with torch.amp.autocast(kind, dtype=amp_dtype, enabled=(kind == "cuda")):
                loss = _tdt_step(asr_model, batch, device, train_mode=True)
                scaled = loss / max(1, cfg.grad_accum)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(scaled).backward()
            running += float(loss.item())
            n_batches += 1
            if step % cfg.grad_accum == 0 or step == n_steps:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if progress and step < n_steps and progress.due():
                    save_progress(epoch, step)
        dev_loss = _eval_dev()
        tr_loss = running / max(1, n_batches)
        improved = math.isnan(dev_loss) or dev_loss <= best_dev
        if improved:
            best_dev = dev_loss
            best_state = {n: p.detach().cpu().clone() for n, p in trainable}
        print(f"  epoch {epoch}/{cfg.epochs}: train {tr_loss:.4f}  dev {dev_loss:.4f}  "
              f"({'best' if improved else 'kept prev'})  {time.monotonic() - et0:.0f}s",
              flush=True)
        done, running, n_batches = 0, 0.0, 0
        if progress:
            save_progress(epoch + 1, 0)

    with torch.no_grad():
        for n, p in trainable:
            p.copy_(best_state[n].to(p.device))
    if cfg.lora_r > 0:
        n_merged = merge_lora(asr_model)
        log.info("Merged %d LoRA layers back into base Parakeet weights", n_merged)

    base_url = f"https://huggingface.co/{base_id}" if "/" in base_id else ""
    # First, so that a model in place always has it.
    meta = {
        **dataclasses.asdict(cfg),
        "runtime": "sherpa-onnx",
        "base_id": base_id,
        "train_windows": counts["train"],
        "dev_windows": counts["dev"],
        "dev_loss_before": None if math.isnan(dev_before) else round(dev_before, 4),
        "best_dev_loss": None if math.isnan(best_dev) else round(best_dev, 4),
        "elapsed_secs": round(secs_before + time.monotonic() - t0, 1),
    }
    (out / "train.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    made = export_sherpa(asr_model, out / "sherpa", base_url=base_url, quantize=cfg.quantize)
    shutil.rmtree(out / RESUME_DIR, ignore_errors=True)
    return made


def remote_recipe(folder: Path, run: Path, base: str, *, lora_r: int = ParakeetTrainConfig.lora_r,
                  epochs: int = ParakeetTrainConfig.epochs) -> str:
    """Commands to fine-tune Parakeet on a CUDA GPU box and bring back the
    sherpa-onnx int8 model."""
    return f"""\
# 1. copy the exported windows (audio + text only) to a CUDA GPU box
rsync -a {folder}/ gpu:voiceio-train/
# 2. on the GPU box (requires CUDA + NeMo)
pip install 'python-voiceio' 'nemo_toolkit[asr]' onnx onnxruntime
python -m voiceio.learn.parakeet ~/voiceio-train ~/voiceio-run --base {base} --lora-r {lora_r} --epochs {epochs}
# 3. bring the quantized sherpa-onnx model back (then delete remote audio!)
rsync -a gpu:voiceio-run/sherpa/ {run}/sherpa/
rsync -a gpu:voiceio-run/train.json {run}/train.json
# 4. benchmark & promote on your machine
voiceio learn eval --model sherpa:{run}/sherpa
voiceio learn promote {run.name}"""


def train_command(python: str, folder: Path, out: Path, cfg: ParakeetTrainConfig) -> list[str]:
    """`train(folder, out, cfg)` as a command for `python`, which needs the
    training packages but not voiceio: this file imports nothing from voiceio
    and runs as a script. -I keeps its directory (voiceio/learn) off sys.path."""
    return [python, "-I", "-u", __file__, str(folder), str(out), "--base", cfg.base,
            "--epochs", str(cfg.epochs), "--lr", str(cfg.lr), "--batch-size", str(cfg.batch_size),
            "--grad-accum", str(cfg.grad_accum), "--lora-r", str(cfg.lora_r),
            *([] if cfg.device_augment else ["--no-device-augment"]),
            *([] if cfg.quantize else ["--no-quantize"])]


def main(argv: list[str] | None = None) -> None:
    """`python -m voiceio.learn.parakeet FOLDER OUT [--base parakeet-tdt-0.6b-v2]`."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m voiceio.learn.parakeet")
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--base", default=ParakeetTrainConfig.base)
    ap.add_argument("--epochs", type=int, default=ParakeetTrainConfig.epochs)
    ap.add_argument("--lr", type=float, default=None,
                    help="learning rate (default: 1e-4 for LoRA, 1e-5 for full fine-tune)")
    ap.add_argument("--batch-size", type=int, default=ParakeetTrainConfig.batch_size)
    ap.add_argument("--grad-accum", type=int, default=ParakeetTrainConfig.grad_accum)
    ap.add_argument("--lora-r", type=int, default=ParakeetTrainConfig.lora_r,
                    help="LoRA rank (0 = full fine-tune)")
    ap.add_argument("--no-device-augment", action="store_true",
                    help="disable multi-device (home/laptop/phone) audio augmentation")
    ap.add_argument("--no-quantize", action="store_true",
                    help="keep fp32 ONNX instead of int8 quantization")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    lr = args.lr if args.lr is not None else (1e-5 if args.lora_r == 0 else ParakeetTrainConfig.lr)
    sherpa_dir = train(args.folder, args.out, ParakeetTrainConfig(
        base=args.base, epochs=args.epochs, lr=lr,
        batch_size=args.batch_size, grad_accum=args.grad_accum,
        lora_r=args.lora_r, lora_alpha=max(args.lora_r * 2, 16),
        device_augment=not args.no_device_augment,
        quantize=not args.no_quantize,
    ))
    print(f"done: sherpa:{sherpa_dir}")


if __name__ == "__main__":
    main()
