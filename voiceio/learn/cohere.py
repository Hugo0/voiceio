"""Fine-tune Cohere Transcribe 2.0 Nano on the user's own speech (PEFT LoRA).

Standalone (no voiceio imports) so it runs identically on a laptop CPU, a local
GPU, a remote GPU box, or Google Colab:

    python3 voiceio/learn/cohere.py train --dataset <dataset_dir> --out <run_dir>

It trains on CUDA, else on an Apple GPU (MPS, fp32), else on the CPU;
`VOICEIO_TRAIN_DEVICE` overrides the choice.

On CPU and on an Apple GPU, `decoder_only` defaults to True: the FastConformer
encoder is frozen, its hidden states are computed once (in bfloat16 on an
AVX-512 BF16 CPU) and cached in memory, and every epoch trains only the GQA
decoder LoRA — where personal vocabulary spelling and proper nouns live. On
CUDA, full encoder+decoder LoRA runs by default with multi-device acoustic
augmentation (desk mic, laptop mic, and phone narrowband simulation) so one
fine-tune generalizes across all your microphones; `--full` asks for it
elsewhere.

Saves a compact PEFT LoRA adapter (~15-30 MB) under `<run_dir>/cohere/` plus
`train.json` metadata. `voiceio`'s `CohereDecoder` (`cohere:<run_dir>/cohere`)
merges the adapter into the locally cached base weights on load, so fine-tuned
models run at full CPU bfloat16 speed (~20-22x RT) with zero LoRA overhead.

A stopped run carries on where it was: the encoder's output and, every two
minutes, the state of the training are saved under `<run_dir>/resume` until the
adapter is there.

A fine-tuned Cohere Transcribe 2.0 model inherits its Apache-2.0 base license.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import random
import shlex
import shutil
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000

COHERE_HF = {
    "cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
}

COHERE_LANGUAGES = frozenset("en fr de it es pt el nl pl ar vi zh ja ko".split())

LORA_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)
DECODER_TARGET_REGEX = r".*model\.decoder\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


@dataclass
class CohereTrainConfig:
    base: str = "cohere-transcribe-2.0-nano"
    epochs: int = 5
    lr: float = 2e-4
    weight_decay: float = 1e-2
    batch_size: int = 4
    grad_accum: int = 8
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    warmup_frac: float = 0.1
    max_grad_norm: float = 1.0
    language: str = "en"
    transcript_mode: str = "clean"
    decoder_only: bool | None = None  # None -> False on CUDA, True on CPU and MPS
    device_augment: bool = True       # simulate desk / laptop / phone microphones
    augment_prob: float = 0.55
    threads: int = 0                  # 0 -> half logical CPUs (capped at 8)
    min_secs: float = 0.4
    max_secs: float = 28.0
    seed: int = 0


# Learning from few recordings. On 12 public speakers this recipe brought the
# model closer to the texts with 25 and 50 clips; 32 clips per update (4 x 8) would be one
# update per epoch.
FEW_CLIPS = 100
FEW_EPOCHS = 8
FEW_GRAD_ACCUM = 2


def is_cohere_base(base: str) -> bool:
    b = base.strip()
    return b in COHERE_HF or b.startswith(("cohere:", "CohereLabs/cohere-transcribe"))


def resolve_base_id(base: str) -> str:
    b = base.strip()
    if b in COHERE_HF:
        return COHERE_HF[b]
    if b.startswith("cohere:"):
        raw = b.split(":", 1)[1].strip()
        return COHERE_HF.get(raw, raw)
    return b


def remote_recipe(dataset_dir: Path, run_dir: Path, base: str = "cohere-transcribe-2.0-nano") -> str:
    """Copy-pasteable commands for training Cohere Transcribe 2.0 on a remote GPU / Colab."""
    script = Path(__file__).resolve()
    ds = shlex.quote(str(dataset_dir))
    rd = shlex.quote(str(run_dir))
    sc = shlex.quote(str(script))
    b = shlex.quote(base)
    return (
        f"# 1. Copy the exported dataset and standalone trainer to your GPU box:\n"
        f"scp -r {ds} {sc} gpu-box:/tmp/\n\n"
        f"# 2. On the GPU box (full encoder+decoder LoRA r=64, ~10-20 min on L4/A100):\n"
        f"pip install -U 'transformers>=5.27.0' peft sentencepiece protobuf\n"
        f"python3 /tmp/cohere.py train --dataset /tmp/{dataset_dir.name} \\\n"
        f"    --out /tmp/{run_dir.name} --base {b} --epochs 6 --lora-r 64 --lora-alpha 128 --batch-size 16\n\n"
        f"# 3. Copy the compact (~25 MB) LoRA adapter back and evaluate:\n"
        f"mkdir -p {rd}\n"
        f"scp -r gpu-box:/tmp/{run_dir.name}/cohere gpu-box:/tmp/{run_dir.name}/train.json {rd}/\n"
        f"voiceio learn eval --model cohere:{run_dir}/cohere\n"
        f"voiceio learn promote {run_dir.name}"
    )


def into_place(tmp: Path, out: Path) -> None:
    """Replace the folder `out` by `tmp`, its files safely on disk first: after
    a power loss an empty model.bin would look finished.
    (As in parakeet.py: both files also run on their own.)"""
    for path in tmp.rglob("*"):
        if path.is_file():
            with open(path, "rb+") as f:
                os.fsync(f.fileno())
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)


def load_wav_16k(path: Path) -> np.ndarray:
    """Read a 16 kHz mono WAV (or OGG/FLAC via soundfile) into float32 [-1, 1]."""
    if path.suffix.lower() != ".wav":
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        data = np.asarray(data, dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != SAMPLE_RATE and data.size > 0:
            n_out = max(1, int(round(data.size * SAMPLE_RATE / sr)))
            x_old = np.linspace(0.0, 1.0, data.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
            data = np.interp(x_new, x_old, data).astype(np.float32)
        return data
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width {sw} in {path}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    if sr != SAMPLE_RATE and data.size > 0:
        n_out = max(1, int(round(data.size * SAMPLE_RATE / sr)))
        x_old = np.linspace(0.0, 1.0, data.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        data = np.interp(x_new, x_old, data).astype(np.float32)
    return data


def augment_waveform(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pure-NumPy multi-device microphone simulation (desk, laptop, phone).

    Keeps one personal fine-tune accurate across a close desk mic, a built-in
    laptop mic (room/gain/roll-off), and phone voice notes (narrowband 300-3400 Hz
    + light background noise).
    """
    if wav.size < 400:
        return wav
    x = wav.astype(np.float32, copy=True)
    profile = rng.choice(("gain", "laptop", "phone"), p=(0.35, 0.35, 0.30))

    # Random gain perturbation (-8 dB to +4 dB)
    gain_db = float(rng.uniform(-8.0, 4.0))
    x *= 10.0 ** (gain_db / 20.0)

    if profile == "laptop":
        # Mild high-frequency tilt + light room/fan noise (SNR 20-35 dB)
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(x.size, d=1.0 / SAMPLE_RATE)
        tilt = np.clip(1.0 - 0.35 * (freqs / 8000.0), 0.55, 1.0)
        x = np.fft.irfft(spec * tilt, n=x.size).astype(np.float32)
        rms = float(np.sqrt(np.mean(x * x)) + 1e-6)
        snr_db = float(rng.uniform(20.0, 35.0))
        x += rng.normal(0.0, rms * (10.0 ** (-snr_db / 20.0)), size=x.size).astype(np.float32)
    elif profile == "phone":
        # Telephony / mobile voice-note bandpass (250-3600 Hz) + noise (SNR 16-30 dB)
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(x.size, d=1.0 / SAMPLE_RATE)
        lo = 1.0 / (1.0 + (250.0 / np.maximum(freqs, 1.0)) ** 4)
        hi = 1.0 / (1.0 + (freqs / 3600.0) ** 6)
        x = np.fft.irfft(spec * lo * hi, n=x.size).astype(np.float32)
        rms = float(np.sqrt(np.mean(x * x)) + 1e-6)
        snr_db = float(rng.uniform(16.0, 30.0))
        x += rng.normal(0.0, rms * (10.0 ** (-snr_db / 20.0)), size=x.size).astype(np.float32)

    return np.clip(x, -1.0, 1.0)


def read_dataset_rows(dataset_dir: Path, split: str = "train") -> list[dict]:
    """Read `<dataset_dir>/<split>.jsonl`, resolving relative audio paths."""
    manifest = dataset_dir / f"{split}.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing {manifest}")
    rows: list[dict] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        raw_fp = row.get("audio") or row.get("file_name")
        if not raw_fp:
            continue
        fp = Path(raw_fp)
        if not fp.is_absolute():
            fp = dataset_dir / fp
        if not fp.is_file():
            alt = fp.with_suffix(".ogg")
            if alt.is_file():
                fp = alt
            else:
                continue
        rows.append({"file_name": str(fp), "text": text, "language": row.get("language")})
    return rows


def _cpu_bf16_ok(torch) -> bool:
    cpu_mod = getattr(torch, "cpu", None)
    fn = getattr(cpu_mod, "_is_avx512_bf16_supported", None)
    return bool(callable(fn) and fn())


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


def _decoder_only(cfg: CohereTrainConfig, kind: str) -> bool:
    """Train only the decoder? As asked; else everywhere but on CUDA. An Apple
    GPU holds full LoRA and runs it fast, but on a 165-clip set it scored no
    better on held-out clips than decoder-only did, for 5 times the time and
    3 times the memory."""
    return (kind != "cuda") if cfg.decoder_only is None else cfg.decoder_only


# Measured on a 48 GB M4 Pro with clips up to 28 s: full encoder+decoder LoRA
# holds 13 GB of Metal memory at batch 4 and 20 GB at batch 8, at the same
# clips per second. Decoder-only training on cached encoder states holds 4 GB
# at batch 4 and 8 GB at batch 16, so it keeps its batch.
MPS_MAX_BATCH = 4


def _fit_batch(cfg: CohereTrainConfig, kind: str, decoder_only: bool) -> CohereTrainConfig:
    """`cfg` with a batch an Apple GPU holds and an effective batch at least
    as large: fewer clips per step, more steps per update."""
    if kind != "mps" or decoder_only or cfg.batch_size <= MPS_MAX_BATCH:
        return cfg
    steps = math.ceil(cfg.batch_size / MPS_MAX_BATCH)
    return dataclasses.replace(cfg, batch_size=MPS_MAX_BATCH, grad_accum=cfg.grad_accum * steps)


# ── carrying on after a stop ─────────────────────────────────────────────

RESUME_DIR = "resume"
SAVE_SECS = 60.0
_ENCODED_PART = 50      # clips per file of encoder output


def _fingerprint(cfg: CohereTrainConfig, samples: list[dict], *resolved) -> str:
    """What saved progress is valid for: these clips and settings, on this kind
    of device. How many threads did it doesn't matter."""
    settings = {k: v for k, v in dataclasses.asdict(cfg).items() if k != "threads"}
    clips = [(s["path"].name, s["text"], s["sound"], s.get("language")) for s in samples]
    what = json.dumps([settings, clips, [str(r) for r in resolved]], sort_keys=True)
    return hashlib.sha256(what.encode()).hexdigest()


def _files_state(path: Path) -> list:
    """Changes when a model on this disk is replaced; empty for a name."""
    files = sorted(path.rglob("*")) if path.is_dir() else [path] if path.is_file() else []
    return [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files]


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


def _random_state(torch, kind: str, aug_rng: np.random.Generator) -> dict:
    device = {"cuda": lambda: torch.cuda.get_rng_state_all(),
              "mps": lambda: torch.mps.get_rng_state()}.get(kind, lambda: None)()
    return {"python": random.getstate(), "torch": torch.get_rng_state(), "device": device,
            "augment": aug_rng.bit_generator.state}


def _set_random_state(torch, kind: str, aug_rng: np.random.Generator, state: dict) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    aug_rng.bit_generator.state = state["augment"]
    if kind == "cuda":
        torch.cuda.set_rng_state_all(state["device"])
    elif kind == "mps":
        torch.mps.set_rng_state(state["device"])


def _clip_language(row_lang: str | None, default_lang: str) -> str:
    if row_lang and row_lang in COHERE_LANGUAGES:
        return row_lang
    return default_lang if default_lang in COHERE_LANGUAGES else "en"


def _collate_full(items: list[dict], processor, cfg: CohereTrainConfig, rng: np.random.Generator | None = None):
    import torch

    feats_list, mask_list, dec_list, lbl_list = [], [], [], []
    eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id

    for it in items:
        wav = load_wav_16k(it["path"])
        if rng is not None and cfg.device_augment and float(rng.random()) < cfg.augment_prob:
            wav = augment_waveform(wav, rng)
        inp = processor.apply_transcription_request(
            wav,
            language=_clip_language(it.get("language"), cfg.language),
            transcript_mode=cfg.transcript_mode,
        )
        feat = inp["input_features"][0]
        amask = inp["attention_mask"][0]
        prompt = inp["decoder_input_ids"][0].tolist()
        tgt = processor.tokenizer.encode(it["text"], add_special_tokens=False)
        if not tgt:
            continue
        dec_in = prompt + tgt
        lbl = [-100] * (len(prompt) - 1) + tgt + [eos_id]
        feats_list.append(feat)
        mask_list.append(amask)
        dec_list.append(torch.tensor(dec_in, dtype=torch.long))
        lbl_list.append(torch.tensor(lbl, dtype=torch.long))

    if not feats_list:
        return None

    t_max = max(f.shape[0] for f in feats_list)
    f_dim = feats_list[0].shape[1]
    l_max = max(d.shape[0] for d in dec_list)
    bsz = len(feats_list)

    input_features = torch.zeros((bsz, t_max, f_dim), dtype=feats_list[0].dtype)
    attention_mask = torch.zeros((bsz, t_max), dtype=torch.bool)
    decoder_input_ids = torch.full((bsz, l_max), pad_id, dtype=torch.long)
    labels = torch.full((bsz, l_max), -100, dtype=torch.long)

    for i in range(bsz):
        t = feats_list[i].shape[0]
        ln = dec_list[i].shape[0]
        input_features[i, :t] = feats_list[i]
        attention_mask[i, :t] = mask_list[i]
        decoder_input_ids[i, :ln] = dec_list[i]
        labels[i, :ln] = lbl_list[i]

    return {
        "input_features": input_features,
        "attention_mask": attention_mask,
        "decoder_input_ids": decoder_input_ids,
        "labels": labels,
    }


def _collate_cached(items: list[dict], pad_id: int):
    import torch
    from transformers.modeling_outputs import BaseModelOutput

    bsz = len(items)
    e_max = max(it["enc_h"].shape[0] for it in items)
    e_dim = items[0]["enc_h"].shape[1]
    m_max = max(it["amask"].shape[0] for it in items)
    l_max = max(len(it["dec_in"]) for it in items)

    enc_h = torch.zeros((bsz, e_max, e_dim), dtype=items[0]["enc_h"].dtype)
    amask = torch.zeros((bsz, m_max), dtype=torch.bool)
    dec_in = torch.full((bsz, l_max), pad_id, dtype=torch.long)
    labels = torch.full((bsz, l_max), -100, dtype=torch.long)

    for i, it in enumerate(items):
        eh = it["enc_h"]
        enc_h[i, :eh.shape[0]] = eh
        am = it["amask"]
        amask[i, :am.shape[0]] = am
        ln = len(it["dec_in"])
        dec_in[i, :ln] = torch.tensor(it["dec_in"], dtype=torch.long)
        labels[i, :ln] = torch.tensor(it["labels"], dtype=torch.long)

    return {
        "encoder_outputs": BaseModelOutput(last_hidden_state=enc_h),
        "attention_mask": amask,
        "decoder_input_ids": dec_in,
        "labels": labels,
    }


def train(dataset_dir: Path, out_dir: Path, cfg: CohereTrainConfig) -> dict:
    """Fine-tune Cohere Transcribe 2.0 with PEFT LoRA and write `<out_dir>/cohere`."""
    import torch

    device = _train_device(torch)
    on_mps = _device_kind(device) == "mps"
    meta = None
    try:
        meta = _train_on(device, dataset_dir, out_dir, cfg)
    except NotImplementedError as e:
        # How PyTorch reports an op with no MPS kernel: the model's ops live in
        # transformers, so the whole run moves to the CPU, not the one op.
        if not on_mps:
            raise
        reason = str(e).split(". ")[0]
        print(f"[cohere-learn] this PyTorch cannot train the model on the Apple GPU ({reason}); "
              "training on the CPU instead", flush=True)
    if on_mps:
        # The Metal pool outlives the run's tensors (13 GB after full LoRA), and
        # `voiceio learn` goes on to evaluate in this process.
        torch.mps.empty_cache()
    return meta if meta is not None else _train_on("cpu", dataset_dir, out_dir, cfg)


def _train_on(device: str, dataset_dir: Path, out_dir: Path, cfg: CohereTrainConfig) -> dict:
    # Only the model comes from the Hub, no compiled code (as in the decoder).
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    t0 = time.monotonic()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    aug_rng = np.random.default_rng(cfg.seed + 1337)

    kind = _device_kind(device)   # backend decisions; transfers keep the full device
    if kind == "cpu":
        threads = cfg.threads or max(1, min(8, (os.cpu_count() or 4) // 2 or 1))
        torch.set_num_threads(threads)
    # An Apple GPU trains in fp32: neither bf16 nor the CUDA fp16 scaler applies.
    use_bf16 = (
        (kind == "cuda" and torch.cuda.is_bf16_supported())
        or (kind == "cpu" and _cpu_bf16_ok(torch))
    )
    use_fp16_amp = kind == "cuda" and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    decoder_only = _decoder_only(cfg, kind)
    if (fitted := _fit_batch(cfg, kind, decoder_only)) is not cfg:
        print(f"[cohere-learn] batch {fitted.batch_size} x {fitted.grad_accum} steps per update on {device} "
              f"(in place of {cfg.batch_size} x {cfg.grad_accum})", flush=True)
        cfg = fitted

    base_id = resolve_base_id(cfg.base)
    rows = read_dataset_rows(dataset_dir, "train")
    samples: list[dict] = []
    skipped = 0
    for r in rows:
        path = Path(r["file_name"])
        audio = load_wav_16k(path)
        dur = audio.size / SAMPLE_RATE
        if dur < cfg.min_secs or dur > cfg.max_secs:
            skipped += 1
            continue
        # The path, not the audio: 22 hours would fill 5 GB of memory.
        samples.append({"path": path, "text": r["text"], "dur": dur, "language": r.get("language"),
                        "sound": hashlib.sha256(audio.tobytes()).hexdigest()})
    if not samples:
        raise RuntimeError(f"no training clips in [{cfg.min_secs}s, {cfg.max_secs}s] under {dataset_dir}")

    total_audio_secs = sum(s["dur"] for s in samples)
    print(
        f"[cohere-learn] {len(samples)} clips ({total_audio_secs/60:.1f} min, skipped={skipped}), "
        f"base={base_id}, device={device}, dtype={dtype}, decoder_only={decoder_only}, "
        f"device_augment={cfg.device_augment and not decoder_only}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(base_id)
    base_model = AutoModelForSpeechSeq2Seq.from_pretrained(base_id, dtype=dtype)
    base_model.to(device)
    revision = getattr(getattr(base_model, "config", None), "_commit_hash", None)

    # Per kind of device: a run that moves from the Apple GPU to the CPU and is
    # stopped there tries the GPU first again.
    progress = _Progress(out_dir / RESUME_DIR / kind, _fingerprint(
        cfg, samples, base_id, revision, _files_state(Path(base_id)), dtype, decoder_only))
    cached: list[dict] | None = None
    if decoder_only:
        t_enc = time.monotonic()
        base_model.eval()
        eos_id = processor.tokenizer.eos_token_id
        cached = []
        with torch.no_grad():
            for first in range(0, len(samples), _ENCODED_PART):
                name = f"encoded-{first:06d}.pt"
                if (part := progress.load(name)) is None:
                    part = []
                    for s in samples[first:first + _ENCODED_PART]:
                        inp = processor.apply_transcription_request(
                            load_wav_16k(s["path"]),
                            language=_clip_language(s.get("language"), cfg.language),
                            transcript_mode=cfg.transcript_mode,
                        )
                        tgt = processor.tokenizer.encode(s["text"], add_special_tokens=False)
                        if not tgt:
                            continue
                        feat = inp["input_features"][:1].to(device=device, dtype=dtype)
                        amask = inp["attention_mask"][:1].to(device=device)
                        enc = base_model.model.encoder(input_features=feat, attention_mask=amask)
                        prompt = inp["decoder_input_ids"][0].tolist()
                        part.append({
                            "enc_h": enc.last_hidden_state[0].detach().cpu().clone(),
                            "amask": amask[0].detach().cpu().clone(),
                            "dec_in": prompt + tgt,
                            "labels": [-100] * (len(prompt) - 1) + tgt + [eos_id],
                        })
                    progress.save(name, part)
                cached += part
                print(
                    f"[cohere-learn] encoded {min(first + _ENCODED_PART, len(samples))}/{len(samples)} "
                    f"({time.monotonic()-t_enc:.1f}s)",
                    flush=True,
                )
        samples = []

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=DECODER_TARGET_REGEX if decoder_only else list(LORA_TARGETS),
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.to(device)
    model.print_trainable_parameters()

    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    n_items = len(cached) if cached is not None else len(samples)
    steps_per_epoch = max(1, math.ceil(n_items / (cfg.batch_size * cfg.grad_accum)))
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = max(1, int(total_steps * cfg.warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda") if use_fp16_amp else None
    pad_id = processor.tokenizer.pad_token_id

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    global_step, last_loss, secs_before = 0, 0.0, 0.0
    first_epoch, done, order, ep_loss, ep_batches = 1, 0, None, 0.0, 0
    if state := progress.load("training.pt"):
        with torch.no_grad():
            for n, p in trainable:
                p.copy_(state["params"][n])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None:
            scaler.load_state_dict(state["scaler"])
        _set_random_state(torch, kind, aug_rng, state["random"])
        first_epoch, done, order = state["epoch"], state["batch"], state["order"]
        ep_loss, ep_batches, last_loss = state["ep_loss"], state["ep_batches"], state["last_loss"]
        global_step, secs_before = state["global_step"], state["secs"]
        print(f"[cohere-learn] resuming at epoch {first_epoch}/{cfg.epochs} after batch {done}"
              if first_epoch <= cfg.epochs else "[cohere-learn] resuming: training had finished",
              flush=True)

    def save_progress(epoch: int, batch: int, order: list[int] | None) -> None:
        """Between two updates, when no gradients are pending."""
        progress.save("training.pt", {
            "epoch": epoch, "batch": batch, "order": order, "ep_loss": ep_loss,
            "ep_batches": ep_batches, "last_loss": last_loss, "global_step": global_step,
            "secs": secs_before + time.monotonic() - t0,
            "params": {n: p.detach() for n, p in trainable},
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "random": _random_state(torch, kind, aug_rng),
        })

    model.train()
    for epoch in range(first_epoch, cfg.epochs + 1):
        if order is None:
            order = list(range(n_items))
            random.shuffle(order)
            ep_loss, ep_batches, done = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        for bi, start in enumerate(range(0, len(order), cfg.batch_size), 1):
            if bi <= done:
                continue
            idxs = order[start:start + cfg.batch_size]
            if cached is not None:
                batch = _collate_cached([cached[i] for i in idxs], pad_id)
                batch["encoder_outputs"].last_hidden_state = (
                    batch["encoder_outputs"].last_hidden_state.to(device=device, dtype=dtype)
                )
                batch["attention_mask"] = batch["attention_mask"].to(device=device)
                batch["decoder_input_ids"] = batch["decoder_input_ids"].to(device=device)
                batch["labels"] = batch["labels"].to(device=device)
            else:
                batch = _collate_full([samples[i] for i in idxs], processor, cfg, rng=aug_rng)
                if batch is None:
                    continue
                batch = {
                    k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device))
                    for k, v in batch.items()
                }
            if scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(**batch)
                    loss = out.loss / cfg.grad_accum
                scaler.scale(loss).backward()
            else:
                out = model(**batch)
                loss = out.loss / cfg.grad_accum
                loss.backward()
            ep_loss += float(out.loss.detach())
            ep_batches += 1

            is_last = (start + cfg.batch_size) >= len(order)
            if bi % cfg.grad_accum == 0 or is_last:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    cfg.max_grad_norm,
                )
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if not is_last and progress.due():
                    save_progress(epoch, bi, order)
            if bi % 200 == 0:
                print(
                    f"[cohere-learn] epoch {epoch}/{cfg.epochs} batch {bi}/{math.ceil(len(order)/cfg.batch_size)} "
                    f"loss={ep_loss/ep_batches:.4f} elapsed={time.monotonic()-t0:.0f}s",
                    flush=True,
                )

        last_loss = ep_loss / max(1, ep_batches)
        print(
            f"[cohere-learn] epoch {epoch}/{cfg.epochs}  loss={last_loss:.4f}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}  elapsed={time.monotonic()-t0:.0f}s",
            flush=True,
        )
        order = None
        save_progress(epoch + 1, 0, None)

    # First, so that a model in place always has it.
    meta = {
        "base": cfg.base,
        "base_id": base_id,
        "family": "cohere",
        "decoder_only": decoder_only,
        "device_augment": cfg.device_augment and not decoder_only,
        "samples": n_items,
        "skipped": skipped,
        "audio_secs": round(total_audio_secs, 1),
        "epochs": cfg.epochs,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "lr": cfg.lr,
        "language": cfg.language,
        "transcript_mode": cfg.transcript_mode,
        "final_loss": round(last_loss, 4),
        "steps": global_step,
        "train_secs": round(secs_before + time.monotonic() - t0, 1),
        "config": dataclasses.asdict(cfg),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    adapter_dir = out_dir / "cohere"
    tmp = out_dir / "cohere.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    model.save_pretrained(str(tmp))
    processor.save_pretrained(str(tmp))
    into_place(tmp, adapter_dir)
    shutil.rmtree(out_dir / RESUME_DIR, ignore_errors=True)
    print(f"[cohere-learn] Saved LoRA adapter to {adapter_dir} ({meta['train_secs']}s)", flush=True)
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fine-tune Cohere Transcribe 2.0 (PEFT LoRA)")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="Run LoRA fine-tuning on an exported voiceio dataset")
    t.add_argument("--dataset", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--base", default="cohere-transcribe-2.0-nano")
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--grad-accum", type=int, default=2)
    t.add_argument("--lora-r", type=int, default=32)
    t.add_argument("--lora-alpha", type=int, default=64)
    t.add_argument("--language", default="en")
    t.add_argument("--transcript-mode", default="clean", choices=("clean", "verbatim"))
    t.add_argument("--full", action="store_true",
                   help="Train encoder+decoder LoRA even on CPU or an Apple GPU")
    t.add_argument("--no-device-augment", action="store_true", help="Disable multi-device mic augmentation")
    t.add_argument("--seed", type=int, default=0)

    args = p.parse_args(argv)
    if args.cmd == "train":
        cfg = CohereTrainConfig(
            base=args.base,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            language=args.language,
            transcript_mode=args.transcript_mode,
            decoder_only=False if args.full else None,
            device_augment=not args.no_device_augment,
            seed=args.seed,
        )
        train(args.dataset, args.out, cfg)


if __name__ == "__main__":
    main()
