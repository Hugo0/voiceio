"""Fine-tune Qwen3-TTS-12Hz-1.7B-Base on any voice (True-ICL LoRA) and serve it.

    prepare   audio folder or voiceio dataset → 24 kHz clips + dataset.jsonl + ref.wav
    train     True-ICL pure-PyTorch LoRA across talker (28L) + code_predictor (5L)
    speak     synthesize text to WAV using base Qwen3-TTS + saved LoRA adapter
    serve     OpenAI-compatible POST /v1/audio/speech HTTP server for `voiceio say`

Fixes four issues in upstream ``Qwen3-TTS/finetuning/sft_12hz.py``:
  1. Applies ``model.talker.text_projection(...)`` on text embeddings (parity with ``generate()``).
  2. Single causal shift on ``codec_0`` labels (no double-shift).
  3. Exact ``past_hidden`` (``t-1``) + unshifted cross-entropy on ``code_predictor``.
  4. Preserves ``tts_model_type="base"`` and frozen ``speaker_encoder``, training LoRA
     in mixed True In-Context Learning format so ``generate_voice_clone(ref_audio, ref_text)``
     runs live on top of the fine-tuned adapter without losing accent or timbre fidelity.

Heavy dependencies (``torch``, ``qwen_tts``, ``soundfile``, ``librosa``) are
imported lazily so desktop/server installs stay lightweight. Training and live
serving need a CUDA GPU (12–32 GB VRAM, e.g. Colab T4/L4 or an RTX 3060/4090).
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import io
import json
import logging
import math
import os
import random
import re
import shutil
import time
import wave
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
TARGET_SR = 24000
LORA_TARGET_SUFFIXES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)
QWEN3_TTS_HINT = "pip install qwen-tts soundfile librosa"
AUDIO_EXTS = frozenset({".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus"})


@dataclass
class Qwen3TTSTrainConfig:
    base_model: str = DEFAULT_BASE_MODEL
    epochs: int = 6
    lr_max: float = 8e-5
    lr_min: float = 8e-6
    weight_decay: float = 0.01
    grad_accum: int = 8
    lora_r: int = 32
    lora_alpha: float = 64.0
    lora_dropout: float = 0.05
    warmup_frac: float = 0.06
    max_grad_norm: float = 1.0
    sub_loss_weight: float = 0.5
    max_ref_frames: int = 120
    language: str = "english"
    val_count: int = 25
    seed: int = 42


def missing_qwen3_tts_deps() -> list[str]:
    """Packages required on the GPU box to train or serve Qwen3-TTS."""
    return [m for m in ("torch", "qwen_tts", "soundfile", "librosa")
            if importlib.util.find_spec(m) is None]


def require_qwen3_tts_deps() -> None:
    missing = missing_qwen3_tts_deps()
    if missing:
        raise RuntimeError(
            f"Qwen3-TTS needs {', '.join(missing)}: {QWEN3_TTS_HINT}"
        )


# ── pure-Python / NumPy audio & text helpers (no torch needed) ──────────

def speech_duration_secs(wav: np.ndarray, sr: int) -> float:
    """Active speech duration (ignoring leading/trailing silence)."""
    frame = max(int(sr * 0.025), 1)
    n = len(wav) // frame
    if n < 4:
        return len(wav) / max(sr, 1)
    rms = np.sqrt(np.mean(wav[:n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    thr = max(float(np.percentile(rms, 90)) * 0.08, 0.004)
    active = np.flatnonzero(rms >= thr)
    if len(active) < 2:
        return len(wav) / max(sr, 1)
    return float((active[-1] - active[0] + 1) * frame) / sr


def words_per_second(text: str, active_secs: float) -> float:
    words = re.findall(r"[A-Za-z0-9À-ÿ']+", text)
    return len(words) / max(active_secs, 0.5)


def estimate_snr_db(wav: np.ndarray, sr: int) -> float:
    """Rough active-to-noise-floor SNR in dB for picking the cleanest ref clip."""
    frame = max(int(sr * 0.025), 1)
    n = len(wav) // frame
    if n < 8:
        return 0.0
    rms = np.sqrt(np.mean(wav[:n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    sig = float(np.percentile(rms, 90))
    noise = max(float(np.percentile(rms, 10)), 1e-5)
    return float(20.0 * math.log10(max(sig, 1e-5) / noise))


def _wav_to_pcm16_bytes(wav: np.ndarray, sr: int) -> bytes:
    """Encode float32 [-1, 1] or int16 mono audio into standard WAV bytes."""
    arr = np.asarray(wav)
    if arr.dtype != np.int16:
        arr = np.clip(arr.astype(np.float32), -1.0, 1.0)
        arr = (arr * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


def _write_mono_wav(path: Path, wav: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_wav_to_pcm16_bytes(wav, sr))


def _load_audio_mono(path: Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 mono resampled to target_sr."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2 and sr == target_sr:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                return arr, target_sr
        except wave.Error:
            pass
    import librosa
    wav, _ = librosa.load(str(path), sr=target_sr, mono=True)
    return wav.astype(np.float32), target_sr


def _chmod_private(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


# ── Dataset preparation (from voiceio export OR raw audio folder) ────────

def _iter_manifest_entries(input_dir: Path) -> list[tuple[Path, str]]:
    """Read (audio_path, text) pairs from manifest.jsonl / train.jsonl if present."""
    for name in ("dataset.jsonl", "manifest.jsonl", "train.jsonl"):
        mf = input_dir / name
        if not mf.is_file():
            continue
        rows: list[tuple[Path, str]] = []
        for line in mf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rel = obj.get("audio") or obj.get("audio_filepath") or obj.get("path") or ""
            text = (obj.get("text") or obj.get("transcript") or "").strip()
            if not rel or not text:
                continue
            p = Path(rel)
            if not p.is_absolute():
                p = input_dir / p
            if p.is_file():
                rows.append((p, text))
        if rows:
            return rows
    return []


def prepare_dataset(
    input_dir: Path,
    out_dir: Path,
    *,
    min_secs: float = 2.0,
    max_secs: float = 15.0,
    min_wps: float = 1.5,
    max_wps: float = 3.6,
    whisper_model: str = "small",
    language: str | None = None,
) -> dict:
    """Curate clean 24 kHz mono clips + ref.wav from a voiceio export or audio folder.

    If ``input_dir`` has no JSONL manifest (and no ``.txt`` sidecars), transcribes
    clips with ``faster-whisper`` automatically. Selects the cleanest mid-pace
    5–10s clip as ``ref.wav`` / ``ref.txt`` for live True-ICL voice cloning.
    """
    input_dir = Path(input_dir).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    pairs = _iter_manifest_entries(input_dir)
    if not pairs:
        audio_files = sorted(
            p for p in input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        if not audio_files:
            raise FileNotFoundError(f"No audio files or manifest found in {input_dir}")

        asr = None
        for p in audio_files:
            sidecar = p.with_suffix(".txt")
            if sidecar.is_file():
                text = sidecar.read_text(encoding="utf-8").strip()
            else:
                if asr is None:
                    from voiceio.core.decoders.faster_whisper.worker import load_model
                    asr = load_model(whisper_model, device="auto", compute_type="int8")
                segs, _ = asr.transcribe(str(p), language=language, beam_size=2)
                text = " ".join(s.text.strip() for s in segs).strip()
            if text:
                pairs.append((p, text))

    kept: list[dict] = []
    skipped = {"duration": 0, "pace": 0, "silent": 0}
    for idx, (src_path, text) in enumerate(pairs):
        wav, sr = _load_audio_mono(src_path, TARGET_SR)
        dur = len(wav) / sr
        if dur < min_secs or dur > max_secs:
            skipped["duration"] += 1
            continue
        peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
        if peak < 0.01:
            skipped["silent"] += 1
            continue
        # Gentle peak normalization (-1 dBFS) for consistent codec tokenization.
        wav = (wav / max(peak, 1e-6) * 0.89).astype(np.float32)
        active = speech_duration_secs(wav, sr)
        wps = words_per_second(text, active)
        if wps < min_wps or wps > max_wps:
            skipped["pace"] += 1
            continue
        snr = estimate_snr_db(wav, sr)
        rel = f"clips/utt_{len(kept):05d}.wav"
        _write_mono_wav(out_dir / rel, wav, sr)
        kept.append({
            "id": f"utt_{len(kept):05d}",
            "audio": rel,
            "text": text,
            "secs": round(dur, 2),
            "wps": round(wps, 2),
            "snr_db": round(snr, 1),
        })

    if not kept:
        raise RuntimeError(
            f"No clips passed filtering (skipped={skipped}). "
            "Check audio length (2..15s) and pace filters."
        )

    median_wps = float(np.median([r["wps"] for r in kept]))

    # Pick the cleanest 5–10s clip closest to the speaker's median pace as ref.wav.
    def _ref_score(r: dict) -> float:
        dur_bonus = 2.0 if 5.0 <= r["secs"] <= 10.0 else -abs(r["secs"] - 7.5) * 0.3
        pace_pen = -abs(r["wps"] - median_wps) * 2.0
        return r["snr_db"] * 0.25 + dur_bonus + pace_pen

    best_ref = max(kept, key=_ref_score)
    shutil.copy2(out_dir / best_ref["audio"], out_dir / "ref.wav")
    (out_dir / "ref.txt").write_text(best_ref["text"], encoding="utf-8")

    with (out_dir / "dataset.jsonl").open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "clips": len(kept),
        "total_minutes": round(sum(r["secs"] for r in kept) / 60.0, 2),
        "median_wps": round(median_wps, 2),
        "ref_clip": best_ref["id"],
        "ref_text": best_ref["text"],
        "skipped": skipped,
        "sample_rate": TARGET_SR,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ── Pure-PyTorch LoRA (talker + code_predictor, zero peft dependency) ────

def _make_lora_linear_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LoRALinear(nn.Module):
        def __init__(
            self, base: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.05,
        ):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.r = r
            self.base_scaling = alpha / r
            self.scale = 1.0
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            dev = base.weight.device
            self.lora_A = nn.Parameter(
                torch.empty(r, base.in_features, device=dev, dtype=torch.float32)
            )
            self.lora_B = nn.Parameter(
                torch.zeros(base.out_features, r, device=dev, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            if self.scale == 0.0:
                return out
            delta = F.linear(F.linear(self.drop(x).float(), self.lora_A), self.lora_B)
            return out + (delta * (self.base_scaling * self.scale)).to(out.dtype)

    return LoRALinear


def inject_lora(
    root_module,
    *,
    target_suffixes: tuple[str, ...] = LORA_TARGET_SUFFIXES,
    r: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
) -> list:
    """Wrap matching ``nn.Linear`` layers under ``root_module`` with pure-PyTorch LoRA."""
    import torch.nn as nn

    LoRALinear = _make_lora_linear_class()
    replaced = []
    for name, mod in list(root_module.named_modules()):
        if isinstance(mod, nn.Linear) and any(name.endswith(s) for s in target_suffixes):
            parts = name.split(".")
            parent = root_module
            for p in parts[:-1]:
                parent = getattr(parent, p)
            lora = LoRALinear(mod, r=r, alpha=alpha, dropout=dropout)
            setattr(parent, parts[-1], lora)
            replaced.append(lora)
    return replaced


def set_lora_scale(lora_layers: list, scale: float) -> None:
    for m in lora_layers:
        m.scale = float(scale)


def save_lora_adapter(talker_module, path: Path) -> None:
    """Save only the LoRA A/B weights (fp16, ~74 MB for r=32 on 1.7B)."""
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {
        k: v.detach().cpu().half()
        for k, v in talker_module.state_dict().items()
        if "lora_" in k
    }
    torch.save(sd, path)
    _chmod_private(path)


def load_lora_adapter(
    talker_module,
    adapter_path: Path,
    *,
    r: int = 32,
    alpha: float = 64.0,
    scale: float = 1.0,
) -> list:
    """Inject LoRA layers into ``talker_module`` and load saved weights."""
    import torch
    lora_layers = inject_lora(talker_module, r=r, alpha=alpha, dropout=0.0)
    sd = torch.load(adapter_path, map_location="cpu", weights_only=True)
    missing, unexpected = talker_module.load_state_dict(sd, strict=False)
    lora_missing = [k for k in missing if "lora_" in k]
    if lora_missing or unexpected:
        raise RuntimeError(
            f"Adapter weight mismatch (missing={len(lora_missing)}, unexpected={len(unexpected)})"
        )
    set_lora_scale(lora_layers, scale)
    return lora_layers


# ── True-ICL LoRA Training (GPU) ─────────────────────────────────────────

def _precompute_corpus(tts, dataset_dir: Path, rows: list[dict], dtype) -> tuple[list, list]:
    """Encode every clip into 12 Hz audio codes (T, 16) and speaker embeddings."""
    import librosa
    import torch
    from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

    model = tts.model
    dev = model.device
    codes_all = []
    spks_all = []
    for r in rows:
        wav_path = dataset_dir / r["audio"]
        wav, _ = librosa.load(str(wav_path), sr=TARGET_SR, mono=True)
        enc = model.speech_tokenizer.encode(wav, sr=TARGET_SR)
        codes = enc.audio_codes[0].detach().cpu().to(torch.int16)
        mel = mel_spectrogram(
            torch.from_numpy(wav).unsqueeze(0),
            n_fft=1024, num_mels=128, sampling_rate=TARGET_SR,
            hop_size=256, win_size=1024, fmin=0, fmax=12000,
        ).transpose(1, 2).to(dev, dtype=dtype)
        with torch.no_grad():
            spk = model.speaker_encoder(mel).squeeze(0).detach().cpu().half()
        codes_all.append(codes)
        spks_all.append(spk)
    return codes_all, spks_all


def train_qwen3_tts(
    dataset_dir: Path,
    out_dir: Path,
    cfg: Qwen3TTSTrainConfig | None = None,
) -> dict:
    """Train a True-ICL LoRA adapter on ``dataset_dir`` and save to ``out_dir``."""
    require_qwen3_tts_deps()
    import torch
    import torch.nn.functional as F
    from qwen_tts import Qwen3TTSModel

    cfg = cfg or Qwen3TTSTrainConfig()
    dataset_dir = Path(dataset_dir).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    manifest = dataset_dir / "dataset.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Missing {manifest} — run `python -m voiceio.learn.qwen3_tts prepare` first"
        )
    rows = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) < 5:
        raise RuntimeError(f"Need at least 5 clips to train, found {len(rows)}")

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    device_map = "cuda:0" if torch.cuda.is_available() else "cpu"

    log.info("Loading %s (%s on %s)", cfg.base_model, amp_dtype, device_map)
    tts = Qwen3TTSModel.from_pretrained(
        cfg.base_model, device_map=device_map, dtype=amp_dtype,
    )
    model = tts.model
    mcfg, tcfg = model.config, model.config.talker_config
    dev = model.device

    cache_path = out_dir / "precomputed.pt"
    if cache_path.is_file():
        cached = torch.load(cache_path, weights_only=False)
        train_codes, train_spks = cached["train_codes"], cached["train_spks"]
    else:
        log.info("Precomputing 12 Hz audio codes and speaker embeddings for %d clips...", len(rows))
        train_codes, train_spks = _precompute_corpus(tts, dataset_dir, rows, amp_dtype)
        torch.save({"train_codes": train_codes, "train_spks": train_spks}, cache_path)
        _chmod_private(cache_path)

    for p in model.parameters():
        p.requires_grad = False
    lora_layers = inject_lora(
        model.talker,
        r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout,
    )
    trainable = [p for m in lora_layers for p in (m.lora_A, m.lora_B)]
    log.info(
        "Injected %d LoRA layers (%.2fM trainable params)",
        len(lora_layers), sum(p.numel() for p in trainable) / 1e6,
    )

    model.talker.model.gradient_checkpointing_enable()
    model.talker.model.config.use_cache = False

    asst_role_ids, tgt_text_ids, ref_text_ids = [], [], []
    for r in rows:
        aid = tts._tokenize_texts([tts._build_assistant_text(r["text"])])[0]
        asst_role_ids.append(aid[:, :3])
        tgt_text_ids.append(aid[:, 3:-5])
        rid = tts._tokenize_texts([tts._build_ref_text(r["text"])])[0][:, 3:-2]
        ref_text_ids.append(rid)

    indices = list(range(len(rows)))
    random.Random(cfg.seed).shuffle(indices)
    n_val = min(cfg.val_count, max(1, len(rows) // 10))
    val_idx = indices[:n_val]
    trn_idx = indices[n_val:]
    lang_key = cfg.language.strip().lower()
    lang_id = tcfg.codec_language_id.get(lang_key, tcfg.codec_language_id.get("english"))

    def forward_one(idx: int, ref_i: int | None, mode: str, use_lang: bool):
        tc = train_codes[idx].long().to(dev)
        role_ids = asst_role_ids[idx].to(dev)
        tgt_ids = tgt_text_ids[idx].to(dev)

        def proj(ids):
            return model.talker.text_projection(model.talker.get_text_embeddings()(ids))

        def codec_emb(ids):
            return model.talker.get_input_embeddings()(ids)

        def sum16(c):
            e = codec_emb(c[:, 0])
            for i in range(1, 16):
                e = e + model.talker.code_predictor.get_input_embeddings()[i - 1](c[:, i])
            return e

        special = proj(
            torch.tensor([[mcfg.tts_bos_token_id, mcfg.tts_eos_token_id, mcfg.tts_pad_token_id]], device=dev)
        )
        tts_bos_e, tts_eos_e, tts_pad_e = special.chunk(3, dim=1)

        if use_lang and lang_id is not None:
            prefill_c = [tcfg.codec_think_id, tcfg.codec_think_bos_id, lang_id, tcfg.codec_think_eos_id]
        else:
            prefill_c = [tcfg.codec_nothink_id, tcfg.codec_think_bos_id, tcfg.codec_think_eos_id]

        c0 = codec_emb(torch.tensor([prefill_c], device=dev))
        c_pad = codec_emb(torch.tensor([[tcfg.codec_pad_id]], device=dev))
        c_bos = codec_emb(torch.tensor([[tcfg.codec_bos_id]], device=dev))
        c_eos = codec_emb(torch.tensor([[tcfg.codec_eos_token_id]], device=dev))

        spk_src = ref_i if ref_i is not None else idx
        spk_e = train_spks[spk_src].to(dev, dtype=c0.dtype).view(1, 1, -1)

        codec_pref = torch.cat([c0, spk_e, c_pad], dim=1)
        text_pref = torch.cat(
            [tts_pad_e.expand(-1, codec_pref.shape[1] - 1, -1), tts_bos_e], dim=1
        )
        prefix = torch.cat([proj(role_ids), text_pref + codec_pref], dim=1)
        tc_emb = sum16(tc).unsqueeze(0)

        if mode == "no_icl" or ref_i is None:
            txt_blk = torch.cat([proj(tgt_ids), tts_eos_e], dim=1) + c_pad.expand(-1, tgt_ids.shape[1] + 1, -1)
            aud_blk = torch.cat([c_bos, tc_emb, c_eos], dim=1) + tts_pad_e.expand(-1, tc.shape[0] + 2, -1)
            seq = torch.cat([prefix, txt_blk, aud_blk], dim=1)
            tgt_start = prefix.shape[1] + txt_blk.shape[1] + 1
        else:
            rc = train_codes[ref_i].long().to(dev)[: cfg.max_ref_frames]
            rc_emb = sum16(rc).unsqueeze(0)
            ref_ids = ref_text_ids[ref_i].to(dev)
            txt_cat = torch.cat([ref_ids, tgt_ids], dim=-1)
            if mode == "non_streaming_icl":
                txt_blk = torch.cat([proj(txt_cat), tts_eos_e], dim=1) + c_pad.expand(-1, txt_cat.shape[1] + 1, -1)
                aud_blk = torch.cat([c_bos, rc_emb, tc_emb, c_eos], dim=1) + tts_pad_e.expand(
                    -1, rc.shape[0] + tc.shape[0] + 2, -1
                )
                seq = torch.cat([prefix, txt_blk, aud_blk], dim=1)
                tgt_start = prefix.shape[1] + txt_blk.shape[1] + 1 + rc.shape[0]
            else:
                txt_all = torch.cat([proj(txt_cat), tts_eos_e], dim=1)
                aud_all = torch.cat([c_bos, rc_emb, tc_emb, c_eos], dim=1)
                lt, la = txt_all.shape[1], aud_all.shape[1]
                if lt < la:
                    txt_all = torch.cat([txt_all, tts_pad_e.expand(-1, la - lt, -1)], dim=1)
                else:
                    aud_all = torch.cat([aud_all, c_eos.expand(-1, lt - la, -1)], dim=1)
                seq = torch.cat([prefix, txt_all + aud_all], dim=1)
                tgt_start = prefix.shape[1] + 1 + rc.shape[0]

        n_frames = tc.shape[0]
        if torch.is_grad_enabled():
            seq = seq.detach().requires_grad_(True)
        out = model.talker(inputs_embeds=seq, use_cache=False, output_hidden_states=True)
        logits = out.logits[0]
        h = out.hidden_states[0][-1][0]

        c0_targets = torch.cat([tc[:, 0], torch.tensor([tcfg.codec_eos_token_id], device=dev)])
        c0_loss = F.cross_entropy(logits[tgt_start - 1 : tgt_start + n_frames].float(), c0_targets)
        sub_logits, _ = model.talker.forward_sub_talker_finetune(
            tc, h[tgt_start - 1 : tgt_start - 1 + n_frames]
        )
        sub_loss = F.cross_entropy(
            sub_logits.reshape(-1, sub_logits.shape[-1]).float(), tc[:, 1:].reshape(-1)
        )
        return c0_loss + cfg.sub_loss_weight * sub_loss, c0_loss.detach(), sub_loss.detach()

    def eval_val() -> tuple[float, float]:
        model.eval()
        c0s, subs = [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
            for k, idx in enumerate(val_idx):
                ref_i = trn_idx[(k * 17) % len(trn_idx)]
                _, c0l, sl = forward_one(idx, ref_i, "streaming_icl", True)
                c0s.append(c0l.item())
                subs.append(sl.item())
        return float(np.mean(c0s)), float(np.mean(subs))

    total_steps = max(1, (len(trn_idx) // cfg.grad_accum) * cfg.epochs)
    warmup_steps = max(5, int(cfg.warmup_frac * total_steps))
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr_max, weight_decay=cfg.weight_decay)
    use_scaler = torch.cuda.is_available() and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val = float("inf")
    best_epoch = 0
    history = []
    global_step = 0
    t0 = time.monotonic()

    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.monotonic()
        order = trn_idx.copy()
        random.shuffle(order)
        model.talker.train()
        model.talker.model.config.use_cache = False
        optimizer.zero_grad(set_to_none=True)

        run_c0 = run_sub = 0.0
        for step_i, idx in enumerate(order, 1):
            u = random.random()
            mode = "streaming_icl" if u < 0.55 else ("non_streaming_icl" if u < 0.85 else "no_icl")
            ref_i = None
            if mode != "no_icl" and len(trn_idx) > 1:
                ref_i = trn_idx[random.randrange(len(trn_idx))]
                if ref_i == idx:
                    ref_i = trn_idx[(trn_idx.index(idx) + 1) % len(trn_idx)]
            use_lang = random.random() < 0.55

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                loss, c0l, sl = forward_one(idx, ref_i, mode, use_lang)
                loss_scaled = loss / cfg.grad_accum

            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            run_c0 += c0l.item()
            run_sub += sl.item()

            if step_i % cfg.grad_accum == 0 or step_i == len(order):
                global_step += 1
                if global_step <= warmup_steps:
                    lr = cfg.lr_max * global_step / warmup_steps
                else:
                    prog = min(1.0, (global_step - warmup_steps) / max(total_steps - warmup_steps, 1))
                    lr = cfg.lr_min + 0.5 * (cfg.lr_max - cfg.lr_min) * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        val_c0, val_sub = eval_val()
        val_total = val_c0 + cfg.sub_loss_weight * val_sub
        ep_secs = round(time.monotonic() - ep_t0, 1)
        row = {
            "epoch": epoch,
            "trn_c0": round(run_c0 / len(order), 4),
            "trn_sub": round(run_sub / len(order), 4),
            "val_c0": round(val_c0, 4),
            "val_sub": round(val_sub, 4),
            "secs": ep_secs,
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{cfg.epochs} ({ep_secs}s) | trn={row['trn_c0']:.4f}/{row['trn_sub']:.4f} "
            f"| val={row['val_c0']:.4f}/{row['val_sub']:.4f}",
            flush=True,
        )
        if val_total < best_val:
            best_val = val_total
            best_epoch = epoch
            save_lora_adapter(model.talker, out_dir / "adapter.pt")

    for fname in ("ref.wav", "ref.txt"):
        src = dataset_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)
            _chmod_private(out_dir / fname)

    summary = {
        "base_model": cfg.base_model,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val, 4),
        "train_clips": len(trn_idx),
        "val_clips": len(val_idx),
        "elapsed_secs": round(time.monotonic() - t0, 1),
        "config": dataclasses.asdict(cfg),
        "history": history,
    }
    meta_path = out_dir / "adapter_meta.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _chmod_private(meta_path)
    return summary


# ── Inference + OpenAI-compatible HTTP TTS server ────────────────────────

class Qwen3TTSSynthesizer:
    """Loads Qwen3-TTS base + a saved True-ICL LoRA adapter and synthesizes WAVs."""

    def __init__(
        self,
        adapter_dir: Path,
        *,
        base_model: str = "",
        scale: float = 1.0,
        language: str = "English",
    ):
        require_qwen3_tts_deps()
        import torch
        from qwen_tts import Qwen3TTSModel

        self.adapter_dir = Path(adapter_dir).expanduser().resolve()
        meta_path = self.adapter_dir / "adapter_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        model_id = base_model or meta.get("base_model") or DEFAULT_BASE_MODEL
        r = int(meta.get("lora_r", 32))
        alpha = float(meta.get("lora_alpha", 64.0))

        self._dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )
        device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.tts = Qwen3TTSModel.from_pretrained(
            model_id, device_map=device_map, dtype=self._dtype,
        )
        adapter_pt = self.adapter_dir / "adapter.pt"
        if adapter_pt.is_file():
            self._lora = load_lora_adapter(
                self.tts.model.talker, adapter_pt, r=r, alpha=alpha, scale=scale,
            )
        else:
            self._lora = []

        ref_wav = self.adapter_dir / "ref.wav"
        ref_txt = self.adapter_dir / "ref.txt"
        if not ref_wav.is_file() or not ref_txt.is_file():
            raise FileNotFoundError(
                f"Expected ref.wav and ref.txt in {self.adapter_dir}"
            )
        self._prompt = self.tts.create_voice_clone_prompt(
            ref_audio=str(ref_wav),
            ref_text=ref_txt.read_text(encoding="utf-8").strip(),
            x_vector_only_mode=False,
        )
        self.language = language
        self.tts.model.eval()

    def synthesize(self, text: str, *, language: str = "") -> tuple[np.ndarray, int]:
        import torch
        lang = language or self.language
        with torch.no_grad(), torch.amp.autocast(
            "cuda", dtype=self._dtype, enabled=torch.cuda.is_available()
        ):
            wavs, sr = self.tts.generate_voice_clone(
                text=text,
                language=lang,
                voice_clone_prompt=self._prompt,
                non_streaming_mode=False,
                temperature=0.85,
                top_p=0.95,
                repetition_penalty=1.05,
            )
        return np.asarray(wavs[0], dtype=np.float32), int(sr)


def make_speech_handler(synth_fn):
    """Build an OpenAI-compatible ``POST /v1/audio/speech`` HTTP handler."""

    class SpeechHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if not self.path.rstrip("/").endswith("/audio/speech"):
                self.send_error(404, "Not Found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self.send_error(400, "Invalid JSON")
                return
            text = (body.get("input") or "").strip()
            if not text:
                self.send_error(400, "Missing 'input'")
                return
            wav, sr = synth_fn(text, body.get("language") or "")
            payload = _wav_to_pcm16_bytes(wav, sr)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt: str, *args) -> None:
            log.info("qwen3-tts HTTP: " + fmt, *args)

    return SpeechHandler


def serve_http(
    adapter_dir: Path, *, host: str = "127.0.0.1", port: int = 8880,
    language: str = "English", scale: float = 1.0,
) -> None:
    synth = Qwen3TTSSynthesizer(adapter_dir, scale=scale, language=language)
    handler = make_speech_handler(lambda text, lang: synth.synthesize(text, language=lang))
    server = HTTPServer((host, port), handler)
    print(f"Serving Qwen3-TTS LoRA on http://{host}:{port}/v1/audio/speech", flush=True)
    server.serve_forever()


# ── CLI ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="python -m voiceio.learn.qwen3_tts",
        description="Prepare, True-ICL LoRA fine-tune, speak, or serve Qwen3-TTS-1.7B.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Curate 24 kHz clips + ref.wav from a folder or export")
    p_prep.add_argument("input_dir", type=Path)
    p_prep.add_argument("out_dir", type=Path)
    p_prep.add_argument("--whisper-model", default="small")
    p_prep.add_argument("--language", default=None)

    p_trn = sub.add_parser("train", help="Train True-ICL LoRA on a prepared dataset (CUDA GPU)")
    p_trn.add_argument("dataset_dir", type=Path)
    p_trn.add_argument("out_dir", type=Path)
    p_trn.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p_trn.add_argument("--epochs", type=int, default=6)
    p_trn.add_argument("--lora-r", type=int, default=32)
    p_trn.add_argument("--grad-accum", type=int, default=8)
    p_trn.add_argument("--lr", type=float, default=8e-5)
    p_trn.add_argument("--language", default="english")

    p_spk = sub.add_parser("speak", help="Synthesize text to WAV with a trained LoRA adapter")
    p_spk.add_argument("adapter_dir", type=Path)
    p_spk.add_argument("--text", required=True)
    p_spk.add_argument("--out", type=Path, required=True)
    p_spk.add_argument("--lang", default="English")
    p_spk.add_argument("--scale", type=float, default=1.0)

    p_srv = sub.add_parser("serve", help="Run an OpenAI-compatible /v1/audio/speech server")
    p_srv.add_argument("adapter_dir", type=Path)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8880)
    p_srv.add_argument("--lang", default="English")
    p_srv.add_argument("--scale", type=float, default=1.0)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.cmd == "prepare":
        meta = prepare_dataset(
            args.input_dir, args.out_dir,
            whisper_model=args.whisper_model, language=args.language,
        )
        print(json.dumps(meta, indent=2))
    elif args.cmd == "train":
        cfg = Qwen3TTSTrainConfig(
            base_model=args.base_model,
            epochs=args.epochs,
            lora_r=args.lora_r,
            lora_alpha=float(args.lora_r * 2),
            grad_accum=args.grad_accum,
            lr_max=args.lr,
            lr_min=args.lr / 10.0,
            language=args.language,
        )
        summary = train_qwen3_tts(args.dataset_dir, args.out_dir, cfg)
        print(json.dumps(summary, indent=2))
    elif args.cmd == "speak":
        synth = Qwen3TTSSynthesizer(args.adapter_dir, scale=args.scale, language=args.lang)
        wav, sr = synth.synthesize(args.text, language=args.lang)
        _write_mono_wav(args.out, wav, sr)
        print(f"Wrote {args.out} ({len(wav) / sr:.2f}s @ {sr} Hz)")
    elif args.cmd == "serve":
        serve_http(
            args.adapter_dir, host=args.host, port=args.port,
            language=args.lang, scale=args.scale,
        )


if __name__ == "__main__":
    main()
