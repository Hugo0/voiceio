"""Fine-tune Kyutai Pocket TTS (109M FlowLM + Mimi) on any voice for local CPU TTS.

    prepare   audio folder or voiceio dataset -> 24 kHz clips + dataset.jsonl + ref.wav
    train     pure-PyTorch LoRA over FlowLM (transformer + flow_net) using exact
              Lagrangian Self Distillation (LSD) + EOS loss, merged cleanly back
              into a standalone 219 MB .safetensors file for zero-overhead CPU use
    speak     synthesize text to a 24 kHz WAV using the merged .safetensors + ref.wav

Heavy dependencies (``torch``, ``pocket_tts``, ``safetensors``, ``soundfile``)
are imported lazily so desktop and headless server installs stay lightweight.
Training runs comfortably on any 8-24 GB CUDA GPU (e.g. Colab T4/L4/A100,
~5-10 min for 1 hour of speech); the merged checkpoint runs offline on a laptop
CPU at ~2x real-time via ``[tts] engine = "pocket"``.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import logging
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from voiceio.learn.qwen3_tts import (
    TARGET_SR,
    _load_audio_mono,
    _write_mono_wav,
    prepare_dataset,
)

log = logging.getLogger(__name__)

POCKET_TTS_HINT = "pip install pocket-tts safetensors soundfile"
DEFAULT_LANGUAGE = "english"


@dataclass
class PocketTTSTrainConfig:
    language: str = DEFAULT_LANGUAGE
    epochs: int = 20
    batch_size: int = 16
    lr_max: float = 1.5e-4
    lr_min: float = 1.5e-5
    weight_decay: float = 0.01
    lora_r: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    include_flow_net: bool = True
    flow_batch_multiplier: int = 4
    eos_loss_weight: float = 0.1
    voice_dropout: float = 0.05
    p_equal: float = 0.75
    distill_prob: float = 0.25
    warmup_frac: float = 0.06
    max_grad_norm: float = 1.0
    val_count: int = 25
    seed: int = 42


def missing_pocket_tts_deps() -> list[str]:
    """Packages required on the training box to fine-tune Pocket TTS."""
    return [
        m for m in ("torch", "pocket_tts", "safetensors", "soundfile")
        if importlib.util.find_spec(m) is None
    ]


def require_pocket_tts_deps() -> None:
    missing = missing_pocket_tts_deps()
    if missing:
        raise RuntimeError(
            f"Pocket TTS training needs {', '.join(missing)}: {POCKET_TTS_HINT}"
        )


def _chmod_private(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _build_lora_linear_cls():
    """Return a pure-PyTorch LoRALinear class (imported lazily to keep base headless)."""
    import torch
    from torch import nn

    class LoRALinear(nn.Module):
        """Drop-in LoRA wrapper over nn.Linear that merges cleanly back to a plain Linear."""

        def __init__(
            self,
            base: nn.Linear,
            r: int = 16,
            alpha: float = 32.0,
            dropout: float = 0.05,
        ):
            super().__init__()
            self.base = base
            self.r = r
            self.alpha = alpha
            self.scale = alpha / r
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.lora_A = nn.Linear(
                base.in_features,
                r,
                bias=False,
                dtype=base.weight.dtype,
                device=base.weight.device,
            )
            self.lora_B = nn.Linear(
                r,
                base.out_features,
                bias=False,
                dtype=base.weight.dtype,
                device=base.weight.device,
            )
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)
            for p in self.base.parameters():
                p.requires_grad = False

        @property
        def weight(self) -> torch.Tensor:
            return self.base.weight

        @property
        def bias(self) -> torch.Tensor | None:
            return self.base.bias

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            delta = self.lora_B(self.lora_A(self.drop(x))) * self.scale
            return out + delta

        @torch.no_grad()
        def merged_weight(self) -> torch.Tensor:
            w = self.base.weight.detach().float()
            delta = (self.lora_B.weight.detach().float() @ self.lora_A.weight.detach().float()) * self.scale
            return (w + delta).to(self.base.weight.dtype).contiguous()

    return LoRALinear


def inject_lora(
    flow_lm,
    *,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    include_flow_net: bool = True,
) -> list[str]:
    """Attach LoRA adapters to FlowLM transformer projections (and optionally flow_net)."""
    from torch import nn

    LoRALinear = _build_lora_linear_cls()
    wrapped: list[str] = []

    for i, layer in enumerate(flow_lm.transformer.layers):
        targets = (
            (layer.self_attn, "in_proj", f"transformer.layers.{i}.self_attn.in_proj"),
            (layer.self_attn, "out_proj", f"transformer.layers.{i}.self_attn.out_proj"),
            (layer, "linear1", f"transformer.layers.{i}.linear1"),
            (layer, "linear2", f"transformer.layers.{i}.linear2"),
        )
        for parent, attr, tag in targets:
            mod = getattr(parent, attr, None)
            if isinstance(mod, nn.Linear):
                setattr(parent, attr, LoRALinear(mod, r=r, alpha=alpha, dropout=dropout))
                wrapped.append(tag)

    if include_flow_net and hasattr(flow_lm, "flow_net"):
        fn = flow_lm.flow_net
        # dropout=0.0 inside flow_net keeps torch.func.jvp deterministic for LSD loss.
        if isinstance(getattr(fn, "cond_embed", None), nn.Linear):
            fn.cond_embed = LoRALinear(fn.cond_embed, r=r, alpha=alpha, dropout=0.0)
            wrapped.append("flow_net.cond_embed")
        for i, blk in enumerate(getattr(fn, "res_blocks", ())):
            for seq_name, idx in (("mlp", 0), ("mlp", 2), ("adaLN_modulation", 1)):
                seq = getattr(blk, seq_name, None)
                if seq is not None and len(seq) > idx and isinstance(seq[idx], nn.Linear):
                    seq[idx] = LoRALinear(seq[idx], r=r, alpha=alpha, dropout=0.0)
                    wrapped.append(f"flow_net.res_blocks.{i}.{seq_name}.{idx}")
        final_layer = getattr(fn, "final_layer", None)
        if final_layer is not None and isinstance(getattr(final_layer, "linear", None), nn.Linear):
            final_layer.linear = LoRALinear(final_layer.linear, r=r, alpha=alpha, dropout=0.0)
            wrapped.append("flow_net.final_layer.linear")

    return wrapped


def merge_lora_to_state_dict(tts_model, *, bfloat16: bool = False) -> dict:
    """Merge any LoRA layers into plain weights and return a CPU state_dict.

    The returned dict has the exact keys and shapes of stock Pocket TTS
    ``model.safetensors`` so it loads with zero runtime overhead. Passing
    ``bfloat16=True`` stores floating weights in bfloat16 (~219 MB on disk,
    matching stock Kyutai Pocket TTS checkpoints).
    """
    import torch

    sd: dict = {}
    lora_prefixes: set[str] = set()

    for name, mod in tts_model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "base"):
            lora_prefixes.add(name)
            w = mod.merged_weight().cpu()
            sd[f"{name}.weight"] = w.to(torch.bfloat16).contiguous() if bfloat16 else w
            if mod.base.bias is not None:
                b = mod.base.bias.detach().cpu().contiguous()
                sd[f"{name}.bias"] = b.to(torch.bfloat16).contiguous() if bfloat16 else b

    for key, tensor in tts_model.state_dict().items():
        if any(key.startswith(pref + ".") for pref in lora_prefixes):
            continue
        t = tensor.detach().cpu().contiguous()
        if bfloat16 and t.is_floating_point():
            t = t.to(torch.bfloat16).contiguous()
        sd[key] = t

    return sd


def _build_sequences(
    fl,
    normalized_latents,
    text_tokens: list,
    voice_latents,
    num_voice_frames,
    *,
    voice_dropout: float = 0.0,
):
    """Exact Kyutai training sequence layout: [bos_before_voice, voice, text, bos, audio[:-1]]."""
    import torch
    import torch.nn.functional as F

    B, T_audio, _ = normalized_latents.shape
    device = normalized_latents.device
    bos = fl.bos_emb.view(1, 1, -1).expand(B, 1, -1)
    audio_in = torch.cat([bos, normalized_latents[:, :-1]], dim=1)
    audio_emb = fl.input_linear(audio_in)
    dtype = audio_emb.dtype
    voice_emb = F.linear(voice_latents.to(fl.speaker_proj_weight.dtype), fl.speaker_proj_weight)
    Tv = voice_emb.shape[1]

    keep_voice_cpu = (
        torch.rand(B) < (1.0 - voice_dropout)
        if voice_dropout > 0
        else torch.ones(B, dtype=torch.bool)
    )
    v_len_cpu = num_voice_frames.cpu().long().clamp(max=Tv) * keep_voice_cpu

    text_lens_cpu = torch.tensor([t.shape[0] for t in text_tokens], dtype=torch.long)
    Lmax = int(text_lens_cpu.max())
    pad_id = fl.conditioner.embed.num_embeddings - 1
    text_pad_cpu = torch.full((B, Lmax), pad_id, dtype=torch.long)
    for b, tok in enumerate(text_tokens):
        text_pad_cpu[b, : tok.shape[0]] = tok
    text_emb = fl.conditioner(text_pad_cpu.to(device)).to(dtype)

    prefix_lengths_cpu = 1 + v_len_cpu + text_lens_cpu
    max_len = int((prefix_lengths_cpu + T_audio).max())
    v_len = v_len_cpu.to(device)
    t_len = text_lens_cpu.to(device)
    prefix_lengths = prefix_lengths_cpu.to(device)

    x = torch.zeros(B, max_len, audio_emb.shape[-1], device=device, dtype=dtype)
    x[:, 0] = fl.bos_before_voice[0].to(dtype)
    rows = torch.arange(B, device=device)

    vpos = 1 + torch.arange(Tv, device=device)
    vmask = torch.arange(Tv, device=device)[None, :] < v_len[:, None]
    x[rows[:, None].expand(-1, Tv)[vmask], vpos[None, :].expand(B, -1)[vmask]] = voice_emb.to(dtype)[vmask]

    tpos = 1 + v_len[:, None] + torch.arange(Lmax, device=device)[None, :]
    tmask = torch.arange(Lmax, device=device)[None, :] < t_len[:, None]
    x[rows[:, None].expand(-1, Lmax)[tmask], tpos[tmask]] = text_emb[tmask]

    apos = prefix_lengths[:, None] + torch.arange(T_audio, device=device)[None, :]
    x[rows[:, None].expand(-1, T_audio).reshape(-1), apos.reshape(-1)] = audio_emb.reshape(-1, audio_emb.shape[-1])
    return x, prefix_lengths


def _lsd_loss(
    flow_net,
    sel_z,
    sel_target,
    *,
    step_idx: int,
    p_equal: float = 0.75,
    distill_prob: float = 0.25,
    lognorm_mean: float = 0.4,
    lognorm_std: float = 1.0,
    compute_distill: bool = True,
):
    """Exact Kyutai Lagrangian Self Distillation objective (diagonal + JVP self-distill)."""
    import torch

    x = sel_target
    e = torch.randn_like(x)
    v_t = partial(flow_net, sel_z)

    # Diagonal OT-CFM term at s == t
    t = torch.sigmoid(torch.randn_like(x[..., :1]) * lognorm_std + lognorm_mean)
    x_t = t * x + (1.0 - t) * e
    v = x - e
    flow_diag = (v_t(t, t, x_t) - v).square().mean(dim=-1)
    diag_val = float(flow_diag.mean().item())

    stride = max(int(round(1.0 / max(distill_prob, 1e-6))), 1)
    if not (compute_distill and (step_idx % stride == 0)):
        return (p_equal * flow_diag).mean(), diag_val

    # Off-diagonal self-distillation term at s < t via JVP
    logits = torch.randn_like(x[..., :2]) * lognorm_std + lognorm_mean
    s = torch.sigmoid(logits.min(dim=-1).values)[..., None]
    t2 = torch.sigmoid(logits.max(dim=-1).values)[..., None]
    x_s = s * x + (1.0 - s) * e
    vt, dvdt = torch.func.jvp(
        v_t,
        (s, t2, x_s),
        (torch.zeros_like(s), torch.ones_like(t2), torch.zeros_like(x_s)),
    )
    x_t2 = x_s + (t2 - s) * vt
    dxdt = vt + (t2 - s) * dvdt
    with torch.no_grad():
        u_tgt = v_t(t2, t2, x_t2)
    flow_distill = (dxdt - u_tgt).square().mean(dim=-1)

    distill_w = (1.0 - p_equal) / distill_prob
    loss = (p_equal * flow_diag + distill_w * flow_distill).mean()
    return loss, diag_val


def train_pocket_tts(
    data_dir: Path,
    out_path: Path,
    cfg: PocketTTSTrainConfig | None = None,
) -> Path:
    """Fine-tune Pocket TTS on a prepared dataset and write a merged ``.safetensors``."""
    require_pocket_tts_deps()
    import safetensors.torch
    import torch
    import torch.nn.functional as F
    from pocket_tts import TTSModel
    from pocket_tts.data.audio_utils import end_on_pause
    from pocket_tts.models.text_chunking import prepare_text_prompt

    cfg = cfg or PocketTTSTrainConfig()
    data_dir = Path(data_dir).expanduser().resolve()
    out_path = Path(out_path).expanduser().resolve()
    if out_path.suffix.lower() != ".safetensors":
        out_path.mkdir(parents=True, exist_ok=True)
        out_path = out_path / "voice_pocket.safetensors"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    jsonl = data_dir / "dataset.jsonl"
    if not jsonl.is_file():
        raise FileNotFoundError(f"dataset.jsonl not found in {data_dir} — run `prepare` first")

    rows = [
        json.loads(line)
        for line in jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) < 4:
        raise ValueError(f"Need at least 4 clips in {jsonl}, found {len(rows)}")

    ref_wav = data_dir / "ref.wav"
    if not ref_wav.is_file():
        first_audio = Path(rows[0]["audio"])
        ref_wav = first_audio if first_audio.is_absolute() else (data_dir / first_audio)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.monotonic()
    model = TTSModel.load_model(language=cfg.language).to(device)
    model.mimi.eval()
    for p in model.parameters():
        p.requires_grad = False
    base_keys = set(model.state_dict().keys())

    # Precompute Mimi latents and text tokens once
    fl = model.flow_lm
    with torch.no_grad():
        ref_arr, _ = _load_audio_mono(ref_wav, TARGET_SR)
        ref_t = end_on_pause(torch.from_numpy(ref_arr).float(), TARGET_SR)
        ref_latent = model.mimi.encode_to_latent(ref_t[None, None, :].to(device))[0].cpu()

        dataset: list[dict] = []
        for row in rows:
            ap = Path(row["audio"])
            if not ap.is_absolute():
                ap = data_dir / ap
            if not ap.is_file():
                continue
            wav_arr, _ = _load_audio_mono(ap, TARGET_SR)
            lat = model.mimi.encode_to_latent(
                torch.from_numpy(wav_arr).float()[None, None, :].to(device)
            )[0].cpu()
            if lat.shape[0] < 12 or lat.shape[0] > 250:
                continue
            text_prep, _ = prepare_text_prompt(
                row["text"],
                model.pad_with_spaces_for_short_inputs,
                model.remove_semicolons,
                model.append_terminal_punctuation,
                model.capitalize_first_letter,
                model.replace_characters,
            )
            toks = fl.conditioner.prepare(text_prep)[0].cpu()
            dataset.append({"lat": lat, "toks": toks})

    if len(dataset) < 4:
        raise ValueError(f"Only {len(dataset)} usable clips after Mimi encoding")

    rng = random.Random(cfg.seed)
    rng.shuffle(dataset)
    val_n = min(cfg.val_count, max(1, len(dataset) // 10))
    val_ds = dataset[:val_n]
    train_ds = dataset[val_n:]

    inject_lora(
        fl,
        r=cfg.lora_r,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
        include_flow_net=cfg.include_flow_net,
    )
    fl.speaker_proj_weight.requires_grad = True
    for p in fl.out_eos.parameters():
        p.requires_grad = True
    trainable = [p for p in fl.parameters() if p.requires_grad]

    batch_size = min(cfg.batch_size, len(train_ds))
    steps_per_epoch = max(1, len(train_ds) // batch_size)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = max(1, int(cfg.warmup_frac * total_steps))
    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg.lr_max,
        weight_decay=cfg.weight_decay,
        betas=(0.9, 0.98),
    )

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return cfg.lr_max * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return cfg.lr_min + 0.5 * (cfg.lr_max - cfg.lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def make_batch(items: list[dict], train_mode: bool):
        B = len(items)
        T_max = max(it["lat"].shape[0] for it in items) + 1
        C = items[0]["lat"].shape[1]
        latents = torch.zeros(B, T_max, C, dtype=torch.float32)
        mask = torch.zeros(B, T_max, dtype=torch.bool)
        toks = []
        v_list = []
        for b, it in enumerate(items):
            L = it["lat"].shape[0]
            latents[b, :L] = it["lat"]
            mask[b, :L] = True
            toks.append(it["toks"])
            if not train_mode or rng.random() < 0.5:
                v = ref_latent
            else:
                other = rng.choice(train_ds)["lat"]
                crop = min(other.shape[0], rng.randint(38, 88))
                start = rng.randint(0, max(0, other.shape[0] - crop))
                v = other[start : start + crop]
            v_list.append(v)
        Tv_max = max(v.shape[0] for v in v_list)
        v_lat = torch.zeros(B, Tv_max, C, dtype=torch.float32)
        num_v = torch.zeros(B, dtype=torch.long)
        for b, v in enumerate(v_list):
            v_lat[b, : v.shape[0]] = v
            num_v[b] = v.shape[0]
        return latents.to(device), mask.to(device), toks, v_lat.to(device), num_v.to(device)

    def forward_loss(batch, step_idx: int, train_mode: bool):
        latents, mask, toks, v_lat, num_v = batch
        norm_lat = (latents - fl.emb_mean) / fl.emb_std
        x, prefix_lengths = _build_sequences(
            fl,
            norm_lat,
            toks,
            v_lat,
            num_v,
            voice_dropout=cfg.voice_dropout if train_mode else 0.0,
        )
        out = fl.out_norm(fl.transformer(x, model_state=None))
        if fl.z_proj is not None:
            out = fl.z_proj(out)
        T = norm_lat.shape[1]
        idx = prefix_lengths[:, None] + torch.arange(T, device=device)[None, :]
        z = out.gather(1, idx[:, :, None].expand(-1, -1, out.shape[-1]))

        is_eos = ~mask
        is_eos[:, 0] = False
        eos_logits = fl.out_eos(z).squeeze(-1)
        shifted_mask = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
        eos_loss = is_eos * F.softplus(-eos_logits) + (~is_eos) * F.softplus(eos_logits)
        eos_loss = (eos_loss * shifted_mask).sum() / shifted_mask.sum().clamp(min=1)

        fbm = cfg.flow_batch_multiplier
        z_flat = z.unsqueeze(0).expand(fbm, -1, -1, -1).reshape(-1, z.shape[-1])
        tgt_flat = norm_lat.unsqueeze(0).expand(fbm, -1, -1, -1).reshape(-1, norm_lat.shape[-1])
        m_flat = mask.unsqueeze(0).expand(fbm, -1, -1).reshape(-1)
        flow_loss, diag_val = _lsd_loss(
            fl.flow_net,
            z_flat[m_flat],
            tgt_flat[m_flat],
            step_idx=step_idx,
            p_equal=cfg.p_equal,
            distill_prob=cfg.distill_prob,
            compute_distill=train_mode,
        )
        return flow_loss + cfg.eos_loss_weight * eos_loss, diag_val

    best_val = float("inf")
    best_sd = None
    global_step = 0

    for ep in range(1, cfg.epochs + 1):
        fl.train()
        model.mimi.eval()
        rng.shuffle(train_ds)
        tr_vals = []
        for bi in range(0, len(train_ds) - batch_size + 1, batch_size):
            lr = get_lr(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            batch = make_batch(train_ds[bi : bi + batch_size], train_mode=True)
            optimizer.zero_grad(set_to_none=True)
            loss, diag_val = forward_loss(batch, global_step, train_mode=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
            optimizer.step()
            tr_vals.append(diag_val)
            global_step += 1

        fl.eval()
        val_vals = []
        with torch.no_grad():
            for bi in range(0, len(val_ds), batch_size):
                vb = make_batch(val_ds[bi : bi + batch_size], train_mode=False)
                _, vd = forward_loss(vb, 1, train_mode=False)
                val_vals.append(vd)
        val_mean = float(np.mean(val_vals))
        log.info(
            "pocket_tts ep %d/%d: train_diag=%.4f val_diag=%.4f",
            ep,
            cfg.epochs,
            float(np.mean(tr_vals)) if tr_vals else 0.0,
            val_mean,
        )
        if val_mean < best_val:
            best_val = val_mean
            best_sd = merge_lora_to_state_dict(model, bfloat16=True)

    final_sd = best_sd if best_sd is not None else merge_lora_to_state_dict(model, bfloat16=True)
    if set(final_sd.keys()) != base_keys:
        raise RuntimeError("Merged Pocket TTS state_dict keys do not match base model")

    safetensors.torch.save_file(final_sd, str(out_path))
    _chmod_private(out_path)

    # Save a sibling ref WAV so PocketTTSEngine can auto-discover it
    sidecar_ref = out_path.with_name(f"{out_path.stem}_ref.wav")
    if ref_wav.resolve() != sidecar_ref.resolve():
        shutil.copy2(ref_wav, sidecar_ref)
        _chmod_private(sidecar_ref)

    meta_path = out_path.with_suffix(".json")
    meta = {
        "language": cfg.language,
        "clips": len(dataset),
        "best_val_diag": round(best_val, 5),
        "ref_wav": sidecar_ref.name,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "config": dataclasses.asdict(cfg),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _chmod_private(meta_path)
    return out_path


def speak_pocket_tts(
    model_path: Path | str,
    text: str,
    out_wav: Path,
    *,
    voice: str = "",
    language: str = DEFAULT_LANGUAGE,
    quantize: bool = False,
) -> Path:
    """Synthesize text to a 24 kHz WAV using PocketTTSEngine."""
    from voiceio.tts.pocket_engine import PocketTTSEngine

    engine = PocketTTSEngine(model=str(model_path), language=language, quantize=quantize)
    pcm16, sr = engine.synthesize(text, voice=voice, speed=1.0)
    out_wav = Path(out_wav).expanduser()
    _write_mono_wav(out_wav, pcm16, sr)
    return out_wav


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m voiceio.learn.pocket_tts",
        description="Fine-tune Kyutai Pocket TTS (109M) on any voice for local CPU TTS.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_prep = sub.add_parser("prepare", help="Prepare 24 kHz clips + dataset.jsonl + ref.wav")
    sp_prep.add_argument("--from-dir", type=Path, default=None, help="Folder of audio clips")
    sp_prep.add_argument("--out", type=Path, required=True, help="Output dataset directory")
    sp_prep.add_argument("--max-minutes", type=float, default=90.0)
    sp_prep.add_argument("--min-snr-db", type=float, default=25.0)
    sp_prep.add_argument("--whisper-model", default="base.en")

    sp_train = sub.add_parser("train", help="Fine-tune FlowLM LoRA and merge to .safetensors")
    sp_train.add_argument("--data", type=Path, required=True, help="Prepared dataset directory")
    sp_train.add_argument("--out", type=Path, required=True, help="Output .safetensors path")
    sp_train.add_argument("--language", default=DEFAULT_LANGUAGE)
    sp_train.add_argument("--epochs", type=int, default=20)
    sp_train.add_argument("--batch-size", type=int, default=16)
    sp_train.add_argument("--lr", type=float, default=1.5e-4)
    sp_train.add_argument("--lora-r", type=int, default=16)
    sp_train.add_argument("--lora-alpha", type=float, default=32.0)

    sp_speak = sub.add_parser("speak", help="Synthesize a WAV using a merged .safetensors")
    sp_speak.add_argument("--model", type=str, default="", help="Merged .safetensors (empty=stock)")
    sp_speak.add_argument("--voice", type=str, default="", help="Reference .wav or catalog voice")
    sp_speak.add_argument("--language", default=DEFAULT_LANGUAGE)
    sp_speak.add_argument("--quantize", action="store_true", help="Use dynamic int8 on CPU")
    sp_speak.add_argument("--text", required=True)
    sp_speak.add_argument("--out", type=Path, required=True)

    args = p.parse_args(argv)
    if args.cmd == "prepare":
        meta = prepare_dataset(
            args.out,
            from_dir=args.from_dir,
            max_minutes=args.max_minutes,
            min_snr_db=args.min_snr_db,
            whisper_model=args.whisper_model,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.cmd == "train":
        cfg = PocketTTSTrainConfig(
            language=args.language,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr_max=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
        )
        out = train_pocket_tts(args.data, args.out, cfg)
        print(f"Saved merged Pocket TTS weights: {out}")
        return 0

    if args.cmd == "speak":
        out = speak_pocket_tts(
            args.model,
            args.text,
            args.out,
            voice=args.voice,
            language=args.language,
            quantize=args.quantize,
        )
        print(f"Wrote {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
