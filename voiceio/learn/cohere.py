"""Fine-tune Cohere Transcribe 2.0 Nano on the user's own speech (PEFT LoRA).

Standalone (no voiceio imports) so it runs identically on a laptop CPU, a local
GPU, or a remote GPU box:

    python3 voiceio/learn/cohere.py train --dataset <dataset_dir> --out <run_dir>

On CPU, `decoder_only` defaults to True: the FastConformer encoder is frozen,
its hidden states are computed once in bfloat16 and cached in memory (~2-3 min
for ~1,500 clips on a modern laptop CPU), and every epoch trains only the GQA
decoder LoRA — where personal vocabulary spelling and proper nouns live. On GPU,
full encoder+decoder LoRA runs by default.

Saves a compact PEFT LoRA adapter (~15-25 MB) under `<run_dir>/cohere/` plus
`train.json` metadata. `voiceio`'s `CohereDecoder` (`cohere:<run_dir>/cohere`)
merges the adapter into the locally cached base weights on load, so fine-tuned
models run at full CPU bfloat16 speed (~22x RT) with zero LoRA overhead.

A fine-tuned Cohere Transcribe 2.0 model inherits its Apache-2.0 base license.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import random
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

LORA_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)
DECODER_TARGET_REGEX = r".*model\.decoder\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


@dataclass
class CohereTrainConfig:
    base: str = "cohere-transcribe-2.0-nano"
    epochs: int = 4
    lr: float = 2e-4
    weight_decay: float = 1e-2
    batch_size: int = 4
    grad_accum: int = 4
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    warmup_frac: float = 0.1
    max_grad_norm: float = 1.0
    language: str = "en"
    transcript_mode: str = "clean"
    decoder_only: bool | None = None  # None -> True on CPU, False on CUDA
    threads: int = 0                  # 0 -> half logical CPUs (capped at 8)
    min_secs: float = 0.4
    max_secs: float = 28.0
    seed: int = 0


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


def load_wav_16k(path: Path) -> np.ndarray:
    """Read a 16 kHz mono WAV into float32 [-1, 1] without soundfile/torchaudio."""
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
        fp = Path(row["file_name"])
        if not fp.is_absolute():
            fp = dataset_dir / fp
        if not fp.is_file():
            continue
        rows.append({"file_name": str(fp), "text": text})
    return rows


def _cpu_bf16_ok(torch) -> bool:
    cpu_mod = getattr(torch, "cpu", None)
    fn = getattr(cpu_mod, "_is_avx512_bf16_supported", None)
    return bool(callable(fn) and fn())


def _collate_full(items: list[dict], processor, cfg: CohereTrainConfig):
    import torch

    feats_list, mask_list, dec_list, lbl_list = [], [], [], []
    eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id

    for it in items:
        inp = processor.apply_transcription_request(
            it["wav"],
            language=cfg.language,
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
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    t0 = time.monotonic()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        threads = cfg.threads or max(1, min(8, (os.cpu_count() or 4) // 2 or 1))
        torch.set_num_threads(threads)
    use_bf16 = (
        (device == "cuda" and torch.cuda.is_bf16_supported())
        or (device == "cpu" and _cpu_bf16_ok(torch))
    )
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    decoder_only = (device == "cpu") if cfg.decoder_only is None else cfg.decoder_only

    base_id = resolve_base_id(cfg.base)
    rows = read_dataset_rows(dataset_dir, "train")
    samples: list[dict] = []
    skipped = 0
    for r in rows:
        wav = load_wav_16k(Path(r["file_name"]))
        dur = wav.size / SAMPLE_RATE
        if dur < cfg.min_secs or dur > cfg.max_secs:
            skipped += 1
            continue
        samples.append({"wav": wav, "text": r["text"], "dur": dur})
    if not samples:
        raise RuntimeError(f"no training clips in [{cfg.min_secs}s, {cfg.max_secs}s] under {dataset_dir}")

    total_audio_secs = sum(s["dur"] for s in samples)
    print(
        f"[cohere-learn] {len(samples)} clips ({total_audio_secs/60:.1f} min, skipped={skipped}), "
        f"base={base_id}, device={device}, dtype={dtype}, decoder_only={decoder_only}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(base_id)
    base_model = AutoModelForSpeechSeq2Seq.from_pretrained(base_id, dtype=dtype)
    base_model.to(device)

    cached: list[dict] | None = None
    if decoder_only:
        t_enc = time.monotonic()
        base_model.eval()
        eos_id = processor.tokenizer.eos_token_id
        cached = []
        with torch.no_grad():
            for idx, s in enumerate(samples, 1):
                inp = processor.apply_transcription_request(
                    s["wav"],
                    language=cfg.language,
                    transcript_mode=cfg.transcript_mode,
                )
                tgt = processor.tokenizer.encode(s["text"], add_special_tokens=False)
                if not tgt:
                    continue
                feat = inp["input_features"][:1].to(device=device, dtype=dtype)
                amask = inp["attention_mask"][:1].to(device=device)
                enc = base_model.model.encoder(input_features=feat, attention_mask=amask)
                prompt = inp["decoder_input_ids"][0].tolist()
                cached.append({
                    "enc_h": enc.last_hidden_state[0].detach().cpu(),
                    "amask": amask[0].detach().cpu(),
                    "dec_in": prompt + tgt,
                    "labels": [-100] * (len(prompt) - 1) + tgt + [eos_id],
                })
                if idx % 200 == 0 or idx == len(samples):
                    print(
                        f"[cohere-learn] encoded {idx}/{len(samples)} ({time.monotonic()-t_enc:.1f}s)",
                        flush=True,
                    )
        # Drop raw waveforms from RAM now that encoder hidden states are cached.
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

    # Trainable LoRA weights in float32 for stable AdamW updates on CPU/GPU.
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
    pad_id = processor.tokenizer.pad_token_id

    global_step = 0
    last_loss = 0.0
    model.train()
    for epoch in range(1, cfg.epochs + 1):
        order = list(range(n_items))
        random.shuffle(order)
        ep_loss = 0.0
        ep_batches = 0
        optimizer.zero_grad(set_to_none=True)
        for bi, start in enumerate(range(0, len(order), cfg.batch_size), 1):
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
                batch = _collate_full([samples[i] for i in idxs], processor, cfg)
                if batch is None:
                    continue
                batch = {
                    k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device))
                    for k, v in batch.items()
                }
            out = model(**batch)
            loss = out.loss / cfg.grad_accum
            loss.backward()
            ep_loss += float(out.loss.detach())
            ep_batches += 1

            is_last = (start + cfg.batch_size) >= len(order)
            if bi % cfg.grad_accum == 0 or is_last:
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    cfg.max_grad_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        last_loss = ep_loss / max(1, ep_batches)
        print(
            f"[cohere-learn] epoch {epoch}/{cfg.epochs}  loss={last_loss:.4f}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}  elapsed={time.monotonic()-t0:.0f}s",
            flush=True,
        )

    adapter_dir = out_dir / "cohere"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    meta = {
        "base": cfg.base,
        "base_id": base_id,
        "family": "cohere",
        "decoder_only": decoder_only,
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
        "train_secs": round(time.monotonic() - t0, 1),
        "config": dataclasses.asdict(cfg),
    }
    (out_dir / "train.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[cohere-learn] Saved LoRA adapter to {adapter_dir} ({meta['train_secs']}s)", flush=True)
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fine-tune Cohere Transcribe 2.0 (PEFT LoRA)")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="Run LoRA fine-tuning on an exported voiceio dataset")
    t.add_argument("--dataset", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--base", default="cohere-transcribe-2.0-nano")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--grad-accum", type=int, default=4)
    t.add_argument("--lora-r", type=int, default=32)
    t.add_argument("--lora-alpha", type=int, default=64)
    t.add_argument("--language", default="en")
    t.add_argument("--transcript-mode", default="clean", choices=("clean", "verbatim"))
    t.add_argument("--full", action="store_true", help="Train encoder+decoder LoRA even on CPU")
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
            seed=args.seed,
        )
        train(args.dataset, args.out, cfg)


if __name__ == "__main__":
    main()
