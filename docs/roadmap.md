# Roadmap

Active engineering priorities for `voiceio`, grounded in held-out measurements rather than leaderboard claims.

## 1. Cohere Transcribe 2.0 Nano (`cohere-transcribe-2.0-nano`)

Evaluated on the maintainer's `v0007` held-out dataset (84 clips, 80.8 min, 12,582 ref words, 68 vocab terms, Ryzen 9 7940HS CPU, 2026-12-07):

| Model | Fine-tuned | Hotwords | WER ↓ | Vocab Recall ↑ | CPU Speed ↑ | ~18s Clip |
|---|---|---|---:|---:|---:|---:|
| `cohere-transcribe-2.0-nano` (`clean`, fp32) | No | None | **5.90%** | 73.5% (50/68) | 11.6× RT | 2.43 s |
| `cohere-transcribe-2.0-nano` + `v0008` GPU LoRA + trie hotwords (`bf16`) | **LoRA r=64 (GPU)** | **Unbounded proper nouns** | **4.83%** (`608/12582`) | **92.6%** (`63/68`) | **~20× RT** | **~1.1 s** |
| `cohere-transcribe-2.0-nano` + `v0008` GPU LoRA (`r=64`, `alpha=80`, `bf16`) | **LoRA r=64 (GPU)** | None | **4.62%** (`581/12582`) | 88.2% (`60/68`) | **22.0× RT** | **1.08 s** |
| `cohere-transcribe-2.0-nano` (`clean` + trie hotwords, CPU `bf16`) | No | **Unbounded proper nouns** | **5.91%** (`743/12582`) | **79.4%** (`54/68`) | **~20× RT** | **~1.1 s** |
| `cohere-transcribe-2.0-nano` (`clean`, CPU `bf16`) | No | None | 5.90% | 73.5% (50/68) | 22.4× RT | ~1.1 s |
| `cohere-transcribe-2.0-nano` + 4.8-min CPU LoRA (`r=32`, 273 clips, `bf16`) | LoRA r=32 (CPU) | None | 5.87% | 82.4% (56/68) | 20.3× RT | 1.22 s |
| `cohere-transcribe-2.0-nano` (`clean`, dynamic int8) | No | None | 7.44% *(+1.54 pts)* | 69.1% (47/68) | 27.1× RT | 0.87 s |
| `parakeet-tdt-0.6b-v2` (sherpa-onnx int8) | No | 349 proper nouns | 6.71% | 77.9% (53/68) | 7.7–12× RT | ~1.4 s |
| `parakeet-tdt-0.6b-v2-lora64` *(current best)* | LoRA r=64 | 349 proper nouns | 6.00% | **95.6%** (65/68) | 13.8× RT | ~1.4 s |

Apache 2.0, 455.9M parameters, 14 languages, built-in `clean` (disfluency-free) and `verbatim` modes, FastConformer encoder + GQA Transformer decoder.

> **Quantization finding (2026-12-07):** Full dynamic `int8` loses +1.54 WER points (`5.90% → 7.44%`) because quantizing the FastConformer encoder degrades acoustic precision (verified by decoder-only `int8` holding lossless WER). Native CPU `bfloat16` (AVX-512 BF16) gives **22.4× RT** with **0.08 s** load time, half the RAM, and zero WER loss — so `voiceio` defaults to CPU `bfloat16` when supported.

### Staged Rollout

1. **Stage 1 — Verify `int8` WER & personal LoRA fine-tune (in progress)**
   - Run full 84-clip `v0007` WER check on dynamic `int8` (`torch.ao.quantization`) to confirm `31.5× RT` preserves the `5.90%` WER.
   - LoRA fine-tune `cohere-transcribe-2.0-nano` on the `voiceio learn` dataset and evaluate against `parakeet-tdt-0.6b-v2-lora64` (target: `<5.5%` WER and `≥95%` vocab recall).
2. **Stage 2 — Opt-in `voiceio` decoder + `voiceio learn` support**
   - Add `voiceio/core/decoders/cohere.py` (with `clean`/`verbatim` mode, dynamic `int8` on CPU, <=30s quiet-spot chunking, and catalog registration under `cohere-transcribe-2.0-nano`).
   - Add `.[cohere]` optional extra once `transformers` cuts a PyPI release containing `cohere_asr_v2`.
   - Wire `voiceio learn train --base cohere-transcribe-2.0-nano` (HuggingFace `transformers` + PEFT LoRA).
3. **Stage 3 — Gates to become universal default**
   - **Lean runtime — shipped via `sherpa-onnx` (opt-in, waiting on its next release):** `cohere-transcribe-2.0-nano-onnx` (fp32 export, 643 MB download) and `cohere-transcribe-2.0-nano-onnx-int8` (516 MB) run on `sherpa-onnx`'s `from_cohere_transcribe`: no PyTorch, `clean` mode, `[model] language` or `auto`. Upstream support landed after 2.0.4 (k2-fsa/sherpa-onnx#4481, #4493, #4535); 2.0.4 returns empty text, so voiceio requires `sherpa-onnx>=2.0.5`. sherpa's Cohere path takes no hotwords, so this runtime has no vocabulary biasing. Smoke-tested on the export's public sample WAVs with a source build of sherpa-onnx master (2026-12-19, 28 FLEURS-style clips in all 14 languages, 488 s of audio, through voiceio's own `build_decoder`; on the shared ax41 server, SCHED_IDLE under a load average of ~22 on 12 threads, so speeds are a floor, not a laptop figure): fp32 loads in 8.5 s and ran at 2.8-3.8× RT, int8 loads in 4.7 s and ran at 4.2× RT; `auto` picked the right language on all 28; int8 visibly garbled Chinese (stray brackets, a wrong character) where fp32 was clean. **Still to do:** WER and vocab recall of both exports on the `v0007` held-out set (on the laptop; that data never leaves it), to decide whether the fp32 export (the lossless choice) or int8 (likely the +1.5-pt WER loss measured for torch dynamic int8) should be recommended, and whether either should become a default.
   - **Zero-shot hotwords:** Lightweight trie/logit hotword biasing during decoding so new users get `≥80%` proper-noun recall out of the box without fine-tuning.

## 2. Personal TTS & Learning Loop

- `voiceio learn tts` (Pocket TTS 109M CPU voice cloning + Qwen3-TTS export) — shipped in `v1.20.0`.
- Unified multi-backend `voiceio learn` (Whisper, Parakeet-TDT, and Cohere Transcribe 2.0 Nano).

## 3. Updates & Distribution

- Manual `voiceio upgrade [--run]` detects `pipx`, `uv tool`, `pip`, Nix, AUR, `.deb`, `.rpm`, and source installs — shipped.
- One-line install `curl -fsSL https://voiceio.dev/install.sh | sh` (.deb / .rpm / AUR / uv / pipx) — shipped in `v1.24.9`.
- Explicit version check: `voiceio upgrade --check` and `voiceio doctor --check-update` ask PyPI once, only when you pass the flag; no background checks or auto-updates — shipped.
