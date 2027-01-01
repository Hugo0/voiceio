# Choosing a model

```bash
voiceio models list                         # every model, * = the one in your config
voiceio models bench                        # score on your held-out clips
voiceio models use cohere-transcribe-2.0-nano
voiceio models use auto                     # back to default
voiceio service restart                     # load the model you chose
```

| Model | Runtime | License | Notes |
|---|---|---|---|
| `cohere-transcribe-2.0-nano` | `[cohere]` (`transformers`) | Apache-2.0 | **Default when `[cohere]` is installed**, for its 14 languages and `auto`. 456M, `clean` disfluency mode, ~20× RT on CPU `bf16`, unbounded trie hotwords, LoRA fine-tuning |
| `parakeet-tdt-0.6b-v2` / `-ultra` / `-v3` | `[sherpa]` (`sherpa-onnx>=2.0.2`) | CC-BY-4.0 | **Default with `[sherpa]`** (v2 for English, Ultra for 24 more European languages; if you already have v3, it stays until you download Ultra). last word about a second after you stop (median 0.9 to 1.2 s on 4 CPUs), unbounded proper-noun hotwords |
| `small` / `medium` / `large-v3-turbo` / `distil-large-v3` | `faster-whisper` | MIT | Universal fallback (~35 hotword token cap on Whisper). `distil-large-v3` understands only English |
| `whispercpp:http://…` | `whisper.cpp` server | model-dependent | Experimental, for a GPU server. Your audio goes to that address |
| `cohere-transcribe-2.0-nano-onnx[-int8]` | `sherpa-onnx>=2.0.5` | Apache-2.0 | Experimental, no PyTorch, no hotword biasing |

## Notes

- **sherpa-onnx versions:** `>=2.0.2` includes the NeMo TDT `length_reward` + pre-tokenized BPE hotword fixes (`voiceio models sherpa`); `>=2.0.5` is required for ONNX Cohere Transcribe.
- **Hotwords:** Parakeet/Cohere bias proper nouns only (capitalized terms) to avoid false insertions. Audio decodes in <=30s quiet-spot chunks.
- **Parakeet Ultra** is NVIDIA's v3 trained further by [Moondream](https://huggingface.co/moondream/parakeet-ultra). On 2,400 FLEURS clips in 24 European languages it got 11.4 % of the words wrong, v3 13.4 %, at the same speed. In clearly read English v2 is level with Ultra; in conversations with many accents Ultra is ahead (12.9 % of the words wrong, v2 14.9 %, [scripts/bench/edacc.py](../scripts/bench/edacc.py)). v2 stays the English default because of names: with a word list it got 86 % of 596 spoken names and terms right, Ultra 76 % (`scripts/bench/suite.py run --suite names`). If names matter less to you: `voiceio models use parakeet-tdt-0.6b-ultra`. Training on your voice starts from v3 (`voiceio learn train --base parakeet-tdt-0.6b-v3`): Ultra has no NeMo checkpoint.
- **Fine-tunes:** `voiceio learn train` supports Whisper (`small`), Parakeet-TDT (CUDA/MPS via `[learn] python` with NeMo), and Cohere 2.0 Nano (CPU/MPS/CUDA/Colab PEFT LoRA). An explicit `[model] name` always overrides the default.
- **Licenses:** voiceio ships only the small Silero voice detector (MIT); downloaded models and fine-tunes inherit their base model's license.
