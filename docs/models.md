# Choosing a model

```bash
voiceio models list
voiceio models bench                        # score on your held-out clips
voiceio models use cohere-transcribe-2.0-nano
voiceio models use auto                     # back to default
```

| Model | Runtime | License | Notes |
|---|---|---|---|
| `cohere-transcribe-2.0-nano` | `[cohere]` (`transformers`) | Apache-2.0 | **Default when `[cohere]` is installed.** 456M, 14 languages, `clean` disfluency mode, ~20× RT on CPU `bf16`, unbounded trie hotwords, LoRA fine-tuning |
| `parakeet-tdt-0.6b-v2` / `-v3` | `[sherpa]` (`sherpa-onnx>=2.0.2`) | CC-BY-4.0 | **Default with `[sherpa]`** (v2 English, v3 24 European languages). ~0.7s stop latency, unbounded proper-noun hotwords |
| `small` / `medium` / `large-v3-turbo` / `distil-large-v3` | `faster-whisper` | MIT | Universal fallback (~35 hotword token cap on Whisper) |
| `whispercpp:http://…` | `whisper.cpp` server | model-dependent | Experimental remote/GPU server |
| `cohere-transcribe-2.0-nano-onnx[-int8]` | `sherpa-onnx>=2.0.5` | Apache-2.0 | Experimental, no PyTorch, no hotword biasing |

## Notes

- **sherpa-onnx versions:** `>=2.0.2` includes the NeMo TDT `length_reward` + pre-tokenized BPE hotword fixes (`voiceio models sherpa`); `>=2.0.5` is required for ONNX Cohere Transcribe.
- **Hotwords:** Parakeet/Cohere bias proper nouns only (capitalized terms) to avoid false insertions. Audio decodes in <=30s quiet-spot chunks.
- **Fine-tunes:** `voiceio learn train` supports Whisper (`small`), Parakeet-TDT (CUDA/MPS via `[learn] python` with NeMo), and Cohere 2.0 Nano (CPU/MPS/CUDA/Colab PEFT LoRA). An explicit `[model] name` always overrides the default.
- **Licenses:** voiceio ships no weights; downloaded models and fine-tunes inherit their base model's license.
