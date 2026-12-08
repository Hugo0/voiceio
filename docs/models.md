# Choosing a model

```bash
voiceio models list                         # known models, your fine-tunes, the active one and the default
voiceio models bench                        # score candidates on your held-out clips (after `voiceio learn build`)
voiceio models use parakeet-tdt-0.6b-v2     # switch (downloads it); `use auto` goes back to the default
voiceio models sherpa                       # install/upgrade sherpa-onnx to 2.0.2+ (= pip install -U 'sherpa-onnx>=2.0.2')
```

| Model | Runtime | License | Notes |
|---|---|---|---|
| `parakeet-tdt-0.6b-v2` | sherpa-onnx | CC-BY-4.0 | **Default** where it can be biased (see below). English. On the maintainer's dictations the wait after you stop talking is 0.7 s vs 4.4 s for Whisper, every proper noun of your vocabulary as a hotword |
| `parakeet-tdt-0.6b-v3` | sherpa-onnx | CC-BY-4.0 | **Default** for the other 24 European languages it covers (es, de, fr, it, pt, nl, pl, ru, uk…), when it can be biased. Detects the spoken language itself |
| `small` | faster-whisper | MIT | Default otherwise. About 5× realtime on a laptop CPU; ~35 vocabulary terms at most. What `voiceio learn` fine-tunes |
| `medium` | faster-whisper | MIT | Better on names, about 2.5× slower |
| `large-v3-turbo` | faster-whisper | MIT | Best Whisper for dictation; wants a GPU. Also the default `learn` teacher |
| `distil-large-v3` | faster-whisper | MIT | English only |
| `whispercpp:http://…` | whisper.cpp server | depends on the model | Experimental. E.g. a Vulkan build on an AMD iGPU |
| `cohere-transcribe-2.0-nano` | cohere (`transformers`) | Apache-2.0 | Experimental. 456M, 14 languages, built-in disfluency removal (`clean`), ~22× RT on CPU in native `bfloat16`; supports `voiceio learn` LoRA fine-tuning |

Pick on your own audio, not leaderboards: for dictation full of names, how well a model can be *biased* matters more than its benchmark WER.

## Parakeet and sherpa-onnx

Parakeet's vocabulary biasing (hotwords, with no size limit) needs
`modified_beam_search`, which drops speech on NeMo TDT models in sherpa-onnx
releases before 2.0.2. sherpa-onnx 2.0.2 (November 2026) ships the fix
(`length_reward`, k2-fsa/sherpa-onnx#4084) and pre-tokenized hotwords (#4088:
sherpa's own hotword tokenization splits most proper nouns differently from
the model, so they would never match). `pip install 'python-voiceio[sherpa]'`
requires 2.0.2+, so with it `[model] name` left unset or `"auto"` means
Parakeet. With an older sherpa-onnx the default stays `small`, and an
explicitly chosen Parakeet decodes greedily with no biasing (`voiceio doctor`
says so); `pip install -U 'sherpa-onnx>=2.0.2'` (or `voiceio models sherpa`)
fixes it.

Before 2.0.2, voiceio shipped its own build with both fixes, from
`Hugo0/sherpa-onnx@voiceio-patched` (Linux x86_64, Python 3.10–3.13, verified
against its SHA256SUMS); `voiceio models sherpa --patched` still installs it,
and voiceio still recognises it.

Only proper nouns (terms with a capital letter) become Parakeet hotwords:
biasing toward lowercase jargon made the model insert those words where they
weren't said. Parakeet writes cased, punctuated text and spells numbers out;
voiceio's number conversion and cleanup handle that as for Whisper. Audio is
decoded in pieces of at most 30 s, cut at quiet spots.

The model comes from the sherpa-onnx GitHub release (checked against a
pinned sha256) into `~/.cache/voiceio/models/`, never from Hugging Face.

**Fine-tunes.** `voiceio learn` fine-tunes Whisper (`--base small`, CPU or GPU), Parakeet-TDT (`--base parakeet-tdt-0.6b-v2`, CUDA/Apple GPU via NeMo → quantized `sherpa-onnx` int8 with preserved `#4088` BPE hotwords), and Cohere Transcribe 2.0 Nano (`--base cohere-transcribe-2.0-nano`, PEFT LoRA — decoder-only with cached encoder states on CPU or an Apple GPU, full encoder+decoder on CUDA or with `--full`). While Parakeet is the decoder on a CPU-only laptop, `voiceio learn maintain` keeps labeling your clips (trimming silent stop-tails so the teacher doesn't hallucinate); export and train Parakeet on a GPU box with `voiceio learn train --base parakeet-tdt-0.6b-v2 --remote`, then benchmark with `voiceio learn eval --model sherpa:<run>/sherpa` and switch with `voiceio learn promote <run>`. An explicit `[model] name`, such as a promoted fine-tune, always wins over the default.

**Licenses.** voiceio ships no model weights. Each model is downloaded from its own source on first use, under its own license. The Whisper models are MIT; Parakeet is CC-BY-4.0 (NVIDIA); Cohere Transcribe 2.0 Nano is Apache-2.0; Qwen3-TTS (the optional personal TTS fine-tuning target exported by `voiceio learn tts`) is Apache-2.0. A fine-tune you make with `voiceio learn` inherits the license of the base model it was trained from.
