# Learning your voice

Three layers for fixing proper nouns and jargon:

1. **Vocabulary** (`~/.config/voiceio/vocabulary.txt`, `voiceio vocab`): passed as hotwords (unbounded on Cohere/Parakeet; ~35-term token cap on Whisper). What still comes out one or two letters off a listed term, and is no word of the language, is then written as listed ("Quilhaven" → "Quillhaven"; `[output] vocabulary_spelling`, off when the language is `auto`).
2. **Corrections** (`voiceio corrections add WRONG RIGHT`, `voiceio vocab suggest`, `voiceio corrections audit`). The way to get a term that is not said as it is written: `voiceio corrections add "cube control" kubectl`.
3. **Fine-tuning** (`voiceio learn`): trains a personal LoRA on your retained audio and tells you when it does at least as well as your current model on held-out clips; you promote it with one command, or automatically with `--auto-promote`.

```bash
voiceio learn import DIR --source phone   # optional external clips
voiceio learn label                       # teacher model (large-v3-turbo) transcribes clips
voiceio learn review [--test|--web]       # verify/fix disputed words
voiceio learn augment                     # synthetic TTS examples of rare terms
voiceio learn build                       # freeze versioned train/dev/test dataset
voiceio learn eval [--streaming|--pipeline]
voiceio learn train --base cohere-transcribe-2.0-nano   # add --colab or --remote to train elsewhere
voiceio learn promote <run>               # voiceio learn rollback undoes it
voiceio learn maintain                    # label new clips, retrain once >= min_new (50)
voiceio learn schedule on [--at 02:00 --every day] [--auto-promote]
voiceio learn stop | status | report [--json]
voiceio learn tts                         # export clean clips for personal TTS voice
```

## Scheduling & safety

- Runs only when idle (`[learn] away_minutes = 10` or locked screen), on mains power, and low CPU load (`max_load = 0.25`). Pauses within ~2s on input or battery; checkpoints resume cleanly.
- Linux runs in an idle-priority systemd cgroup (`CPUSchedulingPolicy=idle`, `MemoryHigh=25%`); macOS uses `org.voiceio.learn` launchd at nice 19 + `caffeinate -i`.
- Logs: `journalctl --user -u voiceio-learn` (macOS: `~/.local/state/voiceio/learn.log`).
- `voiceio learn report` emits counts/WER only — never transcripts, vocabulary, or paths.
- Sync promoted models to a phone server with `[learn] on_promote = "scripts/push_model.sh HOST"`.
