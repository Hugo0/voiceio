# Learning your voice

Three layers for fixing proper nouns and jargon:

1. **Vocabulary** (`~/.config/voiceio/vocabulary.txt`, `voiceio vocab`): passed as hotwords (Cohere and Parakeet: any number, of terms with a capital letter; Whisper: about 35, those you use most). What still comes out one letter off a listed term (two in words of seven letters or more), and is no word of the language, is then written as listed ("Quilhaven" → "Quillhaven"; `[output] vocabulary_spelling`, off when the language is `auto`).
2. **Corrections** (`voiceio corrections add WRONG RIGHT`, `voiceio vocab suggest`, `voiceio corrections audit`). The way to get a term that is not said as it is written: `voiceio corrections add "cube control" kubectl`.
3. **Fine-tuning** (`voiceio learn`): trains a personal LoRA on your retained audio and compares it with your current model on clips it never trained on; you promote it with one command, or automatically with `--auto-promote`, which switches only when the new model clearly wins on at least 30 test clips. A test counts only once its texts are checked (by you, or because two models heard the same words): voiceio tells you which are left. After a `rollback` it asks again.

```bash
voiceio learn import DIR --source phone   # optional external clips
voiceio learn label                       # teacher model (large-v3-turbo) transcribes clips
voiceio learn review [--web] [--test]     # correct the texts: it learns from these; --test: the ones it is judged by
voiceio learn augment                     # synthetic TTS examples of rare terms
voiceio learn build [--reviewed-only]     # freeze versioned train/dev/test dataset; for Cohere, only from checked texts
voiceio learn train --base cohere-transcribe-2.0-nano   # add --colab or --remote to train elsewhere
voiceio learn eval [--streaming|--pipeline]   # your current model; --model PATH for the new one
voiceio learn promote <run>               # voiceio learn rollback undoes it
voiceio service restart                   # after either: the new model is loaded at the start
voiceio learn maintain                    # label new clips, retrain once enough are new (see below)
voiceio learn schedule on [--at 02:00 --every day] [--auto-promote]
voiceio learn stop | status | report [--json]
voiceio learn tts                         # export clean clips for personal TTS voice
```

## What it learns from

- **Cohere** learns only from texts you corrected or confirmed. `voiceio learn maintain` starts once 25 recordings are checked (`[learn] min_new`, if that is lower), and again with every 25 more. The labeling model makes more mistakes than Cohere itself, so its texts are a draft for you to correct, not something to learn from. What to expect: it comes to write the way you correct it. On 12 public speakers, 25 to 50 corrected recordings did not make it hear better. For names and jargon, use the word list and corrections above. About one recording in ten is kept for the test and never trained on; it waits until there are five of those, too.
- **Whisper and Parakeet** learn from the labeling model's texts and your corrections, once `[learn] min_new` (50) recordings are new. What to expect with Whisper small: on the same 12 speakers, 120 recordings took it from 21.9 % to 20.6 % of the words wrong. It left fewer words out, and mistook slightly more for others. A better model gains far more: large-v3-turbo itself got 18.6 % wrong there, Parakeet 13 to 15 % ([scripts/bench/edacc.py](../scripts/bench/edacc.py)). Parakeet's training is not tested this way yet.

So setup doesn't offer weekly training. It is there if you want it: `voiceio learn schedule on`.

## Scheduling & safety

- Runs only when idle (`[learn] away_minutes = 10` or locked screen), on mains power, and low CPU load (`max_load = 0.25`). Stops within ~2 s when you're back, start dictating or unplug. Labels and training carry on where they were the next time you're away: at most a few minutes of work are done twice.
- Needs room: it doesn't start when training would leave less than `[data] min_free_gb` (5 GB) free. Afterwards it deletes its working copies and keeps its last 3 models, plus every model you have used.
- Your recordings are only ever deleted by the size limit you set (`max_audio_mb`), oldest first, not because the disk is full. To delete them all: `rm -r ~/.local/state/voiceio/recordings`; to stop keeping new ones, from the next dictation: `voiceio config set data.retain_audio false`. Datasets and exports made from them are in `~/.local/share/voiceio/learn/`, and so is what a stopped training carries on from: with one you started yourself it stays, in the `resume` folder of its model, until you finish that training or delete the folder.
- Linux runs in an idle-priority systemd cgroup (`CPUSchedulingPolicy=idle`, `MemoryHigh=25%`); macOS uses `org.voiceio.learn` launchd at nice 19 + `caffeinate -i`.
- Logs: `journalctl --user -u voiceio-learn` (macOS: `~/.local/state/voiceio/learn.log`).
- `voiceio learn report` emits counts/WER only — never transcripts, vocabulary, or paths.
- Sync promoted models to a phone server with `[learn] on_promote = "/path/to/voiceio/scripts/push_model.sh HOST"` (the full path; the script is in the source checkout), then point the server at the model and restart it.
