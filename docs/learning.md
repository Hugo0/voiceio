# Learning your voice

Most dictation errors are proper nouns and jargon: `PostgreSQL` heard as `post grass`, a colleague's name spelled three ways. There are three tools for that, from cheapest to most powerful.

**1. Vocabulary.** Put your names and terms in `~/.config/voiceio/vocabulary.txt` (or use `voiceio vocab`). They are passed to Whisper as *hotwords* on every decode, ranked by how often you use them. One honest limit: Whisper's hotword channel is capped at 223 tokens, and a proper noun costs 5 to 7 tokens, so only about **35 terms** steer each decode. The rest are kept and ranked, but they do nothing until they rank high enough. This ceiling comes from Whisper, not from voiceio. With Parakeet as the decoder (`voiceio models use parakeet-tdt-0.6b-v2`) there is no cap: every proper noun in your vocabulary is a hotword. [CONTRIBUTING.md](../CONTRIBUTING.md#model-choice-parakeet-where-it-can-be-biased-whisper-otherwise) has the measurements.

**2. Corrections.** Find/replace rules for what still comes out wrong (`voiceio corrections add WRONG RIGHT`, or say "correct that" right after a mistake and review with `voiceio corrections flagged`). `voiceio vocab suggest` lists unusual words from your history — offline — so you can add the real names to your vocabulary and turn the mishearings into corrections.

**3. Fine-tuning with `voiceio learn`.** This is how you get past the 35-term ceiling: teach the model your vocabulary directly, from your own retained audio.

```bash
voiceio learn import DIR --source phone   # optional: add your own recordings from elsewhere
voiceio learn label      # a stronger teacher model (large-v3-turbo) transcribes your clips
voiceio learn review     # fix the teacher where it matters: your names and terms
voiceio learn review --test   # verify the held-out clips, so eval scores against the truth: it asks only
                              #   where the teacher and your live decode disagree, quickest clips first
voiceio learn review --web    # the same in your browser (local only): plays just the audio around each
                              #   disputed word, with one-key fixes
voiceio learn augment    # synthesize extra examples of rare terms with local TTS
voiceio learn build      # freeze a versioned train/dev/test dataset (the test split never trains)
voiceio learn eval       # score the current model on your held-out clips: WER and term recall
                         #   --streaming replays them through live dictation and times stop→text
voiceio learn train      # LoRA fine-tune (Whisper on CPU/GPU, or Parakeet-TDT on GPU via --base parakeet-tdt-0.6b-v2)
voiceio learn tts        # export your cleanest desktop recordings to fine-tune a personal Qwen3-TTS voice
voiceio learn promote <run>   # dictate with the fine-tune; `voiceio learn rollback` undoes it
voiceio learn maintain   # later: label what's new, and once 50+ clips piled up ([learn] min_new), retrain and compare
voiceio learn schedule on   # …or let it run `maintain` on a schedule, and notify you when a model wins
                            #   --at 02:00 --every day: when (default weekly, Sundays at 03:30)
                            #   --auto-promote: switch to a winner by itself; `learn rollback` undoes it
voiceio learn stop          # stop a run in progress (it goes again next time)
voiceio learn report        # numbers only, last 7 days: dictations, WER of the active model, errors, runs (--json)
```

Scheduled runs never compete with you: they work only while you're away from the computer. A run starts once there has been no keyboard or mouse input for `[learn] away_minutes` (10), or the screen is locked, on mains power, with the 1-minute load per CPU at most `[learn] max_load` (0.25). While it works it checks every two seconds, and the moment you touch the keyboard or mouse (or unplug the charger) it stops, within about two seconds. It carries on where it was the next time you're away. Labels are saved per clip, training checkpoints about once a minute and keeps the encoder outputs it computed on disk, and finished evals are reused, so an interruption costs at most a minute of work. Each wait lasts at most `wait_hours` (3); after that the next scheduled run takes over, so a laptop that was off at 03:30 catches up during the day only while you're away, or else the next night. When a run starts you get a notification with **Stop for now** and **Weekly instead** (on macOS a plain notification: `voiceio learn stop` stops the run).

How "away" is read, best source first: GNOME's idle monitor (`org.gnome.Mutter.IdleMonitor`, the time since your last input) or KDE's (`org.freedesktop.ScreenSaver`), a locked or blanked screen, and logind's idle hint on other desktops. An app that keeps the session awake, such as a video or a call, counts as you being there. On macOS: the time since your last keyboard, mouse or trackpad input (`HIDIdleTime` from `ioreg`) and a locked screen (Quartz), with `pmset` for mains power; none of these needs a permission. macOS has no signal that tells a video from a keep-awake tool such as Amphetamine, so there a video counts as away once the idle time passes. When none of these can be read, the computer counts as in use and nothing runs. `journalctl --user -u voiceio-learn` (on macOS, `~/.local/state/voiceio/learn.log`) shows what it waited for and when it paused.

What a scheduled run trains comes from `[learn]` too: `base` (default `small`; any Whisper size, `.en` included, or a Hugging Face checkpoint), `teacher` (default `large-v3-turbo`), `epochs` (4) and `min_new` (50); `maintain`'s flags override them. To fine-tune the English-only medium model: `voiceio config set learn.base medium.en` (on CPU, medium trains and dictates roughly three times slower than small). While Parakeet dictates, `maintain` retrains that Parakeet model instead, on a CUDA or Apple GPU (on an M4 Pro, about 15 minutes per hour of audio for 8 epochs). Its training packages (torch, `nemo_toolkit[asr]`, onnx, onnxruntime) add gigabytes, so they live in a separate environment that `[learn] python` points at: `voiceio config set learn.python ~/venvs/nemo/bin/python`. Without them it labels only and says what to install.

To keep a second machine (say, the server your phone dictates through) on the same model, set `[learn] on_promote = "scripts/push_model.sh HOST"`: after every switch it copies the model there and flips a `current` link the server points at.

Labeling, training and offline eval also run in an idle-priority cgroup. The scheduled unit adds `CPUSchedulingPolicy=idle`, idle disk priority, `MemoryHigh=25%` (past it the kernel reclaims from training, not from your desktop) and `OOMScoreAdjust=500`. On macOS the schedule is a launchd agent, `~/Library/LaunchAgents/org.voiceio.learn.plist`, at nice 19 with low-priority disk I/O, and the work keeps the Mac from idle-sleeping while it runs (`caffeinate -i`; the display still sleeps). launchd runs a time the Mac slept through as soon as it wakes; one missed while the Mac was off or you were logged out waits for the next scheduled time. Labeling and training use half the logical CPUs (`[learn] threads`, 0 = half). Everything stays on your machine unless you choose `train --remote`. An interrupted `voiceio learn train` resumes too: run it again with the same `--base` on the same dataset.

`voiceio learn report` prints a summary of the last 7 days that is safe to send to someone helping you: dictations and audio minutes, the active model's WER from its latest stored eval (it runs none), clipboard fallbacks and decoder errors from the service log, whether a scheduled run fired, and clips labelled. Only counts, rates, dates and model names: never a transcript, a word, your vocabulary or corrections, a file path or audio. `--json` prints it as JSON; a value it can't work out is `null`, with the reason under `unavailable`.

`voiceio learn status` shows where you are, each model's scores, and suggests `promote` only when a fine-tune wins on everything. `promote` itself refuses a model that hasn't, and reports how many clips got better or worse with a confidence interval — a few dozen test clips can move an average by luck.

**Is it actually helping?** Once some clips are labeled, measure instead of guessing:

```bash
voiceio learn eval --pipeline   # what each text stage (numbers, commands, corrections, cloud
                                # postcorrect…) did to your past dictations, and its commonest edits
voiceio corrections audit       # rules your own audio contradicts, and ones that look risky
voiceio learn eval --streaming  # accuracy *and* stop→text, replaying clips through live dictation
```

On the author's data these found a correction that kept turning "composable" into "comparable", a number rule writing "no one" as "no 1", and a cloud pass that never fixed a single vocabulary term.
