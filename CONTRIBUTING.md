# Contributing to voiceio

## Quick start

```bash
git clone https://github.com/Hugo0/voiceio.git
cd voiceio
uv sync --extra desktop --extra server --extra dev
uv run voiceio setup   # bootstraps CLI symlinks into ~/.local/bin/
uv run pytest tests/ -x -q
```

Extras: `desktop` (mic, hotkeys, tray), `server`, `tts`, `sherpa`, `train`,
`dev`. The base install is headless: anything that imports sounddevice, evdev,
pynput or pystray must do so lazily or behind a desktop-only module, and CI
proves `.[server]` imports without them.

## Architecture

```
voiceio/
├── core/            # Display-free dictation core, shared by every front end
│   ├── engine.py    #   Engine: one decoder + vocabulary, corrections, pipeline
│   ├── pipeline.py  #   Text pipeline as composable stages (disfluency → cleanup → numbers
│   │                #   → commands → corrections → postcorrect → llm → prefix)
│   ├── bias.py      #   BiasProvider: vocabulary/hotwords/prompt per request
│   └── decoders/    #   Decoder protocol (base), model catalog, interim/final lanes,
│                    #   faster_whisper/ (subprocess worker, crash recovery), sherpa-onnx, whisper.cpp
├── learn/           # Personalization: store (corpus), importer, teacher (label), review,
│                    #   augment, metrics, evaluate (offline + streaming), train (LoRA →
│                    #   CTranslate2, resumable), clean, quiet (runs work only while you're away)
├── cli/             # CLI: __init__ (entry point, run/toggle/setup), doctor, servicecmd,
│                    #   uninstall, models, vocab, corrections, learn, history, configcmd, replies
├── server/          # Headless HTTP/WebSocket server (python -m voiceio.server)
├── app.py           # Desktop daemon orchestration (hotkeys, recording lifecycle, finalization)
├── state.py         # Pure daemon state machine (DaemonState, ALLOWED_TRANSITIONS, DaemonStateMachine)
├── watchdog.py      # Health thread: worker recovery, audio stream, tray, resume detection
├── streaming.py     # Streaming session: interim/freeze/final decode scheduling
├── display.py       # TypedText: what the session showed, preedit or keystroke edits
├── audio_source.py  # Where streaming gets samples (microphone, socket, file)
├── recorder.py      # Microphone capture with 1s pre-buffer ring (desktop extra)
├── idle_audio.py    # When mic + chime streams stay open between dictations ([audio] keep_warm)
├── power.py         # on_battery() from sysfs or pmset (idle audio policy, nightly learning)
├── presence.py      # Is someone at the computer? Mutter/KDE idle time, lock, logind;
│                    #   macOS: HID idle time (ioreg), Quartz lock (learning)
├── vad.py           # Voice Activity Detection (Silero ONNX / RMS fallback)
├── vocabulary.py    # vocabulary.txt, ranked to fit the hotword token budget
├── context_terms.py # On-screen vocabulary: terms from window title + selection, per dictation
├── vocab_stats.py   # Per-term usage stats that drive the ranking
├── tokens.py        # Exact Whisper token counting
├── prompt.py        # initial_prompt from recent transcript context
├── postprocess.py   # Rule-based cleanup and filler removal (stages live in core/pipeline.py)
├── numbers.py       # Spoken number → digit conversion ("twenty five" → "25")
├── commands.py      # Voice commands: "new line", "scratch that", "correct that"
├── corrections.py   # Corrections dictionary, plus rule_warnings() and the evidence audit
├── suggest.py       # Offline: unusual words in history (`vocab suggest`)
├── postcorrect.py   # Constrained final-pass LLM rewrite of misheard words (cloud, opt-in)
├── consent.py       # Explicit consent record for cloud LLM calls
├── privacy.py       # describe_transcript(): what a log may say about a transcript
├── retention.py     # Per-utterance audio + context storage, size caps
├── history.py       # Transcription history (JSONL)
├── llm.py           # Optional local LLM cleanup via Ollama
├── llm_api.py       # OpenAI-compatible chat client (OpenRouter/OpenAI/etc.)
├── config.py        # Config schema, TOML loading, data paths, 0600/0700 permissions
├── platform.py      # OS/DE/IM detection, distro-aware pkg_install(), system python lookup
├── health.py        # Diagnostic probes for all backends + features (`voiceio doctor`)
├── service.py       # systemd user units, macOS launchd agents (daemon, learning), CLI symlinks
├── macos_launcher.py # voiceio.app: builds the launcher the launchd agent runs; its permissions
├── feedback.py      # Sound cues (persistent output stream) + notifications
├── hints.py         # Contextual CLI hints (silenceable, frequency-limited)
├── report.py        # `doctor --report`: the scrubbed public install report and its post
├── replies.py       # Answers to your posted reports (`voiceio replies`, doctor's nudge)
├── demo.py          # Guided tour (voiceio demo)
├── selftest.py      # `doctor --selftest` + end of setup: model loads, bundled clip transcribes, typers
├── clipboard_read.py # Clipboard / primary-selection read/write
├── focus.py         # Focused window's app id + title (Hyprland, sway, niri, X11)
├── wordfreq.py      # Word frequency lookup, edit distance
├── pidlock.py       # PID file locking
├── backends.py      # ProbeResult and shared backend types
├── setup/           # `voiceio setup`: wizard steps over a shared SetupState + non-interactive mode
├── hotkeys/         # evdev, pynput, Unix socket backends + chain resolution
├── typers/          # ibus, ydotool, wtype, xdotool, clipboard, pynput, fcitx bridge + chain;
│                    #   manager.py: TyperManager (selection, IDLE-gated upgrade/fallback)
├── ibus/            # IBus engine process (GLib main loop + socket listener);
│                    #   session.py: IBusSession (input sources, engine lifecycle)
│                    #   install.py: launcher, component XML, IBus env, GNOME source
├── tray/            # Animated tray icon (AppIndicator3 / pystray fallback)
├── bubble/          # macOS recording bubble: a pill with the words so far, drawn by an
│                    #   AppKit helper process (_panel.py) driven over stdin like the tray
├── tts/             # Text-to-speech engines (piper, espeak, edge-tts) + chain
├── data/            # Shipped static files (udev uaccess rule, macOS launcher source,
│                    #   selftest-en.wav: LibriSpeech CC BY 4.0 clip, attribution beside it)
├── models/          # Bundled Silero VAD (ONNX)
└── sounds/          # WAV audio cues
```

Packaging lives at the root: `pyproject.toml`, and `flake.nix` + `nix/` (package,
NixOS module, Home Manager module).

## Key patterns

**State machine** — `voiceio/state.py` owns the pure, zero-I/O daemon state machine (`DaemonState`, `ALLOWED_TRANSITIONS`, `DaemonStateMachine`); `app.py` guards calls to it under `_hotkey_lock` (and aliases `_State = DaemonState`). Two counters: the generation (bumped on stop) decides who may still write output, so a slow finalizer never stomps a newer recording; the recording id (bumped on start) pairs each IBus claim with its release. A stop with a tail (`hotkey.release_tail_ms`, `audio.input_latency_ms`) stays RECORDING with a `_PendingStop` timer tagged with its recording id; a press during the tail withdraws it, `cancel` drops it, and a timer that is no longer `_pending_stop` does nothing.

**One engine, many front ends** — the desktop daemon, the server, `voiceio eval` and `voiceio learn` all compose `core.engine.Engine` (decoder + bias + pipeline) instead of wiring those pieces themselves, so they cannot drift apart.

**Decoders** — every speech runtime implements the `core.decoders.base.Decoder` protocol and declares its `BiasMode` (hotwords, prompt, unbounded). `catalog.py` lists the models an adapter can run, with their licenses. voiceio never ships weights.

**Chain & probe** — Every backend implements `probe() → ProbeResult`. `chain.select()` picks the first working one. Runtime failures trigger automatic re-probe and fallback. A probe's `fix_cmd` is what `voiceio doctor --fix` runs; privileged ones are a single `sudo sh -c` (no sudo inside the script) shown in a consent prompt; `platform.privileged_argv()` runs it with sudo, doas or pkexec (see `typers/ydotool.py`, `hotkeys/evdev.py`).

**Adding a backend** — Create `voiceio/typers/my_backend.py`, implement `TyperBackend` (or `StreamingTyper` for preedit; a backend that synthesizes key events subclasses `KeystrokeTyper` and implements `_type`/`_delete`, so it waits for held modifiers first), register in `__init__.py`, add to `chain.py`, add probe test.

**Hotkey deduplication** — evdev and socket both fire for the same keypress. `on_hotkey()` and all hotkey backends share the single canonical `DEBOUNCE_SECS` (`0.8s`) in `voiceio/hotkeys/base.py` under `_hotkey_lock`.

**Streaming** — IBus path uses preedit (underlined preview) + commit. Fallback path uses word-level append with char-level diff on final.

**Incremental finalization** — during recording, the un-frozen audio tail is cut, beam-decoded and frozen, so interim and stop-time passes only decode the remaining tail. Two cuts: at every speech pause the recorder's VAD reports (≥`audio.silence_duration` of non-speech) once ≥4s of tail precede it, and, for speech with no such pause, once the tail exceeds `output.streaming_freeze_secs` (default 8s), at the quietest interior 300ms window (searched relative to the tail's own RMS — mic-gain independent). Pause cuts keep the stop-time tail to the last phrase or so, and land in real silence rather than a between-words dip. Long dictations finalize in O(tail) instead of O(recording) (~10x faster stop for multi-minute notes). Frozen text conditions the tail decode via per-call `context` prompt. A stop with a tail (`release_tail_ms`, `input_latency_ms`) marks the press position (`recorder.mark_stop_press`); audio after it is decoded only up to 400ms past the last speech the recorder's VAD heard (`audio_source.SpeechSpans`), because given only silence Whisper echoes that prompt or writes "Thank you for watching.", and Parakeet writes "Yeah.". Without a press (an immediate stop, an auto-stop, a pass while recording), and for recordings the VAD heard no speech in, the audio is decoded whole: the VAD can miss a quiet speaker or a low-gain mic. Audio before the press and tails no longer than the pad are decoded exactly as before. Freeze passes never touch the display; decode failures never advance the boundary. With two decode lanes, interims run on the draft lane and freezes/finals on the final lane; if a freeze is still decoding at stop, the tail after its cut decodes in parallel on the draft lane. Every Whisper decode pays for a full 30s window, so the stop-time wait is about one decode: what it covers and what it has to wait behind are the levers.

**Post-processing pipeline** — `core.pipeline.Pipeline` is the single pipeline, built with `Pipeline.from_config(..., profile=...)`. Stages return text plus *effects*; side effects (writing flags, "scratch that") apply only on the final pass. Used by streaming, batch and server alike.

**LLM integration** — Optional Ollama-based grammar/spelling cleanup. Runs on final pass only (never during streaming). `llm.py` has shared helpers (install, start, pull, diagnose) used by setup, doctor, and app.

**Tray icon** — Pre-rendered PNG frames in freedesktop icon theme. AppIndicator3 subprocess under system Python (avoids GTK/venv conflicts). Phase-matched transitions between states. App works fine without it.

## Code style

- `ruff check voiceio/` (runs in CI)
- Python 3.11+, type hints on public APIs
- [Conventional Commits](https://www.conventionalcommits.org/) (feat/fix/refactor/docs/test/ci/chore)
- DRY: reuse existing utilities and patterns before writing new code
- Only validate at system boundaries, trust internal code
- Comments only where logic isn't self-evident
- Never log what the user said — at any level: the daemon writes DEBUG to
  `~/.local/state/voiceio/voiceio.log`, and under systemd INFO is the journal.
  Use `privacy.describe_transcript()` (a word count) instead.

## Testing

```bash
uv run pytest tests/ -x -q
```

- Mock external deps (audio, subprocesses, /dev/input)
- Use `spec=TyperBackend` on MagicMock (Python 3.11 protocol quirk)
- Test race conditions with `threading.Event` + timeouts
- `tests/conftest.py` sandboxes `HOME` and every XDG dir before voiceio is imported: a test can never touch your real config, history or recordings
- `tests/test_architecture_ratchets.py` enforces architectural invariants via AST checks (single owner for daemon state mutations, single `DEBOUNCE_SECS`, headless import boundary, atomic `secure_write` persistence, bounded IBus text calls, and finite-table transition proofs)
- Speed and accuracy changes need numbers from real speech, not just green tests: `voiceio learn eval` (one decode per held-out clip) and `voiceio learn eval --streaming` (replays clips through live dictation, also times stop→text). Compare before/after on the same dataset version. `scripts/bench/finalize_latency.py` A/B-tests versions of `streaming.py` on your retained recordings at real-time pace (release→text latency and WER vs teacher labels), interleaved so every version sees the same machine load

## Pull requests

**Low quality spam PRs without a linked issue might be be closed.** Open an issue first, discuss the approach, get a thumbs-up, then submit code. This applies to AI-generated and human contributions equally.

- Link the issue in your PR description (`Fixes #123`)
- All tests must pass (`uv run pytest tests/ -x -q`)
- Add tests for new backends or bug fixes
- One logical change per PR

## Model choice: Parakeet where it can be biased, Whisper otherwise

Short version: **the default is Parakeet-TDT-0.6b-v2 (sherpa-onnx) when the
installed sherpa-onnx has the NeMo TDT beam-search fix, else whisper-small.**
`catalog.default_model()` feature-detects it (`sherpa.features()`: upstream
sherpa-onnx >= 2.0.2 by version, voiceio's old patched build by its exported
signals); the `sherpa` extra requires 2.0.2. An explicit `[model] name` (including
a `voiceio learn` fine-tune) always wins.

Our errors are almost entirely proper nouns and jargon (`HyperNEAT` →
`hyperneed`, `Kalshi` → `kalchi`). So the axis that matters is **contextual
biasing**, not raw WER or speed. Whisper's only lever is `hotwords`, and it is
small and hard-capped: faster-whisper truncates hotwords at 223 tokens
(`max_length // 2 - 1`), they share one 448-token budget with the transcription
*output*, and proper nouns cost 5-7 tokens each — so ~35 terms, permanently.
That's why `voiceio/vocabulary.py` ranks terms instead of just listing them.

[sherpa-onnx](https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html)
hotwords are an Aho-Corasick graph with **no token cap**. They need
`modified_beam_search`, which on NeMo TDT models lost speech (issue
[#3267](https://github.com/k2-fsa/sherpa-onnx/issues/3267): ~8/20 of our clips
lost or truncated on 1.13.4; PR #3657 never landed). **We fixed it ourselves**:
[k2-fsa/sherpa-onnx#4084](https://github.com/k2-fsa/sherpa-onnx/pull/4084)
(TDT duration handling + a `length_reward` option, use 0.5). A second patch
lets hotwords be given as the model's own BPE pieces: sherpa re-encodes
hotwords with a max-score DP over `bpe.vocab`, which splits 253/349 of our
terms differently from the model (`Hetzner` → `▁H et zn er`, the model writes
`▁Het zn er`), so they never match
([#4088](https://github.com/k2-fsa/sherpa-onnx/pull/4088): a hotword that
starts with `▁` and whose every space-separated piece is in tokens.txt is used
as is). **Both are released in sherpa-onnx 2.0.2**, where `length_reward` is a
per-stream option (`stream.set_option("length_reward", "0.5")`), not a
`from_transducer` argument. Before that they lived on `Hugo0/sherpa-onnx`
branch `voiceio-patched` (wheels from `.github/workflows/sherpa-wheels.yml`,
still installable with `voiceio models sherpa --patched`).

**Measured on this project's own held-out audio (84 clips, dataset v0007,
2026-10-23, Ryzen 9 7940HS, CPU int8)** — reproduce before trusting:

| | WER | vocab recall | decode of an 18 s clip |
|---|---|---|---|
| whisper-small fine-tune v0001 (beam 2, ~35 hotwords) | 6.02% | 79.4% | ≈3 s |
| Parakeet-TDT-0.6b-v2 int8, MBS 4 paths, length_reward 0.5, proper-noun hotwords @2.0 | 6.71% | 77.9% | **≈1.4 s** |
| Parakeet-TDT-0.6b-v2 LoRA r=64 fine-tune (2026-11-29, same hotwords) | 6.00% | **95.6%** | ≈1.4 s |
| Cohere Transcribe 2.0 Nano (`clean` + trie hotwords, 0-shot, CPU `bf16`, 2026-12-08) | 5.91% | **79.4%** | **≈1.1 s** |
| Cohere Transcribe 2.0 Nano (`clean`, 0-shot, no hotwords, CPU `bf16`, 2026-12-07) | 5.90% | 73.5% | **≈1.1 s** (`22.4× RT`) |
| Cohere Transcribe 2.0 Nano + `v0008` GPU LoRA + trie hotwords (`r=64`, `alpha=80`, CPU `bf16`, 2026-12-08) | **4.83%** | **92.6%** | **≈1.1 s** |
| Cohere Transcribe 2.0 Nano + `v0008` GPU LoRA (`r=64`, `alpha=80`, 4,703 clips, CPU `bf16`, 2026-12-08) | **4.62%** | 88.2% | **≈1.08 s** (`22.0× RT`) |
| Cohere Transcribe 2.0 Nano + 4.8-min CPU LoRA (`r=32`, 273 clips, CPU `bf16`, 2026-12-07) | 5.87% | 82.4% | ≈1.2 s (`20.3× RT`) |
| Parakeet, same, *all* terms as hotwords | worse: lowercase jargon gets inserted where it wasn't said | | |
| Parakeet-TDT-0.6b-**v3** int8 | the int8 encoder drops whole sentences — don't use | | |

The rows above are the spike's (`parakeet-work/`, same 84 clips, the same
recognizer settings this backend uses). Stop-to-text latency through the real
streaming path has **not** been measured in-tree yet; to reproduce both, with
sherpa-onnx 2.0.2+ importable:

    voiceio learn eval --model parakeet-tdt-0.6b-v2
    voiceio learn eval --model <fine-tune>/ct2 --beam 2
    python scripts/bench/finalize_latency.py run --out /tmp/decoders.jsonl \
        --arm whisper=WORKTREE --arm parakeet=WORKTREE,model=parakeet-tdt-0.6b-v2

Run them on an idle machine: under heavy load ONNX Runtime's spinning
threads burn CPU without progress, and `learn` runs SCHED_IDLE.

So Parakeet trades ~0.7 pt WER and ~1.5 pt recall for half the decode time —
and stop-to-text latency is what a dictation user feels. Rules that came out
of the spike and are enforced in `voiceio/core/decoders/sherpa.py`:

- **Hotwords = proper nouns only** (terms with a capital letter), all of them —
  no ~35-term ranking for this backend.
- **One recognizer per model load**; hotwords go per stream
  (`create_stream(hotwords=…)`). Rebuilding it reloads the 650 MB encoder.
- **Decode ≤30 s at a time**, cut at the quietest spot: the encoder breaks
  down on multi-minute audio. The freeze path already keeps tails short.
- Without the fix, an explicit Parakeet choice decodes greedy and unbiased
  (doctor says so) rather than lose speech.
- Parakeet writes cased, punctuated text, spells numbers out (numbers.py
  converts) and writes fillers as sentences of their own (`them. Um. So`):
  `strip_disfluencies` handles that.
- While Parakeet dictates, `learn maintain` retrains that Parakeet model (from
  the stock checkpoint, on a CUDA or Apple GPU) instead of `[learn] base`.
  NeMo stays out of the dictation install: training runs as
  `voiceio/learn/parakeet.py` (no voiceio imports) in `[learn] python`, an
  environment with torch, `nemo_toolkit[asr]`, onnx and onnxruntime. Without
  those packages it labels only and says what to install.

**What would change it again:** a Whisper fine-tune that beats Parakeet on
WER *and* recall by a margin worth ~2x the stop latency, or upstream
streaming MBS for Nemotron (true streaming + unlimited hotwords, PR #3895).

## Platform notes

- **IBus** is the only reliable streaming text injection on Wayland. Keystroke simulation drops characters on rapid corrections.
- **Wayland caps a single message at 4096 bytes.** GNOME Shell relays preedit and commit strings to the focused app as one `zwp_text_input_v3` event, so an oversized string makes the compositor tear down that app's connection — it dies mid-dictation. Everything handed to IBus goes through `voiceio/ibus/textlimit.py`; never call `commit_text`/`update_preedit_text` with unbounded text.
- **evdev** needs read access to `/dev/input/event*`: the shipped udev `uaccess` rule (`voiceio/data/60-voiceio-uaccess.rules`, must sort before `73-seat-late.rules`) or, as a fallback, the `input` group. On X11 pynput handles the hotkey first, so setup/doctor show evdev as optional there and don't offer the rule. Multiple keyboard devices each get their own reader thread.
- **Sound** uses persistent `sounddevice.OutputStream`. WAV files padded with ~100ms silence.
- **Tray on non-Ubuntu** needs AppIndicator3 packages + GNOME Shell extension.
- **PyPI** package is `python-voiceio`, CLI is `voiceio`. Use `config.PYPI_NAME`.
- **macOS permissions** (Accessibility, Input Monitoring, Microphone) belong to the process responsible for the caller: from a terminal, the terminal. The launchd agent runs voiceio as a child of `~/Applications/voiceio.app` (`voiceio/macos_launcher.py`), so the daemon uses the app's grants, not those of uv's Python. A grant is pinned to the app's cdhash: change `data/macos_launcher.c` or its Info.plist only when needed, because users must grant everything again. Scheduled learning (`org.voiceio.learn`) runs voiceio directly: it reads files under `~/.local`, the HID idle time and the Quartz session, and none of them needs a permission.

## Releasing

Before tagging, run `SOURCES=source scripts/install_matrix.sh` (needs Docker; on a
shared box prefix `safebox`). It installs the tree on clean Ubuntu 24.04, Debian
12/13, Fedora and Arch containers and checks `--version`, `setup --defaults`,
`doctor` (no traceback) and 0700 private dirs. About 10-12 minutes, mostly
package downloads; any FAIL blocks the tag.

```bash
# Bump version in pyproject.toml + voiceio/__init__.py
git commit -am "chore: bump version to X.Y.Z"
git tag vX.Y.Z
git push && git push --tags
# CI auto-publishes to PyPI + creates GitHub Release
```
