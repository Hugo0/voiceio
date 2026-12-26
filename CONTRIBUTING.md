# Contributing to voiceio

## Quick start

```bash
uv sync --extra desktop --extra server --extra dev
uv run voiceio setup
uv run pytest tests/ -x -q
ruff check voiceio/
```

Extras: `desktop`, `server`, `tts`, `mlx`, `sherpa`, `cohere`, `train`, `dev`. The base install is headless — `sounddevice`, `evdev`, `pynput`, and `pystray` must be imported lazily or only inside desktop modules (enforced by CI and AST ratchets).

## Architecture

- `voiceio/core/` — Display-free dictation core (`engine.py` composes decoder + bias + `pipeline.py`; `decoders/` implements `Decoder` protocol + `catalog.py`). Desktop daemon, HTTP/WS server, `eval`, and `learn` all use `core.engine.Engine`.
- `voiceio/state.py` — Pure zero-I/O `DaemonStateMachine` (`ALLOWED_TRANSITIONS`). `app.py` guards state mutations under `_hotkey_lock`. Finished dictations are typed one at a time, in order (`outputs.py`), each by its own `Finish` (`finish.py`: decode, deliver, settle, clean up); one that takes too long before it begins is overtaken and not typed; recording id pairs IBus claim/release.
- `voiceio/streaming.py` — Incremental finalization (VAD pause cuts + quiet-spot tail cuts, dual draft/final decode lanes).
- `voiceio/typers/`, `hotkeys/`, `tts/` — Chain & probe pattern (`probe() -> ProbeResult`, `chain.select()`). New keystroke typers subclass `KeystrokeTyper`.
- `voiceio/ibus/` — GLib IBus engine for Wayland/X11 preedit preview.
- `voiceio/learn/` — Offline personalization corpus, labeling, review, LoRA training (Whisper, Parakeet-TDT, Cohere 2.0 Nano), eval, and idle-only scheduling.
- `voiceio/cli/`, `setup/`, `server/`, `tray/`, `bubble/` — Front ends and daemon helpers.

## Hard invariants

- **Never log user transcripts** at any log level (DEBUG goes to `voiceio.log`, INFO to systemd journal). Use `privacy.describe_transcript()` (word count only).
- **Wayland 4096-byte IBus cap**: oversized `zwp_text_input_v3` events crash the focused app. All text to IBus must go through `voiceio/ibus/textlimit.py`.
- **Single hotkey debounce**: `DEBOUNCE_SECS` (`0.8s`) in `voiceio/hotkeys/base.py` under `_hotkey_lock` deduplicates evdev + socket fires.
- **No model weights in repo**: models download on demand under their own licenses.
- **macOS launcher cdhash**: `~/Applications/voiceio.app` (`macos_launcher.py`, `data/macos_launcher.c`) holds TCC grants pinned to its cdhash — avoid gratuitous changes to the launcher binary or Info.plist.
- **AST ratchets**: `tests/test_architecture_ratchets.py` enforces state-mutation ownership, single `DEBOUNCE_SECS`, headless import boundary, atomic `secure_write`, bounded IBus text calls, and finite-table transition proofs.
- **PyPI name**: `python-voiceio` (`config.PYPI_NAME`), CLI is `voiceio`.

## Testing & benchmarks

- `uv run pytest tests/ -x -q` (`tests/conftest.py` sandboxes `HOME` and XDG dirs).
- Mock external deps; use `spec=TyperBackend` on `MagicMock` (Python 3.11 protocol quirk).
- Start, idle, toggle, latency or accuracy changes: `scripts/bench/suite.py run --arm old=<ref> --arm new=WORKTREE` compares two versions on public speech, with no microphone or display. Only compare arms of one run.
- Your own held-out clips: `voiceio learn eval [--streaming]` or `scripts/bench/finalize_latency.py`.

## Releasing

```bash
# Optional distro matrix check (Docker): SOURCES=source scripts/install_matrix.sh
packaging/lock.sh                      # what the .deb, .rpm and AUR package bundle: read the diff
# Bump version in pyproject.toml + voiceio/__init__.py, then rebuild the site and README parts that show it:
python3 scripts/site/build.py          # add --stars to refresh the GitHub star count
git commit -am "chore: bump version to X.Y.Z"
git tag vX.Y.Z
git push && git push --tags   # CI publishes to PyPI, GitHub Release, .deb, .rpm, AUR
```
