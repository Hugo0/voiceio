# Installing voiceio (guide for AI agents)

Terse, imperative, copy-pasteable. This is the install runbook for an AI agent
setting up **voiceio** (local voice dictation) on a user's **Linux** machine.
Windows/macOS are best-effort and out of scope here. NixOS: use the flake (see README).

> Contributing to the codebase instead? See [CONTRIBUTING.md](CONTRIBUTING.md)
> (also exposed as `AGENTS.md`).

## Quickest: the install script

```bash
curl -fsSL https://voiceio.dev/install.sh | sh -s -- --dry-run   # prints the plan, changes nothing
curl -fsSL https://voiceio.dev/install.sh | sh -s -- --version v1.25.0   # a specific release
curl -fsSL https://voiceio.dev/install.sh | sh
```

It installs the latest release `.deb` on Debian/Ubuntu (x86_64), the `.rpm` on
Fedora/RHEL/openSUSE when the release has one, the AUR package on Arch-based
systems with yay or paru, and otherwise `uv tool install 'python-voiceio[desktop]'`
(or pipx). Release files are checked against the SHA-256 GitHub publishes; it
stops on a mismatch. Without a terminal (an agent's shell) it does not run
setup; continue at section 3. The Python route still needs the system packages
from section 1: if it fails building evdev, install them and run it again.
If voiceio is already installed (not from a .deb/.rpm), it stops and says
`voiceio upgrade`. To see whether a newer version exists, run
`voiceio upgrade --check` (one request to PyPI, only when you ask).

## 0. Preconditions

- Linux with a working microphone and a graphical session (Wayland or X11).
- `sudo` available for the one system-package step.
- Python 3.11+.

## 1a. Shortcut: distro package (Debian/Ubuntu, Fedora/openSUSE)

A package installs voiceio and its system dependencies in one step; skip
sections 1 and 2 and go to 3. Upgrade it by installing the newer .deb or .rpm
the same way (there is no apt or dnf repository, so `apt upgrade` and
`dnf upgrade` won't see it), not with pipx. Run every `voiceio` command as the user, never with `sudo`:
voiceio refuses, because it would set up root's session; `doctor --fix`
asks for the password itself.

```bash
# Debian / Ubuntu 22.04+ (amd64): the .deb from the latest GitHub release
curl -fLO "$(curl -fsS https://api.github.com/repos/Hugo0/voiceio/releases/latest \
  | grep -o 'https://[^"]*voiceio_[^"]*_amd64\.deb' | head -n1)"
sudo apt install -y ./voiceio_*_amd64.deb

# Fedora / openSUSE (x86_64): the .rpm from the latest GitHub release
curl -fLO "$(curl -fsS https://api.github.com/repos/Hugo0/voiceio/releases/latest \
  | grep -o 'https://[^"]*voiceio-[^"]*\.x86_64\.rpm' | head -n1)"
sudo dnf install -y ./voiceio-*.x86_64.rpm
# openSUSE: sudo zypper install --allow-unsigned-rpm ./voiceio-*.x86_64.rpm

# Arch: no AUR package yet; use pipx (below)
```

Verify with `voiceio --version`. Don't mix this with a pipx install: if
`pipx list` shows python-voiceio, `pipx uninstall python-voiceio` first.

## 1. Install system dependencies (distro-specific)

voiceio needs a C toolchain (the `evdev` hotkey backend has **no prebuilt
wheel** — it compiles on install), PortAudio (mic capture), and IBus + its
GObject bindings (text injection). Run the line for the user's distro:

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y pipx build-essential python3-dev portaudio19-dev ibus gir1.2-ibus-1.0 python3-gi

# Fedora (45+: also python3.14 python3.14-devel, see step 2)
sudo dnf install -y pipx gcc gcc-c++ make python3-devel portaudio-devel ibus ibus-libs python3-gobject

# Arch
sudo pacman -S --noconfirm python-pipx base-devel portaudio ibus python-gobject

# Gentoo (ibus needs USE=introspection, the default; then install with uv tool or pipx)
sudo emerge --ask media-libs/portaudio app-i18n/ibus dev-python/pygobject
```

Not sure of the exact set? After installing voiceio you can always ask it:

```bash
voiceio doctor          # prints "Missing system dependencies:" + one install command
```

## 2. Install voiceio

```bash
pipx install 'python-voiceio[desktop]'   # the base package alone is headless (no mic/hotkeys)
pipx ensurepath          # puts ~/.local/bin on PATH; open a new shell after
```

Fedora 45 and later ship Python 3.15, which onnxruntime has no wheels for yet: also `sudo dnf install python3.14 python3.14-devel`, then install with `pipx install --python python3.14 'python-voiceio[desktop]'`.

No pipx, but uv? `uv tool install 'python-voiceio[desktop]'` (then
`uv tool update-shell` if `~/.local/bin` is not on PATH) is equivalent. Do not
set up from `uvx`: it runs from uv's cache, which uv deletes on
`uv cache clean`/`prune`, so `voiceio setup` refuses there (exit 3,
`step=install`) and `voiceio doctor` flags a service or IBus launcher that
points into the cache.

Verify:

```bash
voiceio --version        # expect: voiceio X.Y.Z
```

If `voiceio: command not found`, PATH isn't updated yet: run
`export PATH="$HOME/.local/bin:$PATH"` or start a new shell.

## 3. Configure — non-interactive

Use the non-interactive path (no TTY, no prompts). It prints machine-readable
`[voiceio-setup] step=... status=...` lines and exits non-zero on failure.

```bash
# Accept all recommended defaults (model=small, hotkey=ctrl+alt+v, streaming on)
voiceio setup --defaults
```

Override any subset with JSON (unspecified keys keep their defaults):

```bash
voiceio setup --answers '{"model":"base","language":"en","hotkey":"ctrl+alt+v","install_service":true}'
```

Add `--yes` to let setup run the system-package install command itself if a
dependency is still missing (otherwise it only prints the command).

Accepted `--answers` keys: `model` (tiny|base|small|distil-large-v3|large-v3-turbo),
`language` (any Whisper code such as en, pl or sv, its English name, or auto),
`hotkey`, `backend` (auto|evdev|socket|pynput), `streaming`,
`tts_enabled`, `tts_engine`, `tts_speed`, `llm_enabled`, `llm_model`,
`cloud_api_key`, `cloud_base_url`, `cloud_model`,
`sound_enabled`, `notify_clipboard`, `commands_enabled`, `punctuation_cleanup`,
`number_conversion`, `voice_input_prefix`, `tray_enabled`, `install_service`,
`download_model`, `install_system_deps`.

Success looks like a final line:

```
[voiceio-setup] step=done status=ok hotkey=ctrl+alt+v config=/home/<user>/.config/voiceio/config.toml
```

Re-running setup is **safe**: it merges over the existing `config.toml` and
never wipes hand-edited keys or a saved `cloud.api_key`.

## 4. Install the autostart service

`voiceio setup --defaults` already installs it (unless `install_service:false`).
To manage it explicitly:

```bash
voiceio service install     # systemd --user unit, starts on login, restarts on crash
voiceio service status
```

## 5. Verify end-to-end

```bash
voiceio doctor              # exit 0 = healthy; prints per-backend ✓/✗ and any missing deps
voiceio service status      # expect "running"
```

Expected: `doctor` exits 0, shows a working typer backend (ibus preferred) and a
hotkey backend. A microphone + streaming check is available via `voiceio doctor --live`
(needs a TTY and live audio — skip in headless/agent contexts).
`voiceio doctor --selftest` needs neither: it loads the model (downloading it,
size shown, if needed), transcribes a bundled spoken clip and prints
`✓ transcribe — heard: "…"`, then says which typers are available. It exits 0
only when the model and transcription work; typing into a window can't be
verified headless, so typers show as "not verified here". `voiceio setup`
runs the same model + transcription check at its end (`step=selftest`).

Tell the user: press the hotkey (default **Ctrl+Alt+V**) in any app, speak, then
press it again to commit.

## 6. Troubleshooting (decision tree, keyed on real output)

- **Installed, but dictation never produced text** → `voiceio doctor --selftest`.
  Each stage prints `✓` or `✗ stage — what failed — the fix`: `model` (load or
  download), `transcribe` (the bundled clip), `type (<backend>)`. From a
  terminal a failure offers (default No) to post a report naming the stage;
  `voiceio doctor --selftest --report` shows that report and asks before posting.

- **`voiceio: command not found`** → PATH missing `~/.local/bin`. Run
  `pipx ensurepath` then open a new shell, or `export PATH="$HOME/.local/bin:$PATH"`.
- **pip/pipx error building `evdev` / `error: command 'gcc' failed`** → C
  toolchain/headers missing. Install `build-essential python3-dev` (apt) /
  `gcc make python3-devel` (dnf) / `base-devel` (pacman), then reinstall.
- **`PortAudioError` / `OSError: ... portaudio`, or doctor: "no microphone"** →
  install `portaudio19-dev` (apt) / `portaudio-devel` (dnf) / `portaudio`
  (pacman). Confirm a mic exists.
- **doctor: "no text injection backend"** → install `ibus gir1.2-ibus-1.0
  python3-gi` (apt equivalents per distro), then re-run `voiceio setup --defaults`.
- **`[voiceio-setup] step=preflight status=missing`** → run the printed `cmd=`,
  or re-run setup with `--yes`.
- **`[voiceio-setup] step=... status=error reason='...'`** → non-zero exit; read
  the `reason`. `step=validate` = bad `--answers` JSON/keys (exit 2); `step=install` = run from
  a temporary `uvx` environment (exit 3, see section 2); `step=model` =
  model download failed (network); `step=system` = no mic (exit 5) or no typer
  backend (exit 6). On `step=system` failures a valid `config.toml` is still
  written (look for `step=config status=written`) — fix the hardware/packages
  and re-run setup; heavy steps (model download, service install) are skipped
  until the system is usable.
- **Hotkey does nothing (GNOME/Wayland, socket backend)** → the DE shortcut may
  not have registered. Check Settings → Keyboard → Custom Shortcuts; command
  must be `voiceio-toggle`. Or enable evdev hotkeys: `voiceio doctor --fix`
  installs `/etc/udev/rules.d/60-voiceio-uaccess.rules` (asks for sudo, works
  without re-login). Fallback: `sudo usermod -aG input $USER` (log out/in).
  Then re-run setup.
- **`sounddevice is not installed` / desktop extra missing** → reinstall with
  `pipx install --force 'python-voiceio[desktop]'` (or
  `uv tool install --force 'python-voiceio[desktop]'`). Under `uvx`, name the
  extra: `uvx 'python-voiceio[desktop]' doctor`.
- **doctor: "Install paths that will break"** → the service or IBus launcher
  runs voiceio from uv's cache (it was set up from `uvx`) or from a path that
  is gone. `uv tool install 'python-voiceio[desktop]'` (or pipx), then
  `voiceio setup` or `voiceio doctor --fix` from that install.
- **Nothing types in a terminal** → expected; terminals use the clipboard
  fallback, GUI apps use IBus.

## 7. Where the user's data lives (say this out loud)

Everything stays local: config in `~/.config/voiceio/`, history + retained audio
+ logs in `~/.local/state/voiceio/`. Plain files the user owns. No telemetry unless the user said yes to the
anonymous weekly count (`voiceio doctor` shows it; see `docs/data.md`).
Two optional, off-by-default features send *text* (never audio) to a cloud LLM
the user configures themselves.
