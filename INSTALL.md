# Installing voiceio (Agent Runbook)

Terse Linux install guide for AI agents. (macOS/NixOS: see [README.md](README.md) / [docs/linux.md](docs/linux.md).)

## 1. Install

Preferred (picks `.deb`, `.rpm`, AUR, or `uv tool`/`pipx`, verifies SHA-256):

```bash
curl -fsSL https://voiceio.dev/install.sh | sh
```

Or install manually with Python 3.11+ (`pipx` or `uv tool`, never `uvx` — its cache is ephemeral):

```bash
# System deps (needed to compile evdev + PortAudio + IBus):
sudo apt update && sudo apt install -y pipx build-essential python3-dev portaudio19-dev ibus gir1.2-ibus-1.0 python3-gi   # Debian/Ubuntu
sudo dnf install -y pipx gcc gcc-c++ make python3-devel portaudio-devel ibus ibus-libs python3-gobject                   # Fedora (45+: add python3.14 python3.14-devel)
sudo pacman -S --noconfirm python-pipx base-devel portaudio ibus python-gobject                                          # Arch

pipx install 'python-voiceio[desktop,cohere]'   # or [desktop,sherpa] or [desktop]
pipx ensurepath
```

Run `voiceio` as the normal user, never `sudo`.

## 2. Configure (non-interactive)

```bash
voiceio setup --defaults   # prints [voiceio-setup] step=... status=...
# Or override keys (add --yes to auto-install missing system deps):
voiceio setup --answers '{"model":"cohere-transcribe-2.0-nano","language":"en","hotkey":"ctrl+alt+v","install_service":true}'
```

Accepted `--answers` keys: `model`, `language`, `hotkey`, `backend` (`auto|evdev|socket|pynput`), `streaming`, `tts_enabled`, `tts_engine`, `tts_speed`, `llm_enabled`, `llm_model`, `cloud_api_key`, `cloud_base_url`, `cloud_model`, `sound_enabled`, `notify_clipboard`, `commands_enabled`, `punctuation_cleanup`, `number_conversion`, `voice_input_prefix`, `tray_enabled`, `install_service`, `download_model`, `install_system_deps`.

Re-running `voiceio setup` merges over `~/.config/voiceio/config.toml` without wiping hand-edited keys.

## 3. Verify

```bash
voiceio doctor              # exit 0 = healthy
voiceio doctor --selftest   # headless model + bundled-clip transcription check
voiceio service status      # expect running
```

## 4. Troubleshooting

| Failure | Fix |
|---|---|
| `voiceio: command not found` | `pipx ensurepath` or `export PATH="$HOME/.local/bin:$PATH"` |
| `evdev` build fails / `gcc` failed | Install C toolchain + Python dev headers (step 1) |
| `PortAudioError` / no mic | Install `portaudio19-dev` / `portaudio-devel` / `portaudio` |
| No text injection backend | Install IBus + GObject bindings (step 1), re-run `voiceio setup --defaults` |
| Hotkey does nothing (Wayland) | `voiceio doctor --fix` (installs udev uaccess rule) or bind `voiceio toggle` |
| `step=install` (exit 3) | Installed via `uvx` cache; reinstall with `uv tool` or `pipx` |
| `sounddevice` missing | Reinstall with `[desktop]` extra |

Data stays local in `~/.config/voiceio/` and `~/.local/state/voiceio/`.
