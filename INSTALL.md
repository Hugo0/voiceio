# Installing voiceio (Agent Runbook)

Terse Linux install guide for AI agents. (macOS/NixOS: see [README.md](README.md) / [docs/linux.md](docs/linux.md).)

## 1. Install

Preferred (picks `.deb`, `.rpm`, or `uv tool`/`pipx`, verifies SHA-256):

```bash
curl -fsSL https://voiceio.dev/install.sh | sh
```

Or install manually with Python 3.11+ (`pipx` or `uv tool`, never `uvx` — its cache is ephemeral):

```bash
# System deps (needed to compile evdev + PortAudio + IBus):
sudo apt update && sudo apt install -y pipx build-essential python3-dev portaudio19-dev ibus gir1.2-ibus-1.0 python3-gi   # Debian/Ubuntu
sudo dnf install -y pipx gcc gcc-c++ make python3-devel portaudio-devel ibus ibus-libs python3-gobject                   # Fedora (45+: see below)
sudo pacman -S --noconfirm python-pipx base-devel portaudio ibus python-gobject                                          # Arch

# One command with every extra the user wants: sherpa = Parakeet, cohere = Cohere Transcribe,
# train = fine-tuning, tts = `voiceio say`. Only [desktop] = Whisper.
pipx install 'python-voiceio[desktop,cohere]'   # or [desktop,sherpa], [desktop,cohere,train], ...
pipx ensurepath
```

Fedora 45+ has Python 3.15, for which onnxruntime has no wheels yet: `sudo dnf install -y python3.14 python3.14-devel`, then `pipx install --python python3.14 'python-voiceio[desktop,cohere]'`.

To change extras later, repeat the `pipx install` with `--force`; a bare `pip install` does not reach pipx's environment. The `.deb`, `.rpm` and AUR packages include Parakeet, Whisper and text-to-speech.

Run `voiceio` as the normal user, never `sudo`.

## 2. Configure (non-interactive)

Ask the user for the hotkey, the model, and whether to keep their recordings on this computer so voiceio can learn their voice. Always pass `retain_audio` as they answered: leaving it out keeps whatever the config says.

```bash
voiceio setup --defaults   # prints [voiceio-setup] step=... status=...
# Or override keys (add --yes to auto-install missing system deps):
voiceio setup --answers '{"model":"cohere-transcribe-2.0-nano","language":"en","hotkey":"ctrl+alt+v","retain_audio":false,"install_service":true}'
```

Accepted `--answers` keys: `model`, `language`, `hotkey`, `retain_audio`, `backend` (`auto|evdev|socket|pynput`), `streaming`, `tts_enabled`, `tts_engine`, `tts_speed`, `llm_enabled`, `llm_model`, `cloud_api_key`, `cloud_base_url`, `cloud_model`, `postcorrect_enabled` (fix misheard words with that cloud service: it gets the text of each dictation, the last three, the word list and the window title, never the sound, so ask the user first), `sound_enabled`, `notify_clipboard`, `commands_enabled`, `punctuation_cleanup`, `number_conversion`, `voice_input_prefix`, `tray_enabled`, `install_service`, `download_model`, `install_system_deps`.

`model` takes any name from `voiceio models list`, any other Whisper size (`large-v3`), a Hugging Face id or a folder.

Re-running `voiceio setup` changes only what you name: every other setting in `~/.config/voiceio/config.toml` stays as it is, the model included.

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
| The app you dictate into reacts to the hotkey too, e.g. pastes an image | On Linux voiceio listens to the hotkey without taking it from the app. Bind the same keys to `voiceio toggle` in your desktop's keyboard settings: the desktop then keeps them, and one press still counts once. Or pick another hotkey: `voiceio config set hotkey.key ctrl+alt+d` |
| `step=install` (exit 3) | Installed via `uvx` cache; reinstall with `uv tool` or `pipx` |
| `sounddevice` missing | Reinstall with `[desktop]` extra |

Dictation is decoded locally. Data lives in `~/.config/voiceio/`, `~/.local/state/voiceio/` and `~/.local/share/voiceio/`. Training with `--colab` or `--remote` sends the training recordings to that machine: ask first.
