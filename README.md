# voiceio

[![CI](https://github.com/Hugo0/voiceio/actions/workflows/ci.yml/badge.svg)](https://github.com/Hugo0/voiceio/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/python-voiceio)](https://pypi.org/project/python-voiceio/)
[![Python](https://img.shields.io/pypi/pyversions/python-voiceio)](https://pypi.org/project/python-voiceio/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![macOS ready](https://img.shields.io/badge/macOS-ready-brightgreen?logo=apple)](#macos)

**Fast, private, local voice dictation for Linux & macOS — that fine-tunes itself on your voice.**

[Try it in your browser at voiceio.dev](https://voiceio.dev) — runs locally in the tab.

- **Types into any app:** press your hotkey, speak, and text streams live (IBus preedit on Linux Wayland/X11; native launcher + recording bubble on macOS).
- **Local models:** Cohere Transcribe 2.0 Nano (14 languages, `clean` mode, ~20× RT on CPU `bf16`, MPS/CUDA), NVIDIA Parakeet-TDT (`sherpa-onnx` int8, unlimited proper-noun hotwords), and Whisper (`faster-whisper` / `whisper.cpp`).
- **Learns your voice & jargon:** opt in to keep recordings locally; `voiceio learn` fine-tunes a personal LoRA and only promotes it when it beats your current model on held-out clips.
- **Private by default:** no account, no cloud, no audio uploads; logs never contain your words.

## Install

```bash
curl -fsSL https://voiceio.dev/install.sh | sh
```

Picks `.deb`, `.rpm`, AUR, or `uv tool`/`pipx`, verifies SHA-256, and runs `voiceio setup` (`--dry-run` to preview).

### <a id="macos"></a>macOS (Apple Silicon)

```bash
brew install pipx
pipx install 'python-voiceio[desktop,cohere]'   # or [desktop,sherpa]
voiceio setup
```

Grant `~/Applications/voiceio.app` Microphone, Accessibility, and Input Monitoring in System Settings (`voiceio doctor` checks each).

### Linux (manual)

```bash
# System deps:
sudo apt install pipx build-essential python3-dev portaudio19-dev ibus gir1.2-ibus-1.0 python3-gi   # Debian/Ubuntu
sudo dnf install pipx gcc gcc-c++ make python3-devel portaudio-devel ibus ibus-libs python3-gobject # Fedora (45+: +python3.14)
sudo pacman -S python-pipx base-devel portaudio ibus python-gobject                                 # Arch

pipx install 'python-voiceio[desktop,cohere]' && voiceio setup
```

Distro packages (`.deb` / `.rpm`), NixOS, and agent runbook: [docs/linux.md](docs/linux.md) · [INSTALL.md](INSTALL.md).

## Models, vocabulary & fine-tuning

```bash
voiceio models list
voiceio models use cohere-transcribe-2.0-nano    # or parakeet-tdt-0.6b-v2
voiceio vocab add SwarmRider
voiceio corrections add kalchi Kalshi
voiceio learn train --base cohere-transcribe-2.0-nano [--colab|--remote]
voiceio learn schedule on                        # idle-only nightly learning
```

## Agent TTS announcements

```bash
voiceio say --from build-bot "tests are green"
```

Offline TTS (`piper`, `edge-tts`, or Pocket TTS voice cloning). Waits while you dictate.

## Docs

Config: `~/.config/voiceio/config.toml` ([config.example.toml](config.example.toml)). Run `voiceio doctor [--fix|--selftest]` anytime.

- [Models](docs/models.md) · [Learning](docs/learning.md) · [Commands](docs/commands.md) · [Your data](docs/data.md) · [Phone server](docs/phone.md) · [Linux](docs/linux.md) · [Comparisons](https://voiceio.dev/vs/) · [Contributing](CONTRIBUTING.md)
