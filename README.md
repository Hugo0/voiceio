# voiceio

[![GitHub stars](https://img.shields.io/github/stars/Hugo0/voiceio?style=flat&logo=github)](https://github.com/Hugo0/voiceio)
[![PyPI](https://img.shields.io/pypi/v/python-voiceio)](https://pypi.org/project/python-voiceio/)
[![Python](https://img.shields.io/pypi/pyversions/python-voiceio)](https://pypi.org/project/python-voiceio/)
[![CI](https://github.com/Hugo0/voiceio/actions/workflows/ci.yml/badge.svg)](https://github.com/Hugo0/voiceio/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/Hugo0/voiceio/blob/main/LICENSE)

### Talk. It types. It learns you.

**Voice dictation for Linux and macOS that types into any app, runs on your own computer, and learns your voice.**

```bash
curl -fsSL https://voiceio.dev/install.sh | sh
```

**[Try it in your browser](https://voiceio.dev)** · **[★ Star it on GitHub](https://github.com/Hugo0/voiceio)** · [Read the install script](https://voiceio.dev/install.sh)

- 🎙️ **Any app.** Editor, browser, chat, terminal. On Linux you watch the words appear as you speak, on Wayland and X11.
- 🤖 **Made for coding agents.** Talk to Claude Code and Codex instead of typing prompts. Teach it your project's names. Agents can talk back with `voiceio say`.
- 🔒 **Yours.** Runs on your computer. No account, no upload, no word limit. Works offline.
- 🧠 **Learns you.** Turn on learning and it trains its speech model on your own voice. It switches only when the new model wins.
- ⚡ **Fast without a GPU.** 18 seconds of speech, decoded in 1.1 s on a laptop CPU.

## The numbers

Names and technical terms it got right: **50 of 68 before tuning, 63 of 68 after**, at 22x realtime.

| Model | Word errors | Names right | 18 s of speech takes |
|---|---|---|---|
| Cohere Transcribe 2.0 Nano, stock | 5.9% | 50 of 68 | 1.1 s |
| **Cohere Transcribe 2.0 Nano, tuned + word list** | **4.8%** | **63 of 68** | **1.1 s** |
| Parakeet-TDT 0.6b v2, stock + word list | 6.7% | 53 of 68 | 1.4 s |
| Parakeet-TDT 0.6b v2, tuned + word list | 6.0% | 65 of 68 | 1.4 s |
| Whisper small, tuned + word list | 6.0% | 54 of 68 | 3.0 s |

<sub>The author's own dictation: 84 held-out clips on a Ryzen 9 7940HS laptop CPU. The Cohere tune trained on 21.7 hours of recordings on a Colab GPU, and its strength setting was picked on these clips. [Data and method](https://voiceio.dev/fine-tune-cohere/). Measure yours with `voiceio models bench`.</sub>

## How it compares

<!-- gen:compare -->
| | **voiceio** | [Wispr Flow](https://voiceio.dev/vs/wispr-flow/) | [Superwhisper](https://voiceio.dev/vs/superwhisper/) | [nerd-dictation](https://voiceio.dev/vs/nerd-dictation/) |
|---|---|---|---|---|
| **Runs on** | Linux (Wayland, X11); macOS, best effort | macOS, Windows, Linux (x86-64), iOS, Android | macOS, Windows, Linux (Wayland), iOS, Android | Linux |
| **Speech is decoded** | on your computer | in the cloud | on your computer or in the cloud | on your computer |
| **Open source** | yes, MIT | no | no | yes, GPL-3.0 |
| **Price** | free | free with a weekly limit; Pro $15/month | free with local Whisper models; Pro $8.49/month | free |
| **Words appear as you speak** | yes, inside the app (Linux) | no, inserted when you stop | in its own window (Pro), pasted when you stop | yes, typed as you speak |
| **Learns from you** | fine-tunes the model on your recordings, opt-in | adds words you correct to its dictionary | learns corrected words (Linux app) | not stated |
| **Better at** | privacy, live preview on Linux, your own names and jargon | AI cleanup, one account on every device | AI formatting modes, choice of cloud models | being tiny: one Python file, nothing in the background |

From each project's own pages, read on 2026-12-23.
<!-- /gen:compare -->
[Voxtype](https://voiceio.dev/vs/voxtype/) is another local, MIT-licensed tool, with more engines and GPU builds. [All comparisons, with sources](https://voiceio.dev/vs/).

## Install

The one line above installs the `.deb` on Debian and Ubuntu and the `.rpm` on Fedora and openSUSE (both x86-64), and uses `uv` or `pipx` elsewhere. It checks the download's SHA-256 and then runs `voiceio setup`.

The `.deb` and `.rpm` come with Whisper. For the faster Parakeet or Cohere models, install with pipx:

```bash
# System packages:
sudo apt install pipx build-essential python3-dev portaudio19-dev ibus gir1.2-ibus-1.0 python3-gi   # Debian/Ubuntu
sudo dnf install pipx gcc gcc-c++ make python3-devel portaudio-devel ibus ibus-libs python3-gobject # Fedora (45+: +python3.14)
sudo pacman -S python-pipx base-devel portaudio ibus python-gobject                                 # Arch

pipx install 'python-voiceio[desktop,sherpa]'   # Parakeet: small install, English and 24 more European languages
# or:  'python-voiceio[desktop,cohere]'         # Cohere Transcribe 2.0 Nano: 14 languages, needs PyTorch
voiceio setup
```

If something does not work, run `voiceio doctor`, or `voiceio doctor --fix`. More: [Linux desktops, packages, NixOS](https://github.com/Hugo0/voiceio/blob/main/docs/linux.md) · [runbook for a coding agent](https://github.com/Hugo0/voiceio/blob/main/INSTALL.md).

### <a id="macos"></a>macOS (Apple Silicon, best effort)

```bash
brew install pipx
pipx install 'python-voiceio[desktop,cohere]'   # or [desktop,sherpa]
voiceio setup
```

Grant `~/Applications/voiceio.app` Microphone, Accessibility, and Input Monitoring in System Settings (`voiceio doctor` checks each).

## Make it yours

```bash
voiceio models list                              # what is installed and active
voiceio models use parakeet-tdt-0.6b-v2          # or cohere-transcribe-2.0-nano, small, ...
voiceio vocab add SwarmRider                     # a name to listen for
voiceio corrections add kalchi Kalshi            # a fixed replacement
voiceio learn train --base cohere-transcribe-2.0-nano [--colab|--remote]
voiceio learn schedule on                        # learn at night, only while the computer is idle
voiceio say --from build-bot "tests are green"   # let an agent speak; waits while you dictate
```

Config: `~/.config/voiceio/config.toml` ([config.example.toml](https://github.com/Hugo0/voiceio/blob/main/config.example.toml)).

## Docs

[Models](https://github.com/Hugo0/voiceio/blob/main/docs/models.md) · [Learning](https://github.com/Hugo0/voiceio/blob/main/docs/learning.md) · [Commands](https://github.com/Hugo0/voiceio/blob/main/docs/commands.md) · [Your data](https://github.com/Hugo0/voiceio/blob/main/docs/data.md) · [Phone server](https://github.com/Hugo0/voiceio/blob/main/docs/phone.md) · [Linux](https://github.com/Hugo0/voiceio/blob/main/docs/linux.md) · [Contributing](https://github.com/Hugo0/voiceio/blob/main/CONTRIBUTING.md)

Questions and bugs: [GitHub issues](https://github.com/Hugo0/voiceio/issues). If voiceio saves you typing, [give it a star](https://github.com/Hugo0/voiceio): it helps others find it.
