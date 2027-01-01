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

<sub>Ubuntu says `curl` isn't found? Run `sudo apt install curl` first, then the line above. Rather click? Get the [.deb or .rpm](https://github.com/Hugo0/voiceio/releases/latest), open it, then run `voiceio setup` in a terminal.</sub>

**[Try it in your browser](https://voiceio.dev)** · **[★ Star it on GitHub](https://github.com/Hugo0/voiceio)** · [Read the install script](https://voiceio.dev/install.sh)

- 🎙️ **Any app.** Editor, browser, chat, terminal. You watch the words appear as you speak, on Wayland, X11 and macOS.
- 🤖 **Made for coding agents.** Talk to Claude Code and Codex instead of typing prompts. Teach it your project's names. Agents can talk back with `voiceio say`.
- 🔒 **Yours.** Your voice is decoded on your computer. No account, no upload, no word limit. Works offline.
- ✂️ **As polished as you like.** `voiceio polish` goes from your exact words, through no ums, to "at 3, no wait, 4" typed as "at 4". `voiceio style on` drops the full stop from a one-line chat message.
- 🧠 **Learns you.** Turn on learning and it trains its speech model on your own voice while you are away. When the new one is at least as good, one command switches.
- ⚡ **Fast without a GPU.** 18 seconds of speech, decoded in 1.4 s on a laptop CPU with Parakeet, the packages' default for English. Cohere Transcribe does it in 1.1 s. The last word is there about a second after you stop (median 0.9 to 1.2 s with Parakeet on 4-CPU machines, sway and X11).
- 🌍 **Not only English.** Parakeet for 24 more European languages, Cohere Transcribe for 14, Whisper for 100. Dates, abbreviations and the French space before "?" stay the way you'd write them.

## The numbers

Names and technical terms it got right: **50 of 68 out of the box, 63 of 68 with tuning and a word list**, at 22x realtime on a laptop CPU.

| Model | Word errors | Names right | 18 s of speech takes |
|---|---|---|---|
| Cohere Transcribe 2.0 Nano, stock | 5.9% | 50 of 68 | 1.1 s |
| **Cohere Transcribe 2.0 Nano, tuned + word list** | **4.8%** | **63 of 68** | **1.1 s** |
| Parakeet-TDT 0.6b v2, stock + word list | 6.7% | 53 of 68 | 1.4 s |
| Parakeet-TDT 0.6b v2, tuned + word list | 6.0% | 65 of 68 | 1.4 s |
| Whisper small, our fine-tune + word list | 6.0% | 54 of 68 | 3.0 s |

<sub>The author's own dictation: 84 held-out clips on a Ryzen 9 7940HS laptop CPU. The Cohere tune trained on 21.7 hours of recordings on a Colab GPU, and its strength setting was picked on these clips. [Data and method](https://voiceio.dev/fine-tune-cohere/). `voiceio learn eval` scores a model on your own clips.</sub>

## How it compares

<!-- gen:compare -->
| | **voiceio** | [Wispr Flow](https://voiceio.dev/vs/wispr-flow/) | [Superwhisper](https://voiceio.dev/vs/superwhisper/) | [nerd-dictation](https://voiceio.dev/vs/nerd-dictation/) |
|---|---|---|---|---|
| **Runs on** | Linux (Wayland, X11); macOS, best effort | macOS, Windows, Linux (x86-64), iOS, Android | macOS, Windows, Linux (Wayland), iOS, Android | Linux |
| **Speech is decoded** | on your computer | in the cloud | on your computer or in the cloud | on your computer |
| **Open source** | yes, MIT | no | no | yes, GPL-3.0 |
| **Price** | free | free with a weekly limit; Pro $15/month | free with local Whisper models, on Linux with any offline model; Pro $8.49/month | free |
| **Words appear as you speak** | yes, inside the app | no, inserted when you stop | in its own window (Pro), pasted when you stop | yes, typed as you speak |
| **Learns from you** | fine-tunes the model on your recordings, opt-in | adds words you correct to its dictionary | learns corrected words (Linux app) | not stated |
| **Better at** | privacy, live preview on Linux, your own names and jargon | AI cleanup, one account on every device | AI formatting modes, choice of cloud models | being tiny: one Python file, nothing in the background |

From each project's own pages, read on 2026-12-23.
<!-- /gen:compare -->
[Voxtype](https://voiceio.dev/vs/voxtype/) is another local, MIT-licensed tool, with more engines and GPU builds. [All comparisons, with sources](https://voiceio.dev/vs/).

## Install

The one line above installs the `.deb` on Debian and Ubuntu, the `.rpm` on Fedora and openSUSE (both x86-64), and uses `uv` or `pipx` elsewhere, Arch included until the AUR package is out. It checks the SHA-256 of the `.deb` or `.rpm`, and starts `voiceio setup`.

Either way you get Parakeet, the fast model and the default for English and 24 more European languages. For Cohere Transcribe, or to install by hand, use pipx:

```bash
# System packages:
sudo apt install pipx build-essential python3-dev portaudio19-dev ibus gir1.2-ibus-1.0 python3-gi   # Debian/Ubuntu
sudo dnf install pipx gcc gcc-c++ make python3-devel portaudio-devel ibus ibus-libs python3-gobject # Fedora
sudo pacman -S python-pipx base-devel portaudio ibus python-gobject                                 # Arch

pipx ensurepath                                 # then open a new terminal
pipx install 'python-voiceio[desktop,cohere]'   # Cohere Transcribe 2.0 Nano: 14 languages, needs PyTorch
# or:  'python-voiceio[desktop,sherpa]'         # Parakeet: small install
voiceio setup
```

On Fedora 45 and later, also `sudo dnf install python3.14 python3.14-devel` and use `pipx install --python python3.14 '...'`.

If something does not work, run `voiceio doctor`, or `voiceio doctor --fix`. More: [Linux desktops, packages, NixOS](https://github.com/Hugo0/voiceio/blob/main/docs/linux.md) · [runbook for a coding agent](https://github.com/Hugo0/voiceio/blob/main/INSTALL.md).

### <a id="macos"></a>macOS (Apple Silicon, best effort)

The one line above works here too. If it asks for `uv` first, it says how to get it. Setup asks to install Apple's free Command Line Tools if they are missing: say yes. By hand, with [Homebrew](https://brew.sh):

```bash
brew install pipx && pipx ensurepath
pipx install 'python-voiceio[desktop,sherpa]'   # or [desktop,cohere]: 14 languages, needs PyTorch
voiceio setup
```

macOS asks you to allow voiceio Accessibility and Input Monitoring during setup, and the Microphone when you first dictate. Then run `voiceio service restart`; `voiceio doctor` shows what is still missing.

## Make it yours

```bash
voiceio models list                              # every model, and the one you use
voiceio models use parakeet-tdt-0.6b-v2          # or cohere-transcribe-2.0-nano, small, ...
voiceio service restart                          # after changing the model
voiceio vocab add SwarmRider                     # a name to listen for
voiceio corrections add kalchi Kalshi            # a fixed replacement
voiceio say --from build-bot "tests are green"   # let an agent speak; waits while you dictate
```

`voiceio say` needs a voice: the packages bring the engine and download the voice (about 60 MB) the first time; with pipx add the `[tts]` extra. On Apple Silicon, the `[mlx]` extra and `engine = "qwen3-mlx"` or `"zonos3-mlx"` (smaller and faster) under `[tts]` give a far more natural one, on your own GPU. See [Choosing a voice](https://github.com/Hugo0/voiceio/blob/main/docs/speech.md).

Teach it your voice. Say yes to keeping recordings in setup, and install the training packages with `pipx install --force 'python-voiceio[desktop,cohere,train]'`:

```bash
voiceio learn schedule on                        # every week, only while you are away from the computer
                                                 # (it asks you to correct 25 texts first: voiceio learn review --web)

# or by hand, now:
voiceio learn label                              # write down what your recordings say
voiceio learn review --web                       # correct it
voiceio learn build --reviewed-only              # make a training set, and keep some clips apart for the test
voiceio learn train --base cohere-transcribe-2.0-nano   # on this computer; --colab uses a Google Colab GPU
```

Config: `~/.config/voiceio/config.toml` ([config.example.toml](https://github.com/Hugo0/voiceio/blob/main/config.example.toml)).

## Docs

[Models](https://github.com/Hugo0/voiceio/blob/main/docs/models.md) · [Learning](https://github.com/Hugo0/voiceio/blob/main/docs/learning.md) · [Commands](https://github.com/Hugo0/voiceio/blob/main/docs/commands.md) · [Voices](https://github.com/Hugo0/voiceio/blob/main/docs/speech.md) · [Your data](https://github.com/Hugo0/voiceio/blob/main/docs/data.md) · [Phone server](https://github.com/Hugo0/voiceio/blob/main/docs/phone.md) · [Linux](https://github.com/Hugo0/voiceio/blob/main/docs/linux.md) · [Contributing](https://github.com/Hugo0/voiceio/blob/main/CONTRIBUTING.md)

Questions and bugs: [GitHub issues](https://github.com/Hugo0/voiceio/issues). If voiceio saves you typing, [give it a star](https://github.com/Hugo0/voiceio): it helps others find it.
