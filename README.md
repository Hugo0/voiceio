# voiceio

[![CI](https://github.com/Hugo0/voiceio/actions/workflows/ci.yml/badge.svg)](https://github.com/Hugo0/voiceio/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/python-voiceio)](https://pypi.org/project/python-voiceio/)
[![Python](https://img.shields.io/pypi/pyversions/python-voiceio)](https://pypi.org/project/python-voiceio/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![macOS ready](https://img.shields.io/badge/macOS-ready-brightgreen?logo=apple)](#macos)

**Fast, private, local voice dictation for Linux & macOS — that fine-tunes itself on your voice.**

[![voiceio: dictation that learns you](https://voiceio.dev/og.png)](https://voiceio.dev)

**[Try it in your browser at voiceio.dev](https://voiceio.dev)** — no install, runs locally in the tab.

- **Types into any app.** Press your hotkey, speak, and text streams live into your editor, terminal, or browser (IBus underlined preview on Linux Wayland/X11; native launcher + recording bubble on macOS).
- **State-of-the-art local models.** Choose between:
  - **Cohere Transcribe 2.0 Nano** (`456M`, Apache 2.0) — 14 languages, built-in disfluency cleanup (`clean` mode), **~20× realtime on CPU** (native `bfloat16`), plus Apple Silicon MPS & CUDA.
  - **NVIDIA Parakeet-TDT** (`sherpa-onnx` int8) — ~0.7 s stop-to-text latency with **unlimited proper-noun hotwords** (English v2 + 24 European languages v3).
  - **Whisper** (`faster-whisper`) — universal fallback and `whisper.cpp` GPU server support.
- **Learns your voice & jargon.** Opt in to keep recordings on your own disk, and `voiceio learn` fine-tunes a personal LoRA on your speech (local CPU or GPU) and only switches when it beats your current model on held-out clips.
- **Private by default.** No account, no cloud, no audio uploads; logs never contain your words.

---

## Install

```bash
curl -fsSL https://voiceio.dev/install.sh | sh
```

The script picks the package for your machine: the `.deb` on Debian/Ubuntu, the `.rpm` on Fedora/openSUSE when the release has one, the AUR package on Arch with yay or paru, and `uv tool` or `pipx` everywhere else. It checks release files against GitHub's SHA-256, uses sudo only for the package manager, and runs `voiceio setup` at the end. Read it first: [voiceio.dev/install.sh](https://voiceio.dev/install.sh). See what it would do: `curl -fsSL https://voiceio.dev/install.sh | sh -s -- --dry-run`. The routes below do the same by hand.

### With a coding agent
Paste into Claude Code, Codex, or any agent with a shell:

```text
Install voiceio on this machine following https://voiceio.dev/llms.txt. Ask me which hotkey and model I want (Cohere Transcribe 2.0 Nano or Parakeet-TDT) and whether to keep recordings locally to learn my voice. Finish with voiceio doctor.
```

### <a id="macos"></a>macOS (Apple Silicon)

```bash
brew install pipx
pipx install 'python-voiceio[desktop,cohere]'   # or [desktop,sherpa] for Parakeet
voiceio setup
voiceio models use cohere-transcribe-2.0-nano   # optional: switch to Cohere 2.0 Nano
```

Grant `~/Applications/voiceio.app` Microphone, Accessibility, and Input Monitoring in System Settings once (`voiceio doctor` checks each and opens the right pane).

### Linux (Wayland & X11)

```bash
# 1. System packages
sudo apt install pipx build-essential python3-dev portaudio19-dev ibus gir1.2-ibus-1.0 python3-gi   # Debian / Ubuntu
sudo dnf install pipx gcc gcc-c++ make python3-devel portaudio-devel ibus ibus-libs python3-gobject   # Fedora
sudo pacman -S python-pipx base-devel portaudio ibus python-gobject                                   # Arch

# 2. Install voiceio (add ,cohere for Cohere Transcribe 2.0 Nano or ,sherpa for Parakeet)
pipx install 'python-voiceio[desktop,cohere]'   # or: uv tool install 'python-voiceio[desktop,cohere]'
voiceio setup
```

- **Debian / Ubuntu `.deb`:** download `voiceio_*.deb` from the [latest release](https://github.com/Hugo0/voiceio/releases/latest) and run `sudo apt install ./voiceio_*.deb && voiceio setup`.
- **Fedora / openSUSE `.rpm`:** download `voiceio-*.x86_64.rpm` from the [latest release](https://github.com/Hugo0/voiceio/releases/latest) and run `sudo dnf install ./voiceio-*.x86_64.rpm && voiceio setup` (openSUSE: `sudo zypper install --allow-unsigned-rpm ./voiceio-*.x86_64.rpm`).
- **Fedora 45+ (Python 3.15):** also `sudo dnf install python3.14 python3.14-devel` and pass `--python python3.14` to `pipx`.
- **NixOS / Gentoo / source:** see [docs/linux.md](docs/linux.md) and [INSTALL.md](INSTALL.md).

---

## Switch models & fine-tune on your voice

```bash
voiceio models list                              # see available models & your fine-tunes
voiceio models use cohere-transcribe-2.0-nano    # 14 languages, clean mode, ~20x RT on CPU
voiceio models use parakeet-tdt-0.6b-v2          # English, unlimited proper-noun hotwords
voiceio vocab add SwarmRider                     # add jargon/names immediately
voiceio corrections add kalchi Kalshi            # deterministic post-corrections

# Fine-tune on your own recordings (local CPU, one-command Colab GPU, or remote GPU)
voiceio learn train --base cohere-transcribe-2.0-nano
voiceio learn train --base cohere-transcribe-2.0-nano --colab    # Google Colab GPU (auto-wipes VM)
voiceio learn train --base cohere-transcribe-2.0-nano --remote   # custom GPU box recipe
voiceio learn schedule on                        # automatic idle-only nightly learning
```

`voiceio learn` runs only on mains power while you're away, pauses immediately when you return, and never promotes a model unless it beats your current one on held-out audio (`voiceio learn rollback` undoes any switch). Details: [docs/learning.md](docs/learning.md).

---

## Let your agents talk to you

```bash
voiceio say --from build-bot "tests are green"
voiceio say --from deploy --urgent "approval needed"
```

Offline TTS (`piper`, `edge-tts`, or your own cloned voice running at 2× realtime on laptop CPU via Pocket TTS — see the [custom voice guide](https://voiceio.dev/fine-tune-qwen3-tts/)). Announcements wait automatically while you're dictating.

---

## Docs & Configuration

Config lives in `~/.config/voiceio/config.toml` ([config.example.toml](config.example.toml)); edit with `voiceio config set section.key value`. Run `voiceio doctor` (or `voiceio doctor --fix`) anytime; if dictation never types anything, `voiceio doctor --selftest` checks the model and transcription without a mic and names the stage that fails.

| Guide | What it covers |
|---|---|
| [Choosing a model](docs/models.md) | Cohere Transcribe 2.0 Nano, Parakeet-TDT, Whisper, `whisper.cpp`, licenses |
| [Learning your voice](docs/learning.md) | Vocabulary, corrections, LoRA fine-tuning, evaluation, scheduling |
| [Roadmap](docs/roadmap.md) | Active priorities & held-out benchmark numbers |
| [Commands](docs/commands.md) | Full CLI reference |
| [Your data](docs/data.md) | Storage layout & privacy guarantees |
| [Phone dictation](docs/phone.md) | Headless HTTP/WebSocket server (`python -m voiceio.server`) |
| [Linux troubleshooting](docs/linux.md) | Wayland/IBus, evdev uaccess, NixOS, PipeWire |
| [Comparisons](https://voiceio.dev/vs/) | voiceio vs Wispr Flow, Superwhisper, Voxtype, Aqua Voice, Dragon |

---

## Contributing & Credits

Open an issue before a large PR. [CONTRIBUTING.md](CONTRIBUTING.md) covers architecture, invariants, and benchmark methodology. Feedback & install reports: [voiceio.dev/#feedback](https://voiceio.dev/#feedback).

- **Speech engines:** [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) via `transformers`, [NVIDIA Parakeet-TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) via [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), and [Whisper](https://github.com/openai/whisper) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
- **Contributors:** [abalinda](https://github.com/abalinda) (macOS support, launchd, recording bubble, Apple Silicon fine-tuning, web clip reviewer), [ackalker](https://github.com/ackalker) (setup wizard honours `[model] device`).
- **Inspiration:** [Voxtype](https://github.com/peteonrails/voxtype) (modifier release, media pause) and Romario Kavin's [KOLlateral](https://github.com/RomarioKavin1/kollateral) (site design).
