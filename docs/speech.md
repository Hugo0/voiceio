# Choosing a voice

`voiceio say` and the read-aloud hotkey use the engine under `[tts]`. `auto` picks one that runs on your machine and needs little space. Two bigger ones, for a Mac with Apple Silicon, sound far more natural and are used only when you name them:

```bash
pipx inject python-voiceio 'mlx-audio>=0.6.6'   # voiceio installed with pipx
pip install 'python-voiceio[mlx]'                # … or with pip
```

```toml
[tts]
engine = "zonos3-mlx"
voice = "savannah"
speed = 0.86
```

```bash
voiceio service restart   # a running voiceio keeps the old voice until then
```

| Engine | Model | License | Choose the voice with | Speed control |
|---|---|---|---|---|
| `zonos3-mlx` | ZONOS3-Mini | Apache-2.0 | a built-in name, or a recording | yes |
| `qwen3-mlx` | Qwen3-TTS 1.7B | Apache-2.0 | a description, or a recording with its exact words | no: describe the pace |

Both work offline once the model is downloaded, and voiceio ships no weights.

## What we learned narrating a video with it

We read one 37-second lesson with Qwen3-TTS, Ming-3.0-tts and ZONOS3-Mini on an M5, and one listener compared them. That is a small test, so try it with your own text.

- **ZONOS3-Mini's `savannah` was preferred**, as more confident and natural. It took 7 to 13 seconds to make 35 to 43 seconds of audio.
- **Trust ears over an automatic score.** A naturalness predictor (UTMOSv2) put a Qwen3-TTS take first and a `savannah` take second.
- **Slow down for teaching.** At `speed = 1.0` it read 169 to 186 words a minute and changed small words ("going to" became "gonna"). At `0.86` it read about 150 to 165.
- **Write a paragraph per thought.** `zonos3-mlx` reads each paragraph on its own and rests after it. This works with the read-aloud hotkey; `voiceio say` joins its text into one paragraph. Of four takes made this way at `0.86`, 3 had every word right by automatic transcription; the rest had one small word changed.
- **Write as you would say it**: contractions, short sentences, and a full stop where you want a pause.
- **`zonos3-mlx` reads long texts in parts**, because the model stops at about two minutes without an error. `voiceio say` reads at most 600 characters; for more, use the hotkey.
