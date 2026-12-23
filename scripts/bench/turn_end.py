"""Does a conversation end its turns at the right place? On real speech:
https://huggingface.co/datasets/livekit/eot-bench-data (CC BY 4.0), people
talking to an assistant, every pause marked as the end of the turn or not.

    pip install pyarrow soundfile
    python scripts/bench/turn_end.py en            # or es; [--every 4] for a sample

Runs the server's own `Conversation` with its voice detector and its turn-end
model, but no decoder, so the text holds nothing back. "cut" is the share of
the pauses inside a turn (0.2 to 5 s) in which the turn ended, "wait" the time
from the end of speech to end_of_turn. The results are in docs/phone.md.
"""
from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_DATA = ("https://huggingface.co/datasets/livekit/eot-bench-data/resolve/"
         "ae834af9e9bddf73d1f550c190aaeb99bf31f523/data/")
_FILES = {"en": ("en/validation-00000-of-00002", "en/validation-00001-of-00002"),
          "es": ("es/validation-00000-of-00001",)}


class NoDecoder:
    interim_text = raw_final_text = ""
    final_latency: dict = {}

    def __init__(self, *_):
        pass

    def start(self) -> None:
        pass

    detach = cancel = start

    def stop(self, *_) -> str:
        return ""


def turn_ends(audio: np.ndarray, vad, voice, language: str) -> list[float]:
    """Seconds into `audio` at which a turn ended."""
    from voiceio.server.conversation import WINDOW, Conversation
    ends: list[float] = []
    now = 0.0
    talk = Conversation(
        NoDecoder, vad, lambda m: ends.append(now) if m["type"] == "end_of_turn" else None,
        post=lambda fn: fn(), run=lambda fn: fn(), commit=lambda *a: None,
        voice=voice, language=language)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    for i in range(0, len(pcm), WINDOW * 2):
        now = (i + WINDOW * 2) / 32000
        talk.feed(pcm[i:i + WINDOW * 2])
    return ends


def main() -> None:
    import pyarrow.parquet as pq
    import soundfile as sf

    from voiceio.server.turn_voice import TurnVoice
    from voiceio.vad import SileroVad

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("language", choices=sorted(_FILES))
    p.add_argument("--every", type=int, default=1, help="only each n-th turn")
    p.add_argument("--data", type=Path, default=Path("bench-data"))
    a = p.parse_args()
    a.data.mkdir(parents=True, exist_ok=True)
    model, vad = TurnVoice.fetch(), SileroVad()
    cut: dict[str, list[bool]] = {}
    waits: dict[str, list[float]] = {}
    for name in _FILES[a.language]:
        path = a.data / (name.replace("/", "-") + ".parquet")
        if not path.exists():
            urllib.request.urlretrieve(_DATA + name + ".parquet", path)
        rows = (r for b in pq.ParquetFile(path).iter_batches(16) for r in b.to_pylist())
        for n, row in enumerate(rows):
            if n % a.every:
                continue
            audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            assert rate == 16000 and audio.ndim == 1
            last = row["silence_spans"][-1]
            if last["label"] == "eot":      # the recording may stop too early
                audio = np.concatenate([audio[:int(last["end"] * rate)], np.zeros(3 * rate, "f4")])
            vad.reset()
            ends = turn_ends(audio, vad, model.stream, a.language)
            for s in row["silence_spans"]:
                if s["label"] == "eot":
                    waits.setdefault(row["cohort"], []).append(
                        next((e for e in ends if e >= s["start"] - 0.1), np.inf) - s["start"])
                elif 0.2 <= round(s["end"] - s["start"], 3) <= 5:
                    cut.setdefault(row["cohort"], []).append(
                        any(s["start"] + 0.2 <= e < s["end"] + 0.1 for e in ends))
    for cohort, w in waits.items():
        c = cut[cohort]
        print(f"{a.language} {cohort:12} cut {np.mean(c):6.1%} of {len(c)} pauses   "
              f"wait median {np.median(w):.2f} s, p90 {np.percentile(w, 90):.2f} s ({len(w)} turns)")


if __name__ == "__main__":
    main()
