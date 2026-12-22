"""Does the Cohere decoder's memory keep growing from one dictation to the next?

Decodes clips of varied length, each on a new thread as the daemon does, and
prints where the memory is: live allocations, or freed memory glibc still
holds. The last pass repeats the first pass's lengths, so growth there is not
caused by new audio lengths. Uses only the bundled public clip. `--lora` merges
a new random adapter, the path a personalized model takes.

    python scripts/bench/decoder_memory.py --compute-type dynamic_int8 [--trim]
"""
from __future__ import annotations

import argparse
import ctypes
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

import voiceio
from voiceio.core.decoders.cohere import DEFAULT_REPO, CohereDecoder

RATE = 16000
MIB = 1024 * 1024


class _Mallinfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd",
        "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]


libc = ctypes.CDLL("libc.so.6")
libc.mallinfo2.restype = _Mallinfo2


def snapshot() -> dict[str, int]:
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    info = libc.mallinfo2()
    return {
        "anon": int(status["RssAnon"].split()[0]) // 1024,
        "file": int(status["RssFile"].split()[0]) // 1024,
        "live": (info.uordblks + info.hblkhd) // MIB,
        "freed_but_held": info.fordblks // MIB,
        "threads": int(status["Threads"]),
    }


def show(label: str, t0: float) -> None:
    s = snapshot()
    print(f"{label:<22} " + "  ".join(f"{k}={v}" for k, v in s.items())
          + f"  t={time.monotonic() - t0:.0f}s", flush=True)


_MAKE_LORA = """
import sys, torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSpeechSeq2Seq
from voiceio.core.decoders.cohere import DEFAULT_REPO
from voiceio.learn.cohere import LORA_TARGETS
m = AutoModelForSpeechSeq2Seq.from_pretrained(DEFAULT_REPO, dtype=torch.bfloat16)
get_peft_model(m, LoraConfig(r=64, target_modules=list(LORA_TARGETS))).save_pretrained(sys.argv[1])
"""


def make_lora() -> str:
    """A random adapter, made in another process so it leaves nothing in this one."""
    path = tempfile.mkdtemp(prefix="lora-")
    subprocess.run([sys.executable, "-c", _MAKE_LORA, path], check=True)
    return path


def speech(secs: float) -> np.ndarray:
    """The bundled public clip, repeated to at least `secs`."""
    with wave.open(str(Path(voiceio.__file__).parent / "data" / "selftest-en.wav")) as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1
        clip = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return np.tile(clip, int(secs * RATE / clip.size) + 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compute-type", default="dynamic_int8")
    ap.add_argument("--decodes", type=int, default=40, help="per pass")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--every", type=int, default=5, help="print every N decodes")
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--max-secs", type=float, default=25.0)
    ap.add_argument("--same-thread", action="store_true")
    ap.add_argument("--fixed-length", action="store_true")
    ap.add_argument("--trim", action="store_true", help="malloc_trim after each decode")
    args = ap.parse_args()

    audio = speech(args.max_secs)
    source = make_lora() if args.lora else DEFAULT_REPO

    t0 = time.monotonic()
    dec = CohereDecoder(source, device="cpu", compute_type=args.compute_type)
    show("loaded", t0)
    rng = random.Random(7)
    lengths = [int(RATE * (10.0 if args.fixed_length else rng.uniform(1.0, args.max_secs)))
               for _ in range(args.decodes)]
    errors: list[Exception] = []
    took: list[float] = []

    def one(n: int) -> None:
        try:
            took.append(dec.decode(audio[:n], final=True).secs)
        except Exception as e:  # noqa: BLE001 (re-raised below, from the main thread)
            errors.append(e)

    for pass_no in range(1, args.passes + 1):
        took.clear()
        for i, n in enumerate(lengths, 1):
            if args.same_thread:
                one(n)
            else:
                t = threading.Thread(target=one, args=(n,))
                t.start()
                t.join()
            if errors:
                raise errors[0]
            if args.trim:
                libc.malloc_trim(0)
            if i % args.every == 0:
                show(f"pass {pass_no} decode {i}", t0)
        print(f"pass {pass_no}: median {statistics.median(took):.3f}s  total {sum(took):.1f}s")
    libc.malloc_trim(0)
    show("after malloc_trim", t0)


if __name__ == "__main__":
    main()
