"""Does the Whisper worker process keep growing from one dictation to the next?

Whisper decodes in its own process, so `voiceio.memory` does not reach it. Set
MALLOC_ARENA_MAX to compare: 128 is a 16-core machine's default.

    MALLOC_ARENA_MAX=128 python scripts/bench/whisper_memory.py --model small
"""
from __future__ import annotations

import argparse
import os
import random
import re
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from decoder_memory import RATE, speech  # noqa: E402

from voiceio.config import ModelConfig  # noqa: E402
from voiceio.core.decoders import build_decoder  # noqa: E402


def workers() -> str:
    """Own memory (resident + swapped) of each child process, in MB."""
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            status = (p / "status").read_text()
        except OSError:
            continue
        field = {k: int(v) for k, v in re.findall(r"^(\w+):\s+(\d+)", status, re.M)}
        if field.get("PPid") == os.getpid():
            out.append((field["RssAnon"] + field["VmSwap"]) // 1024)
    return "  ".join(f"worker={mb}" for mb in sorted(out, reverse=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="small")
    ap.add_argument("--decodes", type=int, default=90)
    args = ap.parse_args()
    cfg = ModelConfig()
    cfg.name, cfg.device = args.model, "cpu"
    dec = build_decoder(cfg)
    audio = speech(30.0)
    rng = random.Random(7)
    took: list[float] = []
    t0 = time.monotonic()
    print("loaded", workers(), flush=True)
    for i in range(1, args.decodes + 1):
        n = int(rng.uniform(2.0, 28.0) * RATE)
        t = threading.Thread(target=lambda n=n: took.append(dec.decode(audio[:n], final=True).secs))
        t.start()
        t.join()
        if i % 15 == 0:
            print(f"decode {i}  {workers()}  t={time.monotonic() - t0:.0f}s", flush=True)
    print(f"RESULT median {statistics.median(took):.3f}s  total {sum(took):.1f}s", flush=True)
    dec.close()


if __name__ == "__main__":
    main()
