"""Do the Whisper worker processes keep growing from one dictation to the next?

Whisper decodes in its own processes, so `voiceio.memory` does not reach them.
Set MALLOC_ARENA_MAX to compare: 128 is a 16-core machine's default.

    MALLOC_ARENA_MAX=128 python scripts/bench/whisper_memory.py --model small

With --rounds it runs both processes as dictations do, and compares versions
(PYTHONPATH picks one): each round is two drafts and one final decode of 2 to
20 s, `--shared` of the finals on the draft process, where stop sends the
words said after a cut that is still being decoded.

    python scripts/bench/whisper_memory.py --rounds 60 [--shared 0.4]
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

import voiceio  # noqa: E402
from voiceio.config import ModelConfig  # noqa: E402
from voiceio.core.decoders import build_decoder  # noqa: E402


def use_one_tree() -> None:
    """Make the worker processes import the same voiceio as this one. Up to
    1.27.0 they start with `python -m`, which looks in the current folder
    before PYTHONPATH: started in a checkout, they ran the checkout's code
    whichever version was asked for."""
    tree = Path(voiceio.__file__).resolve().parents[1]
    os.environ["PYTHONPATH"] = str(tree)
    os.chdir(tree)
    print(f"voiceio from {tree}", flush=True)


def own_mb(transcriber) -> int:
    """Own memory (resident + swapped) of a decoder's process."""
    status = Path(f"/proc/{transcriber._proc.pid}/status").read_text()
    field = {k: int(v) for k, v in re.findall(r"^(\w+):\s+(\d+)", status, re.M)}
    return (field["RssAnon"] + field["VmSwap"]) // 1024


def rounds(dec, n: int, shared: float) -> None:
    audio, rng = speech(30.0), random.Random(7)
    took: dict[str, list[float]] = {"draft": [], "final": []}
    sums = []
    for i in range(1, n + 1):
        length = int(rng.uniform(2.0, 20.0) * RATE)
        for part in (length, length // 2):
            took["draft"].append(dec.draft.decode(audio[:part], final=False).secs)
        lane = dec.draft if rng.random() < shared else dec.final
        took["final"].append(lane.decode(audio[:length], final=True).secs)
        draft, final = own_mb(dec.draft), own_mb(dec.final)
        sums.append(draft + final)
        if i % 15 == 0:
            print(f"round {i}  draft={draft}  final={final}  sum={draft + final}", flush=True)
    third = n // 4
    print(f"RESULT last {sums[-1]} MB, mean of rounds {n - 2 * third + 1}-{n - third}: "
          f"{statistics.mean(sums[-2 * third:-third]):.0f}, of the last {third}: "
          f"{statistics.mean(sums[-third:]):.0f}  "
          + "  ".join(f"{k} median {statistics.median(v):.3f}s" for k, v in took.items()), flush=True)


def one_process(dec, decodes: int) -> None:
    dec = getattr(dec, "final", dec)
    audio, rng = speech(30.0), random.Random(7)
    took: list[float] = []
    t0 = time.monotonic()
    for i in range(1, decodes + 1):
        n = int(rng.uniform(2.0, 28.0) * RATE)
        t = threading.Thread(target=lambda n=n: took.append(dec.decode(audio[:n], final=True).secs))
        t.start()
        t.join()
        if i % 15 == 0:
            print(f"decode {i}  worker={own_mb(dec)}  t={time.monotonic() - t0:.0f}s", flush=True)
    print(f"RESULT median {statistics.median(took):.3f}s  total {sum(took):.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="small")
    ap.add_argument("--decodes", type=int, default=90)
    ap.add_argument("--rounds", type=int, default=0, help="both processes, as dictations use them")
    ap.add_argument("--shared", type=float, default=0.0)
    args = ap.parse_args()
    use_one_tree()
    cfg = ModelConfig()
    cfg.name, cfg.device = args.model, "cpu"
    dec = build_decoder(cfg)
    if args.rounds:
        print(f"loaded  draft={own_mb(dec.draft)}  final={own_mb(dec.final)}", flush=True)
        rounds(dec, args.rounds, args.shared)
    else:
        one_process(dec, args.decodes)
    dec.close()


if __name__ == "__main__":
    main()
