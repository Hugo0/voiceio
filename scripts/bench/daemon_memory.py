"""How much memory does a day of dictations leave behind in the daemon?

Copies the daemon's thread pattern around the real Cohere decoder: each
dictation has a new thread for live drafts of a growing recording and another
for the final pass, and each decoding thread gets its own OpenMP team. glibc
gives threads their own memory pools (arenas, up to 8 per core), and freed
memory can stay in them.

    python scripts/bench/daemon_memory.py [--as-shipped]
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from decoder_memory import RATE, libc, make_lora, show, speech  # noqa: E402

from voiceio import memory  # noqa: E402

M_MMAP_THRESHOLD, M_ARENA_MAX = -3, -8
VOCABULARY = ", ".join(f"Term{chr(65 + i % 26)}{i}" for i in range(350))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dictations", type=int, default=30)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--arena-max", type=int, default=128, help="128 = a 16-core machine's default")
    ap.add_argument("--as-shipped", action="store_true", help="what the daemon does (voiceio.memory)")
    ap.add_argument("--mmap-threshold", type=int, default=0)
    ap.add_argument("--trim", action="store_true", help="malloc_trim after each dictation")
    args = ap.parse_args()
    if "avx512_bf16" not in Path("/proc/cpuinfo").read_text():
        print("SKIPPED: this CPU has no native bfloat16")
        return
    assert memory.limit_pools() if args.as_shipped else libc.mallopt(M_ARENA_MAX, args.arena_max) == 1
    if args.mmap_threshold:
        assert libc.mallopt(M_MMAP_THRESHOLD, args.mmap_threshold) == 1

    from voiceio.core.decoders.base import Bias
    from voiceio.core.decoders.cohere import CohereDecoder

    source = make_lora()
    t0 = time.monotonic()
    dec = CohereDecoder(source, device="cpu", compute_type="bfloat16", threads=args.threads)
    if args.as_shipped:
        memory.give_back()
    show("loaded", t0)
    audio = speech(30.0)
    bias = Bias(hotwords=VOCABULARY)
    rng = random.Random(7)
    drafts: list[float] = []
    finals: list[float] = []
    trims: list[float] = []
    errors: list[Exception] = []

    def decode(n: int, into: list[float]) -> None:
        try:
            into.append(dec.decode(audio[:n], final=into is finals, bias=bias).secs)
        except Exception as e:  # noqa: BLE001 (re-raised below, from the main thread)
            errors.append(e)

    for i in range(1, args.dictations + 1):
        secs = rng.uniform(4.0, 29.0)
        done = threading.Event()

        def worker(secs: float = secs, done: threading.Event = done) -> None:
            at = 2.0
            while at < secs:
                decode(int(at * RATE), drafts)
                at += rng.uniform(2.0, 4.0)
            done.wait()     # the daemon's worker outlives the start of the final pass

        w = threading.Thread(target=worker)
        f = threading.Thread(target=decode, args=(int(secs * RATE), finals))
        w.start()
        f.start()
        f.join()
        done.set()
        w.join()
        if errors:
            raise errors[0]
        if args.trim:
            t = time.monotonic()
            memory.give_back()
            trims.append(time.monotonic() - t)
        if i % 5 == 0:
            show(f"dictation {i}", t0)
    print(f"RESULT drafts median {statistics.median(drafts):.3f}s  finals median "
          f"{statistics.median(finals):.3f}s  decoding total {sum(drafts) + sum(finals):.1f}s"
          + (f"  trim max {max(trims) * 1000:.0f}ms" if trims else ""))
    libc.malloc_trim(0)
    show("after malloc_trim", t0)


if __name__ == "__main__":
    main()
