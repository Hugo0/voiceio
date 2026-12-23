"""python latency.py DATA OUT ROUNDS ARM...: every arm on one machine, taking turns.

Each turn is a fresh process: load time, memory, then dictations of about 5,
15 and 40 s, fed on a simulated clock (measured compute, nothing sleeps).

final     last sample to final text. Offline models: one decode of the whole
          clip, the worst case (voiceio settles text at pauses, so its own wait
          is at or below this). Streaming: what is left when the audio ends.
first     first speech to first text. Offline models follow voiceio's draft
          loop: a decode at 1.0 s, then after each max(1 s, last decode).
          Streaming ones get 0.1 s blocks.
cpu_live  CPU seconds spent per second of speech while speaking. For offline
          models the drafts redo the text since the last cut; the cut here is
          the quietest spot past 4 s once 6 s are open, close to voiceio's.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def mem(field):
    for line in open("/proc/self/status"):
        if line.startswith(field):
            return round(int(line.split()[1]) / 1024)


def onset(pcm, rate=16000):
    import numpy as np
    e = np.sqrt(np.convolve(pcm[:rate * 5] ** 2, np.ones(160) / 160, "same"))
    return int(np.argmax(e > 0.1 * e.max())) / rate


def drafts(a, pcm, on):
    """voiceio's draft loop on a simulated clock: (first text, CPU seconds)."""
    import numpy as np
    clock, start, first, end, cpu0 = 1.0, 0.0, None, len(pcm) / 16000, time.process_time()
    while clock < end:
        t = time.perf_counter()
        text = a.decode(pcm[int(start * 16000):int(clock * 16000)], "en")
        d = time.perf_counter() - t
        if text and first is None:
            first = clock + d - on
        if clock - start > 6:
            tail = pcm[int((start + 4) * 16000):int(clock * 16000)]
            level = np.convolve(tail ** 2, np.ones(1600), "valid")[::160]
            start += 4 + int(level.argmin()) / 100 + 0.05
        clock += max(1.0, d)
    return first, time.process_time() - cpu0


def child(name, data, out):
    import numpy as np
    import soundfile as sf

    from arms import arm
    a = arm(name)
    a.sets = ["test-clean"]
    a.prepare()
    base = mem("VmRSS")
    t = time.perf_counter()
    a.load()
    res = dict(arm=name, load=round(time.perf_counter() - t, 2), rss_loaded=mem("VmRSS") - base,
               final={}, first=[], cpu_live={}, hyps={})
    rows = [json.loads(x) for x in open(Path(data) / "dictations" / "refs.jsonl")]
    warm, _ = sf.read(Path(data) / "dictations" / f"{rows[0]['id']}.flac", dtype="float32")
    a.decode(warm[:48000], "en")
    for r in rows:
        pcm, _ = sf.read(Path(data) / "dictations" / f"{r['id']}.flac", dtype="float32")
        on, dur, want = onset(pcm), len(pcm) / 16000, str(r["want"])
        if hasattr(a, "stream"):
            s, clock, first, cpu0 = a.stream("en"), 0.0, None, time.process_time()
            for i in range(0, len(pcm), 1600):
                clock = max(clock, min(i + 1600, len(pcm)) / 16000)
                t = time.perf_counter()
                text = s.feed(pcm[i:i + 1600])
                clock += time.perf_counter() - t
                if text and first is None:
                    first = clock - on
            cpu = time.process_time() - cpu0
            t = time.perf_counter()
            text = s.finish()
            final = clock + time.perf_counter() - t - dur
        else:
            first, cpu = drafts(a, pcm, on)
            t = time.perf_counter()
            text = a.decode(pcm, "en")
            final = time.perf_counter() - t
        res["final"].setdefault(want, []).append(round(final, 3))
        res["cpu_live"].setdefault(want, []).append(round(cpu / dur, 3))
        if first is not None:
            res["first"].append(round(first, 3))
        res["hyps"][r["id"]] = text
    res["rss_peak"], res["rss_anon"] = mem("VmHWM"), mem("RssAnon")
    with open(out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(*sys.argv[2:])
        sys.stdout.flush()
        os._exit(0)
    data, out, rounds, names = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
    for n in range(rounds):
        for name in names if n % 2 == 0 else names[::-1]:
            env = dict(os.environ)
            if name.endswith("@4threads"):
                env["ASR_THREADS"] = "4"
            p = subprocess.run([sys.executable, __file__, "child", name, data, out], env=env)
            print("round", n, name, "exit", p.returncode, flush=True)
            if p.returncode:
                with open(out, "a") as f:
                    f.write(json.dumps(dict(arm=name, error=p.returncode)) + "\n")
