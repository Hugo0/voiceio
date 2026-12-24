"""python accuracy.py ARM DATA OUT LIMIT: decode every set of the arm, one JSON
line a clip. LIMIT 0 means all clips; otherwise a smoke test that prints text."""
import json
import os
import sys
import time
from pathlib import Path

import soundfile as sf

from arms import arm

BIASED = ("v2 v2-fixed v3 ultra ultra-fixed redux unified unified-fixed p110m p110m-fixed nemo-en-stream "
          "nemotron35 moonshine-tiny moonshine-small moonshine-medium whisper-small cohere-torch cohere-f32 qwen3 rumble2 granite-beam2 granite-beam3").split()

name, data, out, limit = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
a = arm(name)
a.prepare()
a.load()
out.mkdir(parents=True, exist_ok=True)
failed = []
with open(out / f"{name}.jsonl", "w") as f:
    only = os.environ.get("SETS", "").split()
    for s in a.sets if not only else [x for x in a.sets if x in only]:
        rows = [json.loads(x) for x in open(data / s / "refs.jsonl")]
        passes = [(s, ())]
        if s == "names" and name.split("@")[0] in BIASED:
            passes.append(("names+bias", json.loads((data / s / "vocab.json").read_text())["vocab"]))
        for label, names in passes:
            t0, audio = time.time(), 0
            for r in rows[:limit or None]:
                pcm, _ = sf.read(data / s / f"{r['id']}.flac", dtype="float32")
                t = time.perf_counter()
                given = names
                if names and name == "rumble2":   # 200 names overflow its prompt: 40, the spoken ones among them
                    own = [n for n in names if n.lower() in r["text"].lower()]
                    given = sorted((own + [n for n in names if n not in own])[:40])
                try:
                    hyp = a.decode(pcm, r["lang"], given)
                except Exception as e:  # noqa: BLE001
                    hyp = ""
                    failed.append((label, r["id"], repr(e)[:300]))
                f.write(json.dumps(dict(set=label, id=r["id"], lang=r["lang"], hyp=hyp, secs=r["secs"],
                                        took=round(time.perf_counter() - t, 3)), ensure_ascii=False) + "\n")
                audio += r["secs"]
                if limit:
                    print(label, "|", r["text"][:90], "|", hyp[:90], flush=True)
            f.flush()
            print(f"{label}: {audio:.0f} s of audio in {time.time() - t0:.0f} s", flush=True)
print("FAILED", len(failed), failed[:5])
