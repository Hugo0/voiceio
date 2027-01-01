#!/usr/bin/env python3
"""How many words each speech model gets wrong, on public recordings that people
wrote down: the table in the README.

  python scripts/bench/edacc.py parakeet-tdt-0.6b-v2 | tee v2.log      # one model
  python scripts/bench/edacc.py --table *.log                          # the table

1,338 recordings (130 minutes) by 12 speakers of EdAcc, the Edinburgh
International Accents of English Corpus (huggingface.co/datasets/edinburghcstr/edacc):
free conversation in many accents. About 2 GB to download; the models run through
voiceio's own decoders, without a word list. Needs voiceio with the model's extra
(sherpa, cohere) and: pip install pyarrow soundfile scipy transformers

Each speaker's first 120 recordings are left out: they are what training on your
voice was tested with (docs/learning.md).
"""
import argparse
import io
import json
import math
import re
import time
from pathlib import Path

import numpy as np

EDACC, REV = "edinburghcstr/edacc", "d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66"
NORMALIZER, NORMALIZER_REV = "openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
SPEAKERS = [f"EDACC-{s}" for s in "C35-B C29-B C36-A C30-B C24-B C57-B C05-B C37-B C35-A C29-A C30-A C24-A".split()]
RATE, SKIP_FIRST, AT_MOST = 16000, 120, 150
UNUSABLE = re.compile(r"IGNORE_TIME|<(OVERLAP|FOREIGN|NO-SPEECH|DTMF|RING)>")


def sound(raw: bytes) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != RATE:
        g = math.gcd(sr, RATE)
        x = resample_poly(x, RATE // g, sr // g)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16).astype(np.float32) / 32768


def recordings() -> dict[str, list[tuple[str, np.ndarray]]]:
    """Per speaker: (what was said, sound), in the order in which it was said."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download
    fs, found = HfFileSystem(), {s: [] for s in SPEAKERS}
    for remote in sorted(fs.glob(f"datasets/{EDACC}@{REV}/data/*.parquet")):
        with fs.open(remote, block_size=1 << 16) as f:      # only that column, not the sound
            if not set(pq.ParquetFile(f).read(columns=["speaker"])["speaker"].to_pylist()) & set(SPEAKERS):
                continue
        file = pq.ParquetFile(hf_hub_download(EDACC, "data/" + remote.split("/")[-1], repo_type="dataset", revision=REV))
        for g in range(file.num_row_groups):
            t = file.read_row_group(g, columns=["speaker", "text", "audio"])
            t = t.filter(pc.is_in(t["speaker"], value_set=pc.cast(pa.array(SPEAKERS), t["speaker"].type)))
            for row in t.to_pylist():
                text = re.sub(r"<[^>]*>", " ", row["text"])
                if UNUSABLE.search(row["text"]) or not 3 <= len(text.split()) <= 80:
                    continue
                x = sound(row["audio"]["bytes"])
                if 1 <= len(x) / RATE <= 28:
                    order = int(re.findall(r"\d+", row["audio"]["path"])[-1])
                    found[row["speaker"]].append((order, text, x))
    return {s: [(text, x) for _, text, x in sorted(rows, key=lambda r: r[0])][SKIP_FIRST:SKIP_FIRST + AT_MOST]
            for s, rows in found.items()}


def measure(model: str) -> None:
    from huggingface_hub import hf_hub_download
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    from voiceio.config import ModelConfig
    from voiceio.core.decoders import build_decoder
    from voiceio.learn.metrics import align
    path = hf_hub_download(NORMALIZER, "normalizer.json", revision=NORMALIZER_REV)
    plain = EnglishTextNormalizer(json.loads(Path(path).read_text()))      # numbers, contractions, "um"
    decoder = build_decoder(ModelConfig(name=model, language="en"), lanes=1)
    decoder.decode(np.zeros(RATE, dtype=np.float32), final=True)
    out = {"model": model, "speakers": {}}
    for speaker, rows in recordings().items():
        start = time.monotonic()
        heard = [decoder.decode(x, final=True).text for _, x in rows]
        secs = time.monotonic() - start
        edits = [align(plain(said), plain(text)) for (said, _), text in zip(rows, heard, strict=True)]
        out["speakers"][speaker] = {
            "clips": [[e.ref_words, e.substitutions, e.deletions, e.insertions] for e in edits],
            "audio_secs": sum(len(x) for _, x in rows) / RATE, "secs": secs}
        print(speaker, len(rows), "recordings", flush=True)
    decoder.close()
    print("RESULT " + json.dumps(out), flush=True)


def table(files: list[Path]) -> None:
    results = [json.loads(line.split("RESULT ", 1)[1]) for f in files
               for line in f.read_text().splitlines() if "RESULT {" in line]
    rows = []
    for r in results:
        speakers = [np.array(s["clips"]) for s in r["speakers"].values()]
        rng, draws = np.random.default_rng(0), []
        for _ in range(2000):       # other speakers, and of each other recordings
            n = sum(speakers[k][rng.integers(len(speakers[k]), size=len(speakers[k]))].sum(axis=0)
                    for k in rng.integers(len(speakers), size=len(speakers)))
            draws.append(100 * n[1:].sum() / n[0])
        words, other, missing, added = np.concatenate(speakers).sum(axis=0)
        audio, secs = (sum(s[k] for s in r["speakers"].values()) for k in ("audio_secs", "secs"))
        rows.append((100 * (other + missing + added) / words, r["model"], *np.percentile(draws, [2.5, 97.5]),
                     *(100 * x / words for x in (other, missing, added)), audio / secs))
    print("model,words_wrong_pct,low95,high95,other_word_pct,missing_pct,added_pct,times_realtime")
    for wrong, model, *rest in sorted(rows):
        print(f"{model},{wrong:.1f}," + ",".join(f"{x:.1f}" for x in rest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?")
    p.add_argument("--table", nargs="+", type=Path, metavar="LOG")
    a = p.parse_args()
    if bool(a.model) == bool(a.table):
        p.error("name one model, or --table with the saved outputs")
    table(a.table) if a.table else measure(a.model)
