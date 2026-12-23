"""Public test sets for the speech-model comparison, the same clips for every model.

    python data.py en|eu|world OUT

en: LibriSpeech test-clean and test-other (CC BY 4.0) with the cased,
punctuated text of LibriSpeech-PC (CC BY 4.0), a noisy copy, a set of
sentences with rare names, 5/15/40 s dictations, FLEURS dev en_us, and
DisfluencySpeech test (Apache-2.0): acted informal speech with its fillers.
eu, world: FLEURS dev (CC BY 4.0), 100 clips per language.
"""
import csv
import io
import json
import random
import re
import subprocess
import sys
import tarfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000
HF = "https://huggingface.co/datasets/"
FLEURS = HF + "google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data"
DISFLUENT = HF + "amaai-lab/DisfluencySpeech/resolve/b7da294fe3a70dd96df6640893f2a5dfc2c87638/data/test-00000-of-00001.parquet"
SLR = ("https://www.openslr.org", "https://openslr.elda.org")
EU = dict(bg="bg_bg", hr="hr_hr", cs="cs_cz", da="da_dk", nl="nl_nl", et="et_ee", fi="fi_fi",
          fr="fr_fr", de="de_de", el="el_gr", hu="hu_hu", it="it_it", lv="lv_lv", lt="lt_lt",
          mt="mt_mt", pl="pl_pl", pt="pt_br", ro="ro_ro", sk="sk_sk", sl="sl_si", es="es_419",
          sv="sv_se", ru="ru_ru", uk="uk_ua")
WORLD = dict(zh="cmn_hans_cn", ja="ja_jp", ko="ko_kr", ar="ar_eg", hi="hi_in", vi="vi_vn",
             tr="tr_tr", th="th_th", id="id_id")
N = 100


def get(urls, dest):
    urls = [urls] if isinstance(urls, str) else list(urls)
    for i in range(8):
        r = subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(dest), urls[i % len(urls)]])
        if r.returncode == 0:
            return dest
        time.sleep(10 * (i + 1))
    raise SystemExit(f"cannot download {urls[0]}")


def save(out, name, rows):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "refs.jsonl", "w") as f:
        for r in rows:
            sf.write(d / f"{r['id']}.flac", r.pop("pcm"), RATE, subtype="PCM_16")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), "clips", round(sum(r["secs"] for r in rows)), "s", flush=True)


def row(i, lang, text, pcm, **kw):
    return dict(id=i, lang=lang, text=text, secs=round(len(pcm) / RATE, 2), pcm=pcm, **kw)


def fleurs(out, lang, code):
    tmp = out / f".{code}.tar.gz"
    tsv = get(f"{FLEURS}/{code}/dev.tsv", out / f".{code}.tsv").read_text(encoding="utf-8")
    rows = list(csv.reader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE))
    random.Random(1).shuffle(rows)
    seen, first, more = set(), [], []
    for r in rows:   # one reading of each sentence first, then second readings
        (more if r[0] in seen else first).append(r)
        seen.add(r[0])
    want = {r[1]: r for r in (first + more)[:N]}
    get(f"{FLEURS}/{code}/audio/dev.tar.gz", tmp)
    got = []
    with tarfile.open(tmp, "r:gz") as t:
        for m in t:
            name = Path(m.name).name
            if m.isfile() and name in want:
                pcm, rate = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32")
                assert rate == RATE and pcm.ndim == 1
                got.append(row(Path(name).stem, lang, want[name][3], pcm, raw=want[name][2]))
    tmp.unlink()
    (out / f".{code}.tsv").unlink()
    got.sort(key=lambda r: r["id"])
    save(out, f"fleurs-{lang}", got)


def disfluent(out):
    import pyarrow.parquet as pq
    import soxr
    p = get(DISFLUENT, out / ".d.parquet")
    rows = []
    for i, r in enumerate(pq.read_table(p).to_pylist()):
        pcm, rate = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        pcm = soxr.resample(pcm, rate, RATE).astype(np.float32)
        if len(pcm) >= 2 * RATE:
            rows.append(row(f"d{i:03d}", "en", r["transcript_a"], pcm, clean=r["transcript_c"]))
    p.unlink()
    save(out, "disfluent", rows[:150])


def libri(out):
    work = out / ".work"
    work.mkdir(parents=True, exist_ok=True)
    get([s + "/resources/145/manifests.tar.gz" for s in SLR], work / "m.tar.gz")
    text, lower, upper = {}, Counter(), Counter()
    with tarfile.open(work / "m.tar.gz") as t:
        for m in t:
            if not m.name.endswith(".json"):
                continue
            for line in t.extractfile(m).read().decode().splitlines():
                d = json.loads(line)
                if "test-" in m.name:
                    text[Path(d["audio_filepath"]).stem] = d["text"]
                for w in re.findall(r"[A-Za-z]+", d["text"]):
                    (upper if w[0].isupper() else lower)[w.lower()] += 1
    sets = {}
    for part in ("test-clean", "test-other"):
        get([s + f"/resources/12/{part}.tar.gz" for s in SLR], work / "a.tar.gz")
        clips = {}
        with tarfile.open(work / "a.tar.gz") as t:
            for m in t:
                if m.name.endswith(".flac") and Path(m.name).stem in text:
                    pcm, _ = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32")
                    clips[Path(m.name).stem] = pcm
        sets[part] = clips
        print(part, len(clips), flush=True)
    rng = random.Random(1)
    pick = {}
    for part, clips in sets.items():
        names = sorted(k for k, v in clips.items() if 2 * RATE <= len(v) <= 20 * RATE)
        pick[part] = sorted(rng.sample(names, 150))
        save(out, part, [row(k, "en", text[k], clips[k]) for k in pick[part]])

    # Noise: six other readers talking at once, 5 dB below the speech.
    clean = sets["test-clean"]
    pool, noisy = sorted(clean), []
    for k in rng.sample(pick["test-clean"], 100):
        pcm = clean[k]
        babble = np.zeros(len(pcm), np.float32)
        others = [o for o in pool if o.split("-")[0] != k.split("-")[0]]
        for o in rng.sample(others, 6):
            x = np.resize(clean[o], len(pcm))
            babble += x / (np.sqrt(np.mean(x ** 2)) + 1e-9)
        gain = np.sqrt(np.mean(pcm ** 2)) / np.sqrt(np.mean(babble ** 2)) * 10 ** (-5 / 20)
        mix = pcm + babble * gain
        noisy.append(row(k, "en", text[k], mix / max(1.0, np.abs(mix).max() / 0.99)))
    save(out, "noisy-5db", noisy)

    # Rare names: capitalised inside a sentence, never written in lower case in
    # the whole corpus, at most 60 times in its 1000 hours.
    def names_in(s):
        found = re.findall(r"(?<=[a-z,;] )([A-Z][a-z]{3,})(?:'s)?\b", s)
        return [w for w in found if not lower[w.lower()] and upper[w.lower()] <= 60]
    both = {**sets["test-clean"], **sets["test-other"]}
    cand = sorted(k for k, v in both.items() if names_in(text[k]) and 2 * RATE <= len(v) <= 20 * RATE)
    rng.shuffle(cand)
    used, chosen = Counter(), []
    for k in cand:   # no name more than 3 times, so one book does not decide the score
        ns = set(names_in(text[k]))
        if all(used[n] < 3 for n in ns) and len(chosen) < 120:
            chosen.append(k)
            used.update(ns)
    save(out, "names", [row(k, "en", text[k], both[k], names=names_in(text[k])) for k in sorted(chosen)])
    wanted = sorted(used)
    others = sorted({n for k in cand for n in names_in(text[k])} - set(wanted))
    train = sorted(w.capitalize() for w, c in upper.items()
                   if not lower[w] and 5 <= c <= 60 and len(w) >= 4 and w.capitalize() not in used)
    distract = (others + rng.sample(train, 400))[:max(0, 200 - len(wanted))]
    vocab = wanted + distract
    rng.shuffle(vocab)
    (out / "names" / "vocab.json").write_text(json.dumps(dict(vocab=vocab, spoken=wanted)))
    print("names:", len(wanted), "spoken,", len(vocab), "in the list", flush=True)

    # Dictations of about 5, 15 and 40 s: consecutive sentences of one reader.
    chapters = {}
    for k in sorted(clean):
        chapters.setdefault(k.rsplit("-", 1)[0], []).append(k)
    keys, takes, i = sorted(chapters), [], 0
    rng.shuffle(keys)
    for key in keys:
        want = (5, 15, 40)[i % 3]
        parts, words, secs = [], [], 0.0
        for k in chapters[key]:
            if parts and secs + len(clean[k]) / RATE > want * 1.15:
                break
            parts += [clean[k], np.zeros(int(0.4 * RATE), np.float32)]
            words.append(text[k])
            secs += len(clean[k]) / RATE + 0.4
        if want * 0.85 <= secs <= want * 1.15:
            takes.append(row(f"{want:02d}s-{key}", "en", " ".join(words), np.concatenate(parts[:-1]), want=want))
            i += 1
        if len(takes) == 12:
            break
    save(out, "dictations", takes)
    subprocess.run(["rm", "-rf", str(work)], check=True)


if __name__ == "__main__":
    which, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if which == "en":
        libri(out)
        disfluent(out)
        fleurs(out, "en", "en_us")
    else:
        with ThreadPoolExecutor(5) as ex:
            list(ex.map(lambda kv: fleurs(out, *kv), (EU if which == "eu" else WORLD).items()))
