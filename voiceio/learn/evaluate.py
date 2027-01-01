"""Score a decoder on the user's held-out clips.

Compares each test clip's decode to its reference label: WER, vocabulary-term
recall (the number personalization is meant to move), repetition loops,
failures and speed. Two modes:

    offline    one final-quality decode per clip — fast, isolates the model
    streaming  replays the clip in real time through StreamingSession exactly
               as dictation runs it (interims, freeze cuts, tail decode at
               stop) and also measures stop→text, the wait a user feels

`pipeline_audit` needs no decoding: it scores what each text stage did to
dictations already in history — does a stage move the text toward what was
said, or away from it?

Results are saved under learn/runs/ so models can be compared over time.
"""
from __future__ import annotations

import collections
import difflib
import hashlib
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from voiceio.core.decoders.base import Bias, Decoder
from voiceio.learn import metrics, testset
from voiceio import config
from voiceio.learn.store import learn_dir
from voiceio.learn.teacher import load_wav


@dataclass
class EvalResult:
    decoder: str
    dataset: str
    clips: int = 0
    audio_secs: float = 0.0
    decode_secs: float = 0.0
    ref_words: int = 0
    errors: int = 0
    terms_spoken: int = 0
    terms_recalled: int = 0
    repetitions: int = 0
    failures: int = 0
    gold: int = 0           # clips whose reference a human verified
    unchecked: int = 0      # clips whose reference only the labeling model heard (testset)
    texts: str = ""         # which reference texts these are (testset.texts_id)
    mode: str = "offline"
    waits: list[float] = field(default_factory=list)   # streaming: stop→text
    per_clip: list[dict] = field(default_factory=list)
    vocabulary: str = ""    # which word list `terms_*` counted (terms_id)

    @property
    def wer(self) -> float:
        return self.errors / self.ref_words if self.ref_words else 0.0

    @property
    def term_recall(self) -> float:
        return self.terms_recalled / self.terms_spoken if self.terms_spoken else 0.0

    @property
    def rtf(self) -> float:
        return self.audio_secs / self.decode_secs if self.decode_secs else 0.0

    def wait_summary(self) -> str:
        if not self.waits:
            return ""
        p90 = statistics.quantiles(self.waits, n=10, method="inclusive")[-1] if len(self.waits) > 1 else self.waits[0]
        return (f"stop→text median {statistics.median(self.waits):.2f}s  p90 {p90:.2f}s  "
                f"max {max(self.waits):.2f}s")

    def summary(self) -> str:
        wait = f"\n  {self.wait_summary()}" if self.waits else ""
        return self._scores() + wait

    def _scores(self) -> str:
        base = (f"{self.decoder}: WER {self.wer:.1%}  vocab recall {self.term_recall:.1%} "
                f"({self.terms_recalled}/{self.terms_spoken})  loops {self.repetitions}  "
                f"failures {self.failures}  {self.rtf:.1f}x realtime  "
                f"[{self.clips} clips, {self.gold} human-verified]")
        sources = sorted({c.get("source") for c in self.per_clip if c.get("source")})
        if len(sources) > 1:
            parts = []
            for src in sources:
                rows = [c for c in self.per_clip if c.get("source") == src]
                rw = sum(c["ref_words"] for c in rows)
                err = sum(c["errors"] for c in rows)
                sp = sum(c["terms"][0] for c in rows)
                rc = sum(c["terms"][1] for c in rows)
                w = err / rw if rw else 0.0
                tr = f", vocab {rc / sp:.0%}" if sp else ""
                parts.append(f"{src} ({len(rows)}): WER {w:.1%}{tr}")
            base += "\n  by source: " + "  |  ".join(parts)
        return base


def evaluate(decoder: Decoder, dataset: Path, *, bias: Bias = Bias(),
             terms: list[str] = (), limit: int | None = None,
             streaming: bool = False, freeze_secs: float = 8.0,
             speed: float = 1.0) -> EvalResult:
    rows = testset.rows(dataset)[:limit]
    res = EvalResult(decoder=decoder.name, dataset=dataset.name,
                     mode="streaming" if streaming else "offline", vocabulary=terms_id(terms),
                     texts=testset.texts_id(rows))
    for row in rows:
        audio = load_wav(Path(row["file_name"]))
        t0 = time.monotonic()
        try:
            if streaming:
                hyp, wait = _replay(decoder, audio, bias, freeze_secs, speed)
                res.waits.append(wait)
            else:
                hyp = decoder.decode(audio, final=True, bias=bias).text
        except Exception:  # noqa: BLE001 — a crash is a result, not an abort
            res.failures += 1
            continue
        dt = time.monotonic() - t0
        a = metrics.align(row["text"], hyp)
        spoken, recalled = metrics.term_hits(row["text"], hyp, list(terms))
        res.clips += 1
        res.gold += row.get("label_source") == "human"
        res.unchecked += not row["checked"]
        res.audio_secs += len(audio) / 16000
        res.decode_secs += dt
        res.ref_words += a.ref_words
        res.errors += a.errors
        res.terms_spoken += spoken
        res.terms_recalled += recalled
        res.repetitions += metrics.count_repetitions(hyp)
        clip = {"file": Path(row["file_name"]).name, "source": row.get("source", "desktop"),
                "wer": round(a.wer, 4),
                "errors": a.errors, "ref_words": a.ref_words,
                "terms": [spoken, recalled], "secs": round(dt, 2)}
        if streaming:
            clip["wait"] = round(res.waits[-1], 2)
        res.per_clip.append(clip)
    return res


def terms_id(terms) -> str:
    """Names a word list without showing it."""
    return hashlib.sha256("\n".join(sorted(terms)).encode()).hexdigest()[:12]


_CHUNK = 1600  # 100 ms, the size real capture delivers


def _replay(decoder: Decoder, audio, bias: Bias, freeze_secs: float,
            speed: float) -> tuple[str, float]:
    """Feed `audio` through a StreamingSession as if spoken; press stop at the
    end. Returns (final raw text, seconds from stop to final text)."""
    from voiceio.audio_source import PushAudioSource
    from voiceio.core.pipeline import Pipeline
    from voiceio.streaming import StreamingSession
    from voiceio.typers.collecting import CollectingTyper

    source = PushAudioSource(16000)
    session = StreamingSession(decoder, CollectingTyper(), source, pipeline=Pipeline([]),
                               freeze_secs=freeze_secs, bias=bias)
    session.start()
    for i in range(0, len(audio), _CHUNK):
        source.feed(audio[i:i + _CHUNK])
        time.sleep(_CHUNK / 16000 / speed)
    source.close()
    t0 = time.monotonic()
    text = session.stop(source.get_audio_so_far())
    return text, time.monotonic() - t0


def as_dict(result: EvalResult) -> dict:
    """What `save` writes and `latest` reads back; `promotion_verdict` takes
    this too, so a run judged right away has the same evidence as a saved one."""
    data = asdict(result) | {"wer": result.wer, "term_recall": result.term_recall,
                             "rtf": result.rtf, "metrics": metrics.METRICS_VERSION}
    if result.waits:
        data["stop_to_text_median"] = statistics.median(result.waits)
    return data


def save(result: EvalResult, model: str = "") -> Path:
    """`model`: the `[model] name` that was scored; `latest_run` tells two
    fine-tunes apart by it when their folders are named alike."""
    runs = config.private_dir(learn_dir() / "runs")
    now = time.time()   # to the microsecond: two short evals can share a second
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    path = runs / f"eval-{stamp}-{int(now % 1 * 1e6):06d}.json"
    data = as_dict(result) | ({"model": _identity(model)} if model else {})
    tmp = path.with_name(f".{path.name}.tmp")   # whole or not at all: runs are reused
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)
    return path


def _local_path(model: str) -> Path | None:
    """Where a `[model] name` points on this disk; None for a catalog name or repo id."""
    raw = model.removeprefix("sherpa:").removeprefix("cohere:")
    try:
        path = Path(raw).expanduser()
        return path.resolve() if path.is_absolute() or path.exists() else None
    except (OSError, RuntimeError):
        return None


def _identity(model: str) -> str:
    path = _local_path(model)
    return str(path) if path else model


def _label(model: str, beam: int, decoding: str | None) -> set[str]:
    """The names a decoder for `model` may give itself (`Decoder.name`)."""
    from voiceio.core.decoders.catalog import runtime_of, sherpa_label
    runtime = runtime_of(model)
    if runtime == "cohere":
        from voiceio.core.decoders.cohere import resolve_source
        return {resolve_source(model)[1]}
    if runtime != "sherpa-onnx":
        return {f"faster-whisper:{model}" + (f"@beam{beam}" if beam != 5 else "")}
    from voiceio.core.decoders.catalog import is_sherpa_cohere
    from voiceio.core.decoders.sherpa import GREEDY, MBS, features
    label = "sherpa:" + sherpa_label(model)
    names = {MBS: label, GREEDY: f"{label}@{GREEDY}"}
    if decoding is None:
        return set(names.values())
    if is_sherpa_cohere(model):
        return {label}
    return {names[decoding or (MBS if features().length_reward else GREEDY)]}


def latest(model: str, dataset: str, mode: str = "offline", beam: int = 5,
           decoding: str | None = None, complete: bool = False,
           vocabulary: str = "") -> dict | None:
    """The newest saved run of `model` (a `[model] name`) on `dataset` scored
    by the current metrics, or None. `beam` is Whisper's beam width, `decoding`
    `[model] decoding` for a Parakeet model (None: scored either way).
    `complete`: only a run that decoded every test clip; a promotion takes no
    other (`learn eval --limit` saves a partial one, a crashed decode too).
    `vocabulary`: only a run that counted this word list (terms_id)."""
    found = latest_run(model, dataset, mode, beam, decoding, complete, vocabulary)
    return found[1] if found else None


def latest_run(model: str, dataset: str, mode: str = "offline", beam: int = 5,
               decoding: str | None = None, complete: bool = False,
               vocabulary: str = "") -> tuple[Path, dict] | None:
    """`latest()` with the file it came from (its name holds the run's time)."""
    runs = learn_dir() / "runs"
    want = _label(model, beam, decoding)
    path_of, models = _local_path(model), (learn_dir() / "models").resolve()
    rows = testset.rows(learn_dir() / "datasets" / dataset) if complete else []
    clips, texts = {Path(row["file_name"]).name for row in rows}, testset.texts_id(rows)
    for path in sorted(runs.glob("eval-*.json"), reverse=True) if runs.exists() else []:
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (data.get("decoder", "").removesuffix("+draft") not in want
                or data.get("dataset") != dataset or data.get("mode", "offline") != mode
                or data.get("metrics", 1) != metrics.METRICS_VERSION):
            continue
        if vocabulary and data.get("vocabulary") != vocabulary:
            continue
        if "model" in data:
            if data["model"] != _identity(model):
                continue
        # Saved before 1.27.0: the folder's name alone. Good enough to show for
        # a run of our own, never to promote on.
        elif path_of and not data["decoder"].startswith("faster-whisper:") \
                and (complete or not path_of.is_relative_to(models)):
            continue
        if complete and (data.get("failures", 0) or data.get("texts") != texts
                         or {c["file"] for c in data.get("per_clip", [])} != clips):
            continue
        return path, data
    return None


# Fewer held-out clips than this can't tell a better model from luck.
MIN_EVAL_CLIPS = 5

# A fine-tune may trade a hair of WER for better vocabulary recall, not for nothing.
WER_SLACK = 0.002

# A switch nobody looks at needs more: this many clips, and a WER change whose
# whole 90% interval is on the good side. On 10 clips a model that is a sixth
# worse still wins one try in four, and every retrain is another try.
MIN_AUTO_CLIPS = 30

# A model this much slower, and slower than this many times realtime, is felt
# after every dictation.
SLOWER, SLOW = 2, 10


def paired(candidate: dict, current: dict, *, n_boot: int = 2000) -> dict | None:
    """Clip-by-clip comparison of two runs on the same clips: how many got
    better or worse, and a bootstrap 90% interval for the change in WER (every
    word counts the same, as in the verdict). On a few dozen clips an average
    can move by luck; this says how much the difference can be trusted."""
    import numpy as np
    before = {c["file"]: c for c in current.get("per_clip", [])}
    pairs = [(c, before[c["file"]]) for c in candidate.get("per_clip", []) if c["file"] in before]
    if len(pairs) < 5:
        return None
    words = np.array([c.get("ref_words", 1) for c, _ in pairs], dtype=float)
    diffs = np.array([c["errors"] - b["errors"] if "errors" in c and "errors" in b
                      else (c["wer"] - b["wer"]) * n for (c, b), n in zip(pairs, words)])
    if not words.sum():
        return None
    picks = np.random.default_rng(0).integers(len(pairs), size=(n_boot, len(pairs)))
    boots = diffs[picks].sum(axis=1) / np.maximum(words[picks].sum(axis=1), 1)
    lo, hi = np.percentile(boots, [5, 95])
    return {"clips": len(diffs), "better": int((diffs < 0).sum()),
            "worse": int((diffs > 0).sum()), "mean": float(diffs.sum() / words.sum()),
            "lo": float(lo), "hi": float(hi)}


def _no_comparison(candidate: dict, current: dict) -> str:
    """Why the two scores can't be compared at all, or ""."""
    clips, before = candidate.get("clips", 0), current.get("clips", 0)
    failed, failed_before = candidate.get("failures", 0), current.get("failures", 0)
    if failed or failed_before or clips != before or clips < MIN_EVAL_CLIPS:
        return f"{clips} clips ({failed} failed) vs {before} ({failed_before} failed)"
    files = [{c["file"] for c in run.get("per_clip", [])} for run in (candidate, current)]
    if all(files) and files[0] != files[1]:
        return "scored on different clips"
    if candidate.get("texts") != current.get("texts"):
        return "test texts were corrected between the two"
    if not candidate.get("ref_words", 1) or not current.get("ref_words", 1):
        return "the test clips have no words"
    return ""


def _much_slower(candidate: dict, current: dict) -> bool:
    speed = candidate.get("rtf") or 0
    return bool(speed) and speed < SLOW and speed * SLOWER < (current.get("rtf") or 0)


def checking_decides(candidate: dict, current: dict) -> bool:
    """Whether a candidate that failed `promotion_verdict` may still be the
    better one: judged by texts nobody checked, a model that learned the truth
    is marked wrong where the labeling model and the current one err alike."""
    return bool(candidate.get("unchecked", 0) and not _no_comparison(candidate, current)
                and not _much_slower(candidate, current)
                and candidate["repetitions"] <= current["repetitions"])


def promotion_verdict(candidate: dict, current: dict) -> tuple[bool, str]:
    """Is `candidate` at least as good as `current` on the same clips?

    No verdict without evidence: too few clips, different clips, or a clip
    the candidate failed to decode at all (a crashed decode scores 0% WER)."""
    rows = [("WER", current["wer"], candidate["wer"], "{:.1%}"),
            ("vocab recall", current["term_recall"], candidate["term_recall"], "{:.1%}"),
            ("loops", current["repetitions"], candidate["repetitions"], "{}")]
    table = "\n".join(f"  {name:<13} {fmt.format(a):>8} → {fmt.format(b):<8}"
                      for name, a, b, fmt in rows)
    speed, before_speed = candidate.get("rtf") or 0, current.get("rtf") or 0
    if speed and before_speed:
        table += f"\n  {'speed':<13} {f'{before_speed:.1f}x':>8} → {speed:.1f}x realtime"
    p = paired(candidate, current)
    if p:
        table += (f"\n  per clip: {p['better']} better, {p['worse']} worse of {p['clips']}; "
                  f"WER change {p['mean']:+.1%} (90% interval {p['lo']:+.1%} … {p['hi']:+.1%})")
        if p["lo"] < 0 < p["hi"]:
            table += "\n  (the interval spans zero: the WER difference may be luck)"
    if why := _no_comparison(candidate, current):
        return False, f"{table}\n  not enough evidence: {why}"
    if _much_slower(candidate, current):
        return False, table + "\n  much slower: you would wait after every dictation"
    names = candidate["term_recall"] - current["term_recall"]
    ok = (names >= 0 and candidate["wer"] <= current["wer"] + (WER_SLACK if names > 0 else 0)
          and candidate["repetitions"] <= current["repetitions"])
    if ok and (open_ := candidate.get("unchecked", 0)):
        table += (f"\n  no proof yet: {open_} of the {candidate['clips']} test texts are only what the labeling model "
                  "heard, and the new model learned from it")
    return ok, table


def not_sure_enough(candidate: dict, current: dict) -> str:
    """Why a candidate that passed `promotion_verdict` isn't switched to
    without asking, or ""."""
    if candidate.get("unchecked", 0):
        return f"{candidate['unchecked']} test texts are not checked"
    p = paired(candidate, current)
    if not p or p["clips"] < MIN_AUTO_CLIPS:
        return f"only {p['clips'] if p else 0} test clips, {MIN_AUTO_CLIPS} needed"
    gained = candidate["term_recall"] > current["term_recall"]
    if p["hi"] > WER_SLACK if gained else p["hi"] >= 0:     # a tie is no reason to switch
        return "the difference may be luck"
    return ""


# ── text pipeline audit ──────────────────────────────────────────────────

@dataclass
class StageScore:
    name: str
    errors: int = 0
    changed: int = 0        # clips this stage altered
    better: int = 0         # … moving the text closer to the reference
    worse: int = 0
    # Exact token edits, case and punctuation included — WER ignores both, so
    # "claude.ai" → "claude. Ai" only shows up here.
    edits: collections.Counter = field(default_factory=collections.Counter)


@dataclass
class PipelineAudit:
    clips: int = 0
    ref_words: int = 0
    raw_errors: int = 0
    stages: list[StageScore] = field(default_factory=list)
    committed: StageScore = field(default_factory=lambda: StageScore("committed"))

    def summary(self) -> str:
        if not self.ref_words:
            return "no labeled clips with a live decode yet — `voiceio learn label` first"
        wer = lambda e: f"{e / self.ref_words:6.1%}"  # noqa: E731
        lines = [f"{self.clips} dictations, scored against their reference labels",
                 f"  {'decoder output':<22} WER {wer(self.raw_errors)}"]
        for st in [*self.stages, self.committed]:
            label = ("what was committed" if st is self.committed else f"+ {st.name}")
            lines.append(f"  {label:<22} WER {wer(st.errors)}   changed {st.changed:>3}: "
                         f"{st.better} closer, {st.worse} further")
            if st is not self.committed:
                lines += [f"      {n}× {a!r} → {b!r}" for (a, b), n in st.edits.most_common(3)]
        lines.append("  (\"what was committed\" also includes stages that ran then but not "
                     "locally now: cloud postcorrect, LLM cleanup, older versions)")
        return "\n".join(lines)


def pipeline_audit(clips, labels: dict, pipeline) -> PipelineAudit:
    """Score each local stage of `pipeline` on history's raw decodes, then the
    text that was actually committed — against the reference labels."""
    from voiceio.core.pipeline import StageContext
    ctx = StageContext(final=True)
    audit = PipelineAudit(stages=[StageScore(s.name) for s in pipeline.stages])
    for clip in clips:
        lab = labels.get(clip.audio)
        if lab is None or not clip.raw:
            continue
        ref = lab.text
        audit.clips += 1
        audit.ref_words += len(metrics.words(ref))
        text, errors = clip.raw, metrics.align(ref, clip.raw).errors
        audit.raw_errors += errors
        for stage, score in zip(pipeline.stages, audit.stages):
            result = stage(text, ctx)
            new = text if result.abort else result.text
            new_errors = metrics.align(ref, new).errors
            _tally(score, text, new, errors, new_errors)
            text, errors = new, new_errors
        committed = metrics.align(ref, clip.final).errors
        _tally(audit.committed, text, clip.final, errors, committed)
    return audit


def _tally(score: StageScore, before: str, after: str, e_before: int, e_after: int) -> None:
    score.errors += e_after
    if after.strip() != before.strip():
        score.changed += 1
        score.better += e_after < e_before
        score.worse += e_after > e_before
        a, b = before.split(), after.split()
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
            if tag != "equal":
                score.edits[(" ".join(a[i1:i2])[-40:], " ".join(b[j1:j2])[-40:])] += 1
