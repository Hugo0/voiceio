"""The personalization corpus: what was said, what was heard, what is right.

Capture is the existing history + retained recordings (each committed
utterance keeps its audio, the decoder's raw text and the final text). This
module adds the rest under ``$XDG_DATA_HOME/voiceio/learn``:

    labels.jsonl          reference transcripts, newest wins per clip
                          {"audio", "segments": [{"start", "end", "text"}],
                           "source": "teacher:<name>"|"human", "ts"}
    datasets/vNNNN/       frozen train/dev/test splits + manifest.json
    models/<run>/         fine-tuned models (see train.py)
    runs/                 evaluation results

The test split is assigned by a hash of the clip name, so a clip lands in the
same split in every dataset version and is never trained on.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from voiceio import config

SCHEMA = 1
SPLITS = ("train", "dev", "test")


def learn_dir() -> Path:
    return config.data_dir() / "learn"


def labels_path() -> Path:
    return learn_dir() / "labels.jsonl"


# Imported audio lives in the learn dir, out of reach of recording retention.
IMPORT_PREFIX = "import/"


def imports_path() -> Path:
    return learn_dir() / "imports.jsonl"


@dataclass(frozen=True)
class Clip:
    """One retained or imported utterance."""
    audio: str              # name under RECORDINGS_DIR, or "import/…" under learn_dir()
    ts: float
    duration: float
    raw: str                # decoder output (before the text pipeline)
    final: str              # what was committed
    source: str = "desktop"
    stop_press_sample: int | None = None

    @property
    def path(self) -> Path:
        if self.audio.startswith(IMPORT_PREFIX):
            return learn_dir() / self.audio
        return config.RECORDINGS_DIR / self.audio


def _strip_prefix(text: str) -> str:
    # Older history rows kept the voice prefix in the text.
    return text[len("[voice]"):].lstrip() if text.startswith("[voice]") else text


def _rows(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def clips() -> Iterator[Clip]:
    """Every history entry whose recording still exists, then every import."""
    yield from _history_clips()
    for row in _rows(imports_path()):
        clip = Clip(audio=row["audio"], ts=row.get("ts", 0.0),
                    duration=row.get("duration", 0.0), raw="", final="",
                    source=row.get("source", "import"))
        if clip.path.exists():
            yield clip


def _history_clips() -> Iterator[Clip]:
    path = config.HISTORY_PATH
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            name = row.get("audio")
            if not name or not (config.RECORDINGS_DIR / name).exists():
                continue
            final = _strip_prefix(row.get("text", ""))
            yield Clip(
                audio=name, ts=row.get("ts", 0.0), duration=row.get("duration") or 0.0,
                raw=_strip_prefix(row.get("raw") or final), final=final,
                source=row.get("source", "desktop"),
                stop_press_sample=row.get("stop_press_sample"),
            )


# ── labels ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Label:
    """A reference transcript, kept as timed segments: Whisper trains on
    windows of at most 30s, and review edits stay aligned with the audio."""
    audio: str
    segments: tuple[Segment, ...]
    source: str             # "teacher:<model>" or "human"
    ts: float
    language: str | None = None

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())

    @property
    def reviewed(self) -> bool:
        return self.source == "human"

    def to_json(self) -> str:
        payload: dict = {"audio": self.audio, "source": self.source, "ts": self.ts,
                         "segments": [asdict(s) for s in self.segments]}
        if self.language:
            payload["language"] = self.language
        return json.dumps(payload, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> Label:
        d = json.loads(line)
        return cls(d["audio"], tuple(Segment(**s) for s in d["segments"]),
                   d["source"], d["ts"], language=d.get("language"))


def load_labels() -> dict[str, Label]:
    """Latest label per clip; a human label always beats a teacher label."""
    out: dict[str, Label] = {}
    path = labels_path()
    if not path.exists():
        return out
    with open(path, "rb") as f:
        for line in f:
            try:
                lab = Label.from_json(line)
            except (ValueError, TypeError, KeyError):      # cut off, maybe inside a letter
                continue
            prev = out.get(lab.audio)
            if prev is None or lab.reviewed or not prev.reviewed:
                out[lab.audio] = lab
    return out


def add_label(audio: str, segments: list[Segment] | tuple[Segment, ...],
              source: str, *, language: str | None = None) -> Label:
    lab = Label(audio=audio, segments=tuple(segments), source=source, ts=time.time(),
                language=language)
    path = labels_path()
    config.private_dir(path.parent)
    new = not path.exists()
    with open(path, "a+b") as f:
        if f.tell():
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":     # cut off by a power loss: don't lose this label with it
                f.write(b"\n")
        f.write((lab.to_json() + "\n").encode())
    if new:
        config._chmod(path, config._SECURE_FILE)
    return lab


# ── datasets ─────────────────────────────────────────────────────────────

def split_of(audio: str, test_frac: float = 0.1, dev_frac: float = 0.1) -> str:
    """Deterministic split by clip name: stable across dataset versions."""
    h = int(hashlib.sha256(audio.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_frac:
        return "test"
    if h < test_frac + dev_frac:
        return "dev"
    return "train"


# Whisper's encoder sees 30s at most; leave room for segment-edge slop.
MAX_WINDOW_SECS = 28.0


def window_groups(segments: tuple[Segment, ...],
                  max_secs: float = MAX_WINDOW_SECS) -> list[list[Segment]]:
    """Group consecutive segments into training windows of at most `max_secs`.
    A single over-long segment is dropped (its text can't be split safely)."""
    out: list[list[Segment]] = []
    cur: list[Segment] = []
    for seg in segments:
        if seg.end - seg.start > max_secs:
            continue
        if cur and seg.end - cur[0].start > max_secs:
            out.append(cur)
            cur = []
        cur.append(seg)
    if cur:
        out.append(cur)
    return [g for g in out if any(s.text.strip() for s in g)]


def _merge(group: list[Segment]) -> Segment:
    return Segment(group[0].start, group[-1].end, " ".join(s.text.strip() for s in group))


def windows(segments: tuple[Segment, ...], max_secs: float = MAX_WINDOW_SECS) -> list[Segment]:
    """Each window as one segment spanning its parts."""
    return [_merge(g) for g in window_groups(segments, max_secs)]


# Faster than anyone talks: the label doesn't belong to this audio.
_MAX_WORDS_PER_SEC = 6.5


def _suspect_segment(seg: Segment) -> str | None:
    """Teacher output that shouldn't train the model. Training on a filler
    hallucination teaches "silence → Thank you." — the exact failure
    personalization must not reinforce."""
    from voiceio.learn import metrics
    text = seg.text.strip()
    if text.lower() in metrics.HALLUCINATION_MARKERS:
        return "filler hallucination"
    if metrics.count_repetitions(text):
        return "repetition loop"
    # Floor the duration: short segments' timestamps jitter.
    if len(metrics.words(text)) / max(seg.end - seg.start, 0.5) > _MAX_WORDS_PER_SEC:
        return "too many words for the audio"
    return None


def _train_windows(lab: Label, dropped: dict[str, int]) -> list[list[Segment]]:
    """Windows to train on. A suspect teacher segment ends the run it is in:
    windows never span its audio, which may well hold real speech the label
    doesn't describe — training on that would teach the model to drop words.
    Human-reviewed labels are trusted."""
    runs: list[list[Segment]] = [[]]
    for seg in lab.segments:
        reason = None if lab.reviewed else _suspect_segment(seg)
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
            runs.append([])
        else:
            runs[-1].append(seg)
    return [g for run in runs if run for g in window_groups(tuple(run))]


def checked_clips() -> set[str]:
    """Training recordings whose text the user checked and that hold speech."""
    labels = load_labels()
    return {c.audio for c in clips() if (lab := labels.get(c.audio)) is not None and lab.reviewed
            and split_of(c.audio) == "train" and window_groups(lab.segments)}


def missing_audio(dataset: Path) -> bool:
    """Whether retention has deleted recordings this dataset names."""
    return any(not Path(name).exists() for name in
               {row["file_name"] for split in SPLITS for row in read_split(dataset, split)})


def build_dataset(*, reviewed_only: bool = False) -> Path:
    """Freeze labeled clips into a new dataset version. Returns its dir.

    train/dev rows are ≤28s windows {"file_name", "start", "end", "text"} cut
    along label segments; test rows are whole clips (evaluation decodes the
    way dictation does). Audio is referenced by absolute path, never copied.

    `reviewed_only`: train on texts the user checked and nothing else. The test
    keeps every recording: the checked ones alone are those the current model
    got wrong, and any other model would look better on them.
    """
    labels = load_labels()
    rows = {s: [] for s in SPLITS}
    dropped: dict[str, int] = {}
    considered: list[str] = []
    for clip in clips():
        lab = labels.get(clip.audio)
        split = split_of(clip.audio)
        if lab is None or (reviewed_only and split != "test" and not lab.reviewed):
            continue
        considered.append(clip.audio)
        base = {"file_name": str(clip.path), "label_source": lab.source, "source": clip.source}
        if lab.language:
            base["language"] = lab.language
        if split == "test":
            rows[split].append({**base, "start": 0.0, "end": clip.duration,
                                "text": lab.text, "raw": clip.raw})
            continue
        for group in _train_windows(lab, dropped):
            w = _merge(group)
            # Segment times relative to the window: training can then target
            # Whisper's timestamp mode, which is how dictation decodes.
            parts = [[round(p.start - w.start, 2), round(p.end - w.start, 2), p.text.strip()]
                     for p in group if p.text.strip()]
            rows[split].append({**base, "start": w.start, "end": w.end, "text": w.text,
                                "parts": parts})
    root = config.private_dir(learn_dir() / "datasets")
    existing = sorted(p.name for p in root.glob("v[0-9]*"))
    version = f"v{int(existing[-1][1:]) + 1:04d}" if existing else "v0001"
    # Built aside and moved into place whole: a build that is stopped halfway
    # must not become the "latest dataset" that new clips are counted against.
    out = root / version
    tmp = root / f".{version}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for split, items in rows.items():
        (tmp / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    manifest = {
        "schema": SCHEMA, "version": version, "created": time.time(),
        "reviewed_only": reviewed_only,
        "dropped_windows": dropped,
        # Every labeled clip this build looked at, windows or not: what
        # `learn maintain` counts new clips against.
        "clips": sorted(considered),
        "counts": {s: len(v) for s, v in rows.items()},
        "hours": {s: round(sum(r["end"] - r["start"] for r in v) / 3600, 2)
                  for s, v in rows.items()},
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, out)
    return out


def dataset_clips(dataset: Path) -> set[str]:
    """Audio names (as in labels) that `dataset` was built from."""
    manifest = dataset / "manifest.json"
    if manifest.exists():
        recorded = json.loads(manifest.read_text()).get("clips")
        if recorded is not None:
            return set(recorded)
    out = set()
    for split in SPLITS:
        for row in read_split(dataset, split):
            out.add(audio_name(row))
    return out


def audio_name(row: dict) -> str:
    """A dataset row's recording, named as in labels."""
    path = Path(row["file_name"])
    try:
        return str(path.relative_to(learn_dir()))
    except ValueError:
        return path.name


def _datasets() -> list[Path]:
    root = learn_dir() / "datasets"
    return sorted(root.glob("v[0-9]*")) if root.exists() else []


def latest_dataset() -> Path | None:
    return next(reversed(_datasets()), None)


def reviewed_only(dataset: Path) -> bool:
    """Whether it was built to train on checked texts alone."""
    with contextlib.suppress(OSError, ValueError, AttributeError):
        return bool(json.loads((dataset / "manifest.json").read_text()).get("reviewed_only"))
    return False


def latest_checked_dataset() -> Path | None:
    return next((ds for ds in reversed(_datasets()) if reviewed_only(ds)), None)


def read_split(dataset: Path, split: str) -> list[dict]:
    path = dataset / f"{split}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
