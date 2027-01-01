"""The test recordings, and which of their texts can be trusted.

A new model is judged against these texts. One that only the labeling model
wrote proves little: the new model learned from that same labeling model, so
copying its mistakes would look like getting better. On public recordings of
other voices that is no detail: the labeling model was wrong more often than
the model it taught.

A text counts as checked when the user reviewed it, or when the labeling model
and the live decode, two different models, heard the same words. Both kinds are
needed: with only the corrected ones, a new model would be judged on exactly
the recordings where the current one did badly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from voiceio.learn import metrics
from voiceio.learn.store import Label, audio_name, clips, load_labels, read_split


def contains(seg_words: list[str], live_words: list[str], tolerance: float) -> bool:
    """Whether the segment's words occur (nearly, within `tolerance` of its
    words) contiguously in the live text."""
    n = len(seg_words)
    if not n:
        return True
    best = 0.0
    for i in range(0, max(1, len(live_words) - n + 1)):
        window = live_words[i:i + n]
        match = sum(a == b for a, b in zip(seg_words, window)) / n
        best = max(best, match)
        if best >= 1 - tolerance:
            return True
    return False


def disputed(label: Label, raw: str) -> list[int]:
    """The segments a person has to check before `label` is a reference."""
    if label.reviewed:
        return []
    live, every = metrics.words(raw), list(range(len(label.segments)))
    if not live:        # an import: nobody else heard it
        return every
    # Word for word: a reference can't skip "kalchi" vs "Kalshi" in an
    # otherwise matching sentence.
    differ = [i for i in every if not contains(metrics.words(label.segments[i].text), live, 0.0)]
    # All of it was heard live, and more besides: which words are missing?
    return differ or ([] if metrics.words(label.text) == live else every)


def rows(dataset: Path) -> list[dict]:
    """The test recordings that still exist, with the newest text of each (the
    user may have checked it since the dataset was built) and `checked`. An
    unchecked one that left the history is gone: no reviewer can show it."""
    labels, listed, out = load_labels(), {c.audio for c in clips()}, []
    for row in read_split(dataset, "test"):
        if not Path(row["file_name"]).exists():     # deleted by retention since
            continue
        lab = labels.get(audio_name(row))
        human = row.get("label_source") == "human"
        if lab is not None and (lab.reviewed or not human):
            if not lab.reviewed and not metrics.words(lab.text):
                continue    # the labeling model heard nothing: no text to check
            row |= {"text": lab.text, "label_source": lab.source}
            checked = not disputed(lab, row.get("raw", ""))
        else:
            checked = human
        if not checked and audio_name(row) not in listed:
            continue
        out.append(row | {"checked": checked})
    return out


def texts_id(rows: list[dict]) -> str:
    """Names a set of reference texts, and which are checked, without showing
    them: scores against other texts can't be compared."""
    texts = sorted((Path(r["file_name"]).name, r["text"], r["checked"]) for r in rows)
    return hashlib.sha256(json.dumps(texts).encode()).hexdigest()[:12]
