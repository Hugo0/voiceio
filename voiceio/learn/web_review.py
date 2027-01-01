"""Local web UI for reviewing teacher transcripts (`voiceio learn review --web`).

Serves a zero-dependency single-page app strictly on 127.0.0.1 that highlights
live-vs-teacher word diffs and vocabulary/corrections matches, plays targeted
audio snippets around each disputed word via HTTP Range + Web Audio waveform,
and writes approved human labels back through `voiceio.learn.store.add_label`.
"""
from __future__ import annotations

import difflib
import http.cookies
import importlib.resources
import json
import mimetypes
import os
import re
import secrets
import threading
import urllib.parse
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from voiceio import config
from voiceio.corrections import CorrectionDict
from voiceio.learn import metrics, review, store
from voiceio.learn.store import Clip, Label, Segment
from voiceio.vocabulary import VocabularyLoader
from voiceio.wordfreq import is_common, levenshtein

_WORD_RE = metrics._WORD
_SINGLE_SPELLING = {k: v for k, v in metrics._SPELLING.items() if " " not in v}


@dataclass(frozen=True)
class _Tok:
    text: str
    norm: str
    start: int
    end: int


def _tokenize(text: str) -> list[_Tok]:
    out: list[_Tok] = []
    for m in _WORD_RE.finditer(text):
        raw = m.group(0)
        low = raw.lower()
        out.append(_Tok(raw, _SINGLE_SPELLING.get(low, low), m.start(), m.end()))
    return out


def _interp_time(seg: Segment, char_start: int, char_end: int) -> tuple[float, float]:
    """Estimate [start, end] seconds for a character range inside `seg`."""
    total = max(len(seg.text), 1)
    dur = max(seg.end - seg.start, 0.05)
    t0 = seg.start + (max(0, char_start) / total) * dur
    t1 = seg.start + (min(total, max(char_end, char_start)) / total) * dur
    if t1 <= t0:
        t1 = min(seg.end, t0 + 0.15)
    return round(t0, 3), round(max(t0, t1), 3)


def _collapse_spaces(text: str) -> str:
    return re.sub(r"[\s_-]+", "", text.lower())


class _TermIndex:
    """Fast lookup for exact vocabulary matches, near-misses, and corrections."""

    def __init__(self, terms: list[str], corrections: dict[str, str]):
        # Preserve original casing of vocabulary terms; deduplicate case-insensitively.
        seen: dict[str, str] = {}
        for t in terms:
            cleaned = t.strip()
            if cleaned and cleaned.lower() not in seen:
                seen[cleaned.lower()] = cleaned
        self.terms: list[str] = list(seen.values())
        self.by_lower: dict[str, str] = seen
        self.by_collapsed: dict[str, str] = {
            _collapse_spaces(t): t for t in self.terms if len(_collapse_spaces(t)) >= 4
        }
        self.multi_word: list[tuple[tuple[str, ...], str]] = []
        for t in self.terms:
            ws = tuple(metrics.words(t))
            if len(ws) > 1:
                self.multi_word.append((ws, t))
        self.multi_word.sort(key=lambda pair: len(pair[0]), reverse=True)

        self.corrections_by_wrong: dict[str, str] = {}
        for wrong, right in corrections.items():
            wl, rt = wrong.strip().lower(), right.strip()
            if wl and rt and wl != rt.lower():
                self.corrections_by_wrong[wl] = rt
        self.correction_targets: set[str] = {
            r.lower() for r in self.corrections_by_wrong.values()
        }

    def suggest(
        self,
        candidates: list[str],
        *,
        exclude: set[str] | None = None,
        limit: int = 3,
    ) -> list[dict[str, str]]:
        """Return ranked correction/vocabulary suggestions for candidate texts."""
        excluded = exclude or set()
        scored: dict[str, tuple[float, str]] = {}

        def _add(term: str, score: float, source: str) -> None:
            if not term or term in excluded:
                return
            prev = scored.get(term)
            if prev is None or score > prev[0]:
                scored[term] = (score, source)

        for raw in candidates:
            cleaned = raw.strip()
            if not cleaned:
                continue
            low = cleaned.lower()
            if low in self.corrections_by_wrong:
                _add(self.corrections_by_wrong[low], 3.0, "correction")
            if low in self.by_lower:
                _add(self.by_lower[low], 2.5, "vocab")
            collapsed = _collapse_spaces(cleaned)
            if collapsed in self.by_collapsed:
                _add(self.by_collapsed[collapsed], 2.4, "vocab")
            # Fuzzy search against vocabulary terms.
            if len(collapsed) >= 4:
                for term in self.terms:
                    t_low = term.lower()
                    t_col = _collapse_spaces(term)
                    if t_low == low or t_col == collapsed:
                        continue
                    max_dist = 1 if min(len(collapsed), len(t_col)) <= 5 else 2
                    dist = levenshtein(collapsed, t_col, limit=max_dist)
                    if dist <= max_dist:
                        ratio = difflib.SequenceMatcher(None, collapsed, t_col).ratio()
                        if ratio >= 0.65:
                            _add(term, 1.0 + ratio - dist * 0.1, "vocab")

        ranked = sorted(scored.items(), key=lambda kv: (-kv[1][0], kv[0].lower()))
        return [{"term": term, "source": src} for term, (_, src) in ranked[:limit]]

    def near_vocab_for_word(self, word: str) -> list[dict[str, str]]:
        """Stricter check for agreed words so common words don't trigger noise."""
        low = word.lower()
        if low in self.corrections_by_wrong:
            return [{"term": self.corrections_by_wrong[low], "source": "correction"}]
        if low in self.by_lower:
            return []
        if len(low) < 4 or is_common(low):
            return []
        best: list[tuple[float, str]] = []
        for term in self.terms:
            t_col = _collapse_spaces(term)
            if len(t_col) < 4:
                continue
            max_dist = 1 if min(len(low), len(t_col)) <= 6 else 2
            dist = levenshtein(low, t_col, limit=max_dist)
            if dist <= max_dist:
                ratio = difflib.SequenceMatcher(None, low, t_col).ratio()
                if ratio >= 0.72:
                    best.append((ratio - dist * 0.08, term))
        best.sort(key=lambda pair: (-pair[0], pair[1].lower()))
        return [{"term": term, "source": "vocab"} for _, term in best[:2]]


def _split_equal_chunk(
    seg: Segment,
    char_start: int,
    char_end: int,
    term_index: _TermIndex,
    dispute_counter: list[int],
    seg_index: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Break an agreed slice of `seg.text` into plain + vocab/near_vocab spans."""
    chunk = seg.text[char_start:char_end]
    if not chunk:
        return [], []
    toks = _tokenize(chunk)
    if not toks:
        t0, t1 = _interp_time(seg, char_start, char_end)
        return [{"kind": "equal", "text": chunk, "start": t0, "end": t1}], []

    # Mark token ranges that match multi-word vocab, single-word vocab, or near-vocab.
    highlights: list[tuple[int, int, str, str | None, list[dict[str, str]]]] = []
    i = 0
    norms = [t.norm for t in toks]
    while i < len(toks):
        matched_multi = False
        for m_words, canonical in term_index.multi_word:
            k = len(m_words)
            if i + k <= len(toks) and tuple(norms[i:i + k]) == m_words:
                s_off = toks[i].start
                e_off = toks[i + k - 1].end
                surface = chunk[s_off:e_off]
                sugg = [{"term": canonical, "source": "vocab"}] if surface != canonical else []
                highlights.append((s_off, e_off, "vocab", canonical, sugg))
                i += k
                matched_multi = True
                break
        if matched_multi:
            continue

        tok = toks[i]
        low = tok.text.lower()
        if low in term_index.by_lower:
            canonical = term_index.by_lower[low]
            sugg = [{"term": canonical, "source": "vocab"}] if tok.text != canonical else []
            highlights.append((tok.start, tok.end, "vocab", canonical, sugg))
        else:
            near = term_index.near_vocab_for_word(tok.text)
            if near:
                highlights.append((tok.start, tok.end, "near_vocab", None, near))
        i += 1

    if not highlights:
        t0, t1 = _interp_time(seg, char_start, char_end)
        return [{"kind": "equal", "text": chunk, "start": t0, "end": t1}], []

    spans: list[dict[str, Any]] = []
    disputes: list[dict[str, Any]] = []
    pos = 0
    for hs, he, kind, canonical, sugg in highlights:
        if hs > pos:
            t0, t1 = _interp_time(seg, char_start + pos, char_start + hs)
            spans.append({"kind": "equal", "text": chunk[pos:hs], "start": t0, "end": t1})
        surface = chunk[hs:he]
        t0, t1 = _interp_time(seg, char_start + hs, char_start + he)
        if kind == "near_vocab" or (kind == "vocab" and sugg):
            did = f"d{dispute_counter[0]}"
            dispute_counter[0] += 1
            reason = (
                f"vocab casing: {canonical}"
                if kind == "vocab"
                else f"close to {sugg[0]['term']}"
            )
            span = {
                "id": did,
                "kind": kind,
                "teacher": surface,
                "live": surface,
                "start": t0,
                "end": t1,
                "vocab": canonical,
                "suggestions": sugg,
                "reason": reason,
            }
            spans.append(span)
            disputes.append({
                "id": did,
                "seg_index": seg_index,
                "kind": kind,
                "teacher": surface,
                "live": surface,
                "start": t0,
                "end": t1,
                "vocab": canonical,
                "suggestions": sugg,
                "reason": reason,
            })
        else:
            spans.append({
                "kind": "vocab",
                "text": surface,
                "vocab": canonical,
                "start": t0,
                "end": t1,
            })
        pos = he
    if pos < len(chunk):
        t0, t1 = _interp_time(seg, char_start + pos, char_end)
        spans.append({"kind": "equal", "text": chunk[pos:], "start": t0, "end": t1})
    return spans, disputes


def analyze_clip(
    clip: Clip,
    label: Label,
    term_index: _TermIndex,
    *,
    queued_reasons: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Align teacher segments against live decode and locate disputes + vocab spans."""
    queued_reasons = queued_reasons or {}
    seg_tokens: list[list[_Tok]] = [_tokenize(s.text) for s in label.segments]

    # Flatten teacher tokens with (seg_idx, tok_idx) for monotonic clip-level alignment.
    flat_teacher: list[tuple[int, int, _Tok]] = []
    for s_idx, toks in enumerate(seg_tokens):
        for t_idx, tok in enumerate(toks):
            flat_teacher.append((s_idx, t_idx, tok))

    has_live = bool(clip.raw.strip())
    live_toks = _tokenize(clip.raw) if has_live else []

    # Per-segment raw diff events: (kind, t_start_idx, t_end_idx, live_text)
    seg_events: list[list[tuple[str, int, int, str]]] = [[] for _ in label.segments]

    if has_live and flat_teacher:
        t_norms = [tok.norm for _, _, tok in flat_teacher]
        l_norms = [tok.norm for tok in live_toks]
        sm = difflib.SequenceMatcher(a=t_norms, b=l_norms, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            live_slice = (
                clip.raw[live_toks[j1].start:live_toks[j2 - 1].end]
                if j2 > j1 else ""
            )
            if tag == "insert":
                if not live_slice:
                    continue
                if i1 < len(flat_teacher):
                    s_idx, t_idx, _ = flat_teacher[i1]
                    seg_events[s_idx].append(("live_only", t_idx, t_idx, live_slice))
                else:
                    s_idx = len(label.segments) - 1
                    seg_events[s_idx].append(
                        ("live_only", len(seg_tokens[s_idx]), len(seg_tokens[s_idx]), live_slice)
                    )
                continue

            # Split replace / delete across segment boundaries if an opcode crosses segments.
            grouped: dict[int, list[int]] = {}
            for k in range(i1, i2):
                s_idx, t_idx, _ = flat_teacher[k]
                grouped.setdefault(s_idx, []).append(t_idx)
            seg_keys = sorted(grouped.keys())
            for pos_in_group, s_idx in enumerate(seg_keys):
                idxs = grouped[s_idx]
                t_a, t_b = idxs[0], idxs[-1] + 1
                # Only attach live text to the first segment when a replace crosses segments.
                part_live = live_slice if (tag == "replace" and pos_in_group == 0) else ""
                part_kind = "replace" if part_live else "teacher_only"
                seg_text_part = label.segments[s_idx].text[
                    seg_tokens[s_idx][t_a].start:seg_tokens[s_idx][t_b - 1].end
                ]
                # Skip style-only spelling equivalents (e.g. "alright" vs "all right").
                if part_live and metrics.words(seg_text_part) == metrics.words(part_live):
                    continue
                seg_events[s_idx].append((part_kind, t_a, t_b, part_live))

    dispute_counter = [0]
    segments_out: list[dict[str, Any]] = []
    disputes_out: list[dict[str, Any]] = []
    vocab_hits: list[str] = []
    diff_count = 0

    for s_idx, seg in enumerate(label.segments):
        toks = seg_tokens[s_idx]
        events = sorted(seg_events[s_idx], key=lambda e: (e[1], e[2]))
        spans: list[dict[str, Any]] = []
        char_cursor = 0

        for kind, t_a, t_b, live_text in events:
            if kind == "live_only":
                anchor_char = toks[t_a].start if t_a < len(toks) else len(seg.text)
                if anchor_char > char_cursor:
                    eq_spans, eq_disp = _split_equal_chunk(
                        seg, char_cursor, anchor_char, term_index, dispute_counter, s_idx
                    )
                    spans.extend(eq_spans)
                    disputes_out.extend(eq_disp)
                    char_cursor = anchor_char
                t0, t1 = _interp_time(seg, anchor_char, anchor_char)
                did = f"d{dispute_counter[0]}"
                dispute_counter[0] += 1
                sugg = term_index.suggest([live_text], exclude={live_text})
                span = {
                    "id": did,
                    "kind": "live_only",
                    "teacher": "",
                    "live": live_text,
                    "start": t0,
                    "end": t1,
                    "suggestions": sugg,
                    "reason": "live heard extra words",
                }
                spans.append(span)
                disputes_out.append({**span, "seg_index": s_idx})
                diff_count += 1
                continue

            span_cs = toks[t_a].start
            span_ce = toks[t_b - 1].end
            if span_cs > char_cursor:
                eq_spans, eq_disp = _split_equal_chunk(
                    seg, char_cursor, span_cs, term_index, dispute_counter, s_idx
                )
                spans.extend(eq_spans)
                disputes_out.extend(eq_disp)
            teacher_surface = seg.text[span_cs:span_ce]
            t0, t1 = _interp_time(seg, span_cs, span_ce)
            did = f"d{dispute_counter[0]}"
            dispute_counter[0] += 1
            sugg = term_index.suggest(
                [teacher_surface, live_text],
                exclude={teacher_surface, live_text},
            )
            vocab_match = (
                term_index.by_lower.get(teacher_surface.lower())
                or term_index.by_lower.get(live_text.lower())
            )
            reason = (
                "teacher vs live differ"
                if kind == "replace"
                else "missing in live decode"
            )
            span = {
                "id": did,
                "kind": kind,
                "teacher": teacher_surface,
                "live": live_text,
                "start": t0,
                "end": t1,
                "vocab": vocab_match,
                "suggestions": sugg,
                "reason": reason,
            }
            spans.append(span)
            disputes_out.append({**span, "seg_index": s_idx})
            diff_count += 1
            char_cursor = span_ce

        if char_cursor < len(seg.text):
            eq_spans, eq_disp = _split_equal_chunk(
                seg, char_cursor, len(seg.text), term_index, dispute_counter, s_idx
            )
            spans.extend(eq_spans)
            disputes_out.extend(eq_disp)
        elif not spans:
            t0, t1 = _interp_time(seg, 0, len(seg.text))
            spans.append({"kind": "equal", "text": seg.text, "start": t0, "end": t1})

        for sp in spans:
            v = sp.get("vocab")
            if v and v not in vocab_hits:
                vocab_hits.append(v)

        segments_out.append({
            "index": s_idx,
            "start": seg.start,
            "end": seg.end,
            "text": seg.text,
            "queued": s_idx in queued_reasons,
            "reason": queued_reasons.get(s_idx),
            "live_span": review.live_span(seg.text, clip.raw) if has_live else None,
            "spans": spans,
        })

    return {
        "audio": clip.audio,
        "duration": round(clip.duration, 2),
        "ts": clip.ts,
        "source": clip.source,
        "split": store.split_of(clip.audio),
        "reviewed": label.reviewed,
        "label_source": label.source,
        "language": label.language,
        "raw": clip.raw,
        "final": clip.final,
        "reasons": list(dict.fromkeys(queued_reasons.values())),
        "vocab_hits": vocab_hits,
        "diff_count": diff_count,
        "dispute_count": len(disputes_out),
        "segments": segments_out,
        "disputes": disputes_out,
    }


def _parse_range(header: str | None, file_size: int) -> tuple[int, int] | None | str:
    """Parse a single HTTP byte Range header.

    Returns None when absent, (start, end) inclusive when valid, or 'invalid'.
    """
    if not header:
        return None
    if not header.startswith("bytes=") or "," in header:
        return "invalid"
    spec = header[len("bytes="):].strip()
    if "-" not in spec:
        return "invalid"
    start_s, end_s = spec.split("-", 1)
    if file_size <= 0:
        return "invalid"
    try:
        if start_s == "":
            suffix = int(end_s)
            if suffix <= 0:
                return "invalid"
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(start_s)
            end = file_size - 1 if end_s == "" else int(end_s)
    except ValueError:
        return "invalid"
    if start < 0 or start >= file_size or end < start:
        return "invalid"
    return start, min(end, file_size - 1)


class ReviewSession:
    """In-memory index over voiceio clips/labels backed by `store.add_label`."""

    def __init__(
        self,
        *,
        clips: list[Clip] | None = None,
        labels: dict[str, Label] | None = None,
        terms: list[str] | None = None,
        corrections: dict[str, str] | None = None,
        test_only: bool = False,
        for_training: bool = False,
        limit: int | None = None,
    ):
        self._lock = threading.Lock()
        raw_clips = list(store.clips()) if clips is None else list(clips)
        # Latest history row wins if an audio name appears more than once.
        dedup: dict[str, Clip] = {}
        for c in raw_clips:
            dedup[c.audio] = c
        self.clips: dict[str, Clip] = dedup
        self.clip_list: list[Clip] = list(dedup.values())
        self.labels: dict[str, Label] = store.load_labels() if labels is None else dict(labels)
        if terms is None:
            try:
                terms = VocabularyLoader(config.load().model).get_all()
            except Exception:  # noqa: BLE001
                terms = []
        if corrections is None:
            try:
                corrections = CorrectionDict().list_all()
            except Exception:  # noqa: BLE001
                corrections = {}
        self.terms = list(terms)
        self.corrections = dict(corrections)
        self.term_index = _TermIndex(self.terms, self.corrections)
        self.test_only = test_only
        self.for_training = for_training
        self.limit = limit
        self.session_saved = 0
        self._summary_cache: dict[str, dict[str, Any]] = {}
        self._priority_rank: dict[str, int] = {}
        self._test_rank: dict[str, int] = {}
        self._queued_reasons: dict[str, dict[int, str]] = {}
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        """Compute queue ranks and per-clip summaries."""
        pick = review.queue_training if self.for_training else review.queue
        q_default = pick(self.clip_list, self.labels, self.terms)
        q_test = review.queue_all(
            [c for c in self.clip_list if store.split_of(c.audio) == "test"],
            self.labels,
        )
        if self.limit:
            if self.test_only:
                q_test = q_test[:self.limit]
            else:
                q_default = q_default[:self.limit]

        self._priority_rank = {}
        self._queued_reasons = {}
        for it in q_default:
            self._priority_rank.setdefault(it.clip.audio, len(self._priority_rank))
            self._queued_reasons.setdefault(it.clip.audio, {})[it.index] = it.reason

        self._test_rank = {}
        for it in q_test:
            self._test_rank.setdefault(it.clip.audio, len(self._test_rank))
            if self.test_only:
                self._queued_reasons.setdefault(it.clip.audio, {}).setdefault(
                    it.index, it.reason
                )

        # Build lightweight summary per labeled clip once (updated incrementally on save).
        for clip in self.clip_list:
            lab = self.labels.get(clip.audio)
            if lab is None:
                continue
            if clip.audio not in self._summary_cache:
                self._summary_cache[clip.audio] = self._compute_summary(clip, lab)
            else:
                self._refresh_summary_flags(clip.audio)

    def _compute_summary(self, clip: Clip, lab: Label) -> dict[str, Any]:
        detail = analyze_clip(
            clip, lab, self.term_index,
            queued_reasons=self._queued_reasons.get(clip.audio),
        )
        preview = lab.text[:90] + ("…" if len(lab.text) > 90 else "")
        return {
            "audio": clip.audio,
            "duration": round(clip.duration, 2),
            "ts": clip.ts,
            "source": clip.source,
            "split": detail["split"],
            "reviewed": lab.reviewed,
            "label_source": lab.source,
            "segment_count": len(lab.segments),
            "diff_count": detail["diff_count"],
            "dispute_count": detail["dispute_count"],
            "vocab_hits": detail["vocab_hits"],
            "reasons": detail["reasons"],
            "priority_rank": self._priority_rank.get(clip.audio),
            "test_rank": self._test_rank.get(clip.audio),
            "preview": preview,
        }

    def _refresh_summary_flags(self, audio: str) -> None:
        entry = self._summary_cache.get(audio)
        lab = self.labels.get(audio)
        if entry is None or lab is None:
            return
        entry["reviewed"] = lab.reviewed
        entry["label_source"] = lab.source
        entry["priority_rank"] = self._priority_rank.get(audio)
        entry["test_rank"] = self._test_rank.get(audio)
        entry["reasons"] = list(dict.fromkeys(self._queued_reasons.get(audio, {}).values()))
        entry["preview"] = lab.text[:90] + ("…" if len(lab.text) > 90 else "")

    def stats(self) -> dict[str, Any]:
        labeled = [self._summary_cache[c.audio] for c in self.clip_list if c.audio in self._summary_cache]
        reviewed = [s for s in labeled if s["reviewed"]]
        unreviewed = [s for s in labeled if not s["reviewed"]]
        test_all = [s for s in labeled if s["split"] == "test"]
        test_rev = [s for s in test_all if s["reviewed"]]
        return {
            "total_clips": len(self.clip_list),
            "labeled": len(labeled),
            "reviewed": len(reviewed),
            "unreviewed": len(unreviewed),
            "test_total": len(test_all),
            "test_reviewed": len(test_rev),
            "session_saved": self.session_saved,
            "counts": {
                "priority": sum(1 for s in unreviewed if s["priority_rank"] is not None),
                "disagreements": sum(1 for s in unreviewed if s["diff_count"] > 0),
                "vocab": sum(
                    1 for s in unreviewed
                    if s["vocab_hits"] or any("vocab" in r for r in s["reasons"])
                    or s["dispute_count"] > s["diff_count"]
                ),
                "test": sum(1 for s in unreviewed if s["test_rank"] is not None),
                "all": len(unreviewed),
                "reviewed": len(reviewed),
            },
        }

    def queue_payload(self, filter_name: str = "priority") -> dict[str, Any]:
        with self._lock:
            labeled = [
                self._summary_cache[c.audio]
                for c in self.clip_list
                if c.audio in self._summary_cache
            ]
            if filter_name == "priority":
                items = [s for s in labeled if not s["reviewed"] and s["priority_rank"] is not None]
                items.sort(key=lambda s: s["priority_rank"])
            elif filter_name == "disagreements":
                items = [s for s in labeled if not s["reviewed"] and s["diff_count"] > 0]
                items.sort(key=lambda s: (-s["diff_count"], s["duration"]))
            elif filter_name == "vocab":
                items = [
                    s for s in labeled
                    if not s["reviewed"] and (
                        s["vocab_hits"]
                        or any("vocab" in r for r in s["reasons"])
                        or s["dispute_count"] > s["diff_count"]
                    )
                ]
                items.sort(key=lambda s: (-len(s["vocab_hits"]), -s["dispute_count"], s["duration"]))
            elif filter_name == "test":
                items = [s for s in labeled if not s["reviewed"] and s["test_rank"] is not None]
                items.sort(key=lambda s: s["test_rank"])
            elif filter_name == "reviewed":
                items = [s for s in labeled if s["reviewed"]]
                items.sort(key=lambda s: -s["ts"])
            else:  # "all"
                items = [s for s in labeled if not s["reviewed"]]
                items.sort(key=lambda s: (
                    0 if s["priority_rank"] is not None else 1,
                    s["priority_rank"] if s["priority_rank"] is not None else 10**9,
                    -s["dispute_count"],
                    s["duration"],
                ))
            return {
                "filter": filter_name,
                "stats": self.stats(),
                "items": items,
                "vocabulary": self.term_index.terms,
            }

    def clip_payload(self, audio: str) -> dict[str, Any] | None:
        with self._lock:
            clip = self.clips.get(audio)
            lab = self.labels.get(audio)
            if clip is None or lab is None:
                return None
            return analyze_clip(
                clip, lab, self.term_index,
                queued_reasons=self._queued_reasons.get(audio),
            )

    def audio_path(self, audio: str) -> Path | None:
        """Resolve a clip's audio path strictly against known clips (no path traversal)."""
        with self._lock:
            clip = self.clips.get(audio)
        if clip is None:
            return None
        path = clip.path
        return path if path.is_file() else None

    def save_label(self, audio: str, segments_payload: list[dict[str, Any]]) -> dict[str, Any]:
        """Validate and persist a human-reviewed label via `store.add_label`."""
        with self._lock:
            clip = self.clips.get(audio)
            prev = self.labels.get(audio)
            if clip is None or prev is None:
                raise KeyError(f"Unknown labeled clip: {audio}")
            if not isinstance(segments_payload, list) or not segments_payload:
                raise ValueError("segments must be a non-empty list")
            if len(segments_payload) != len(prev.segments):
                raise ValueError("segment count does not match the label")

            # Only the text changes; the timing stays the label's own. An empty
            # box keeps that segment's text, as in the terminal reviewer, and "-"
            # says that nothing was said.
            segs: list[Segment] = []
            for raw_seg, old in zip(segments_payload, prev.segments):
                if not isinstance(raw_seg, dict):
                    raise ValueError("each segment must be an object")
                segs.append(Segment(old.start, old.end,
                                    review.corrected(old.text, str(raw_seg.get("text") or ""))))

            lab = store.add_label(audio, segs, "human", language=prev.language)
            self.labels[audio] = lab
            self.session_saved += 1
            self._rebuild_index()
            self._summary_cache[audio] = self._compute_summary(clip, lab)
            return {
                "ok": True,
                "audio": audio,
                "stats": self.stats(),
                "summary": self._summary_cache[audio],
            }


def _load_html_template() -> str:
    return (
        importlib.resources.files("voiceio.learn")
        .joinpath("web_review.html")
        .read_text(encoding="utf-8")
    )


def _page_csp(nonce: str) -> str:
    """Only the page's own inline script and same-origin requests: an injected
    script or a request to another host is refused by the browser."""
    return ("default-src 'none'; "
            f"script-src 'nonce-{nonce}'; "
            "style-src 'unsafe-inline'; "
            "connect-src 'self'; img-src 'self' data:; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def create_server(
    session: ReviewSession,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    token: str | None = None,
) -> tuple[ThreadingHTTPServer, str]:
    """Create a localhost-only Review HTTP server and return `(server, session_token)`."""
    session_token = token or secrets.token_urlsafe(24)
    html_template = _load_html_template()
    default_filter = "test" if session.test_only else "priority"

    cookie_name = "voiceio_review"

    class ReviewHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30  # a short body must not hold a thread forever

        def _authorized(self, parsed: urllib.parse.SplitResult) -> bool:
            """The session token, from the header the page sends on POST, the
            cookie set by the first page load, or the ?token= of the printed URL.
            Without it another local account could read the recordings."""
            candidates = [self.headers.get("X-Review-Token") or ""]
            jar = http.cookies.SimpleCookie()
            try:
                jar.load(self.headers.get("Cookie") or "")
            except http.cookies.CookieError:
                pass
            if cookie_name in jar:
                candidates.append(jar[cookie_name].value)
            candidates += urllib.parse.parse_qs(parsed.query).get("token", [])
            return any(secrets.compare_digest(c, session_token) for c in candidates if c)

        def _forbid_token(self) -> None:
            self._send_json(HTTPStatus.FORBIDDEN, {
                "error": "open the URL printed by `voiceio learn review --web`"})

        def log_message(self, format: str, *args: Any) -> None:
            # Never log request contents or transcripts (CONTRIBUTING privacy rule).
            return

        def _valid_host(self) -> bool:
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            actual_port = self.server.server_address[1]
            allowed_hosts = {
                f"127.0.0.1:{actual_port}",
                f"localhost:{actual_port}",
                "127.0.0.1",
                "localhost",
            }
            if host_hdr and host_hdr not in allowed_hosts:
                return False
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin and origin not in {
                f"http://127.0.0.1:{actual_port}",
                f"http://localhost:{actual_port}",
            }:
                return False
            return True

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
            *,
            head_only: bool = False,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if not head_only and body:
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _serve_audio(self, audio_name: str, *, head_only: bool = False) -> None:
            path = session.audio_path(audio_name)
            if path is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "clip not found"})
                return
            size = path.stat().st_size
            if path.suffix.lower() == ".wav":
                ctype = "audio/wav"
            else:
                ctype, _ = mimetypes.guess_type(path.name)
                ctype = ctype or "application/octet-stream"

            rng = _parse_range(self.headers.get("Range"), size)
            if rng == "invalid":
                self._send_bytes(
                    HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                    b"",
                    "text/plain",
                    {"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"},
                    head_only=True,
                )
                return

            if rng is None:
                start, end = 0, size - 1
                status = HTTPStatus.OK
                headers = {"Accept-Ranges": "bytes"}
            else:
                start, end = rng
                status = HTTPStatus.PARTIAL_CONTENT
                headers = {
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{size}",
                }

            length = max(0, end - start + 1)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "private, max-age=300")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            if head_only or length == 0:
                return
            try:
                with open(path, "rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_HEAD(self) -> None:
            if not self._valid_host():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
                return
            parsed = urllib.parse.urlsplit(self.path)
            if not self._authorized(parsed):
                self._forbid_token()
                return
            if parsed.path.startswith("/api/audio/"):
                audio = urllib.parse.unquote(parsed.path[len("/api/audio/"):])
                self._serve_audio(audio, head_only=True)
                return
            self._send_bytes(HTTPStatus.NOT_FOUND, b"", "text/plain", head_only=True)

        def do_GET(self) -> None:
            if not self._valid_host():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
                return
            parsed = urllib.parse.urlsplit(self.path)
            if not self._authorized(parsed):
                self._forbid_token()
                return
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                bootstrap = json.dumps({
                    "token": session_token,
                    "defaultFilter": default_filter,
                    "testOnly": session.test_only,
                })
                nonce = secrets.token_urlsafe(16)
                page = (html_template.replace("__VOICEIO_BOOTSTRAP__", bootstrap)
                        .replace("<script>", f'<script nonce="{nonce}">', 1))
                cookie = f"{cookie_name}={session_token}; Path=/; HttpOnly; SameSite=Strict"
                self._send_bytes(HTTPStatus.OK, page.encode("utf-8"), "text/html; charset=utf-8",
                                 {"Set-Cookie": cookie,
                                  "Content-Security-Policy": _page_csp(nonce)})
                return

            if path == "/api/queue":
                flt = (qs.get("filter") or [default_filter])[0]
                if flt not in ("priority", "disagreements", "vocab", "test", "all", "reviewed"):
                    flt = default_filter
                self._send_json(HTTPStatus.OK, session.queue_payload(flt))
                return

            if path == "/api/clip":
                audio = (qs.get("audio") or [""])[0]
                payload = session.clip_payload(audio)
                if payload is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "clip not found"})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if path.startswith("/api/audio/"):
                audio = urllib.parse.unquote(path[len("/api/audio/"):])
                self._serve_audio(audio, head_only=False)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._valid_host():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
                return
            got_token = self.headers.get("X-Review-Token") or ""
            if not secrets.compare_digest(got_token, session_token):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid session token"})
                return

            parsed = urllib.parse.urlsplit(self.path)
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad Content-Length"})
                return
            if length > 2 * 1024 * 1024:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "payload too large"})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON"})
                return
            if not isinstance(body, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "body must be a JSON object"})
                return

            if parsed.path == "/api/save":
                audio = body.get("audio")
                segments = body.get("segments")
                if not isinstance(audio, str):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing audio"})
                    return
                try:
                    result = session.save_label(audio, segments)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            if parsed.path == "/api/shutdown":
                self._send_json(HTTPStatus.OK, {"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    class _LocalServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = _LocalServer((host, port), ReviewHandler)
    return server, session_token


def serve(
    *,
    test_only: bool = False,
    for_training: bool = False,
    limit: int | None = None,
    port: int = 0,
    open_browser: bool = True,
) -> int:
    """Start the local web reviewer and block until Ctrl+C or UI shutdown.

    Returns the number of clips saved during this session.
    """
    session = ReviewSession(test_only=test_only, for_training=for_training, limit=limit)
    st = session.stats()
    if st["labeled"] == 0:
        print("Nothing to review — run `voiceio learn label` first.")
        return 0

    server, token = create_server(session, host="127.0.0.1", port=port)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/?token={token}"
    print(
        f"voiceio web review: {url}\n"
        f"  {st['reviewed']}/{st['labeled']} reviewed "
        f"({st['counts']['priority']} priority, {st['counts']['test']} gold/test remaining)\n"
        f"  bound strictly to 127.0.0.1 — press Ctrl+C to stop.",
        flush=True,
    )
    if open_browser and not os.environ.get("VOICEIO_NO_BROWSER"):
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    print(f"\nsaved {session.session_saved} reviewed clip(s)")
    return session.session_saved
