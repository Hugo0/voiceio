"""Load and rank custom vocabulary for Whisper hotword conditioning.

The hotwords channel is small and fixed: faster-whisper caps it at 223 tokens
and proper nouns — the entire reason a custom vocabulary exists — cost 5-7
tokens each. So only ~40-60 terms can ever reach the decoder, while
vocabulary.txt grows without bound and is never pruned.

That makes *selection* permanent, not incidental. It used to be decided by line
position: `add_terms` appends and the loader dropped from the tail, so the loop
deleted exactly what it learned and the surviving terms were simply the oldest.
Selection is now by usage (see vocab_stats), measured against a real token
budget (see tokens) rather than a character-count proxy.
"""
from __future__ import annotations

import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

from voiceio import addresses

if TYPE_CHECKING:
    from voiceio.config import ModelConfig
    from voiceio.vocab_stats import VocabStats

log = logging.getLogger(__name__)

# Recency half-life for the usage score. A term dictated today should outrank a
# term used heavily months ago: vocabulary tracks what you're working on now.
_RECENCY_HALFLIFE_SECS = 30 * 86400.0


def resolve_vocab_path(model_cfg: ModelConfig) -> Path:
    """Return the vocabulary file path (explicit config or default location)."""
    from voiceio.config import CONFIG_DIR

    if model_cfg.vocabulary_file:
        return Path(model_cfg.vocabulary_file).expanduser()
    return CONFIG_DIR / "vocabulary.txt"


def _read_terms(path: Path) -> list[str]:
    """Read non-comment, non-blank vocabulary terms from a file."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as e:
        log.warning("Failed to read vocabulary file: %s", e)
        return []
    terms = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        terms.append(line)
    return terms


def load_terms(model_cfg: ModelConfig) -> list[str]:
    """Load every vocabulary term, unranked and untruncated.

    The full list — callers that must not see a truncated view (postcorrect's
    LLM, which has no token budget; the mining gate, which asks "is this term
    already in your vocabulary?") use this.
    """
    path = resolve_vocab_path(model_cfg)

    if not path.exists():
        if model_cfg.vocabulary_file:
            log.warning("Vocabulary file not found: %s", path)
        return []

    return _read_terms(path)


def _score(term: str, stats: VocabStats | None, now: float) -> float:
    """Usage score: hits, decayed by how long since the term was last dictated.

    Unscored terms score 0 and keep their file order, so a cold start (no stats
    yet) degrades exactly to the previous behaviour rather than to something
    arbitrary.
    """
    if stats is None:
        return 0.0
    rec = stats.get(term)
    hits = float(rec.get("hits", 0) or 0)
    if hits <= 0:
        return 0.0
    last = float(rec.get("last_seen_ts", 0) or 0)
    if last <= 0:
        return hits
    age = max(0.0, now - last)
    return hits * (0.5 ** (age / _RECENCY_HALFLIFE_SECS))


def select_terms(
    terms: list[str],
    *,
    token_budget: int,
    model_name: str,
    stats: VocabStats | None = None,
    now: float | None = None,
) -> list[str]:
    """Pick the highest-scoring terms that fit `token_budget`, whole terms only.

    Ranked by usage so the budget goes to what you actually dictate, then filled
    term-by-term. Never slices mid-term: the old code did `vocab[:600]`, which
    could emit a half-word and feed the decoder a partial token.

    Ties (including the all-zero cold start) fall back to file order, so this is
    a strict improvement on the previous behaviour rather than a reshuffle.
    """
    import time

    from voiceio.tokens import count_tokens, fit_prefix

    if not terms or token_budget <= 0:
        return []

    now = now if now is not None else time.time()
    ranked = [t for _, t in sorted(
        enumerate(terms),
        key=lambda it: (-_score(it[1], stats, now), it[0]),
    )]

    selected = fit_prefix(ranked, token_budget, model_name)
    # Emit in ranked order — faster-whisper truncates hotwords from the tail, so
    # anything dropped downstream is the lowest-scoring term.
    if len(selected) < len(terms):
        log.info(
            "Vocabulary: %d/%d terms fit the %d-token hotword budget (%d tokens)",
            len(selected), len(terms), token_budget,
            count_tokens(", ".join(selected), model_name),
        )
    return selected



# A vocabulary term is a word or short phrase of letters (allowing internal
# apostrophes/hyphens and CamelCase). Rejects punctuation-only junk, numbers,
# and stray symbols that would just waste the hotword budget.
_VALID_TERM = re.compile(r"^[A-Za-zÀ-ӿ][A-Za-zÀ-ӿ'\-]*"
                         r"(?: [A-Za-zÀ-ӿ][A-Za-zÀ-ӿ'\-]*)*$")




def _is_sane_term(term: str, existing_lower: set[str]) -> str | None:
    """Return a rejection reason for a candidate term, or None if it's sane.

    Rejects non-alpha junk, single characters, and terms that look like a
    misspelling of an existing entry (Levenshtein 1-2 to something we already
    have) — those belong in corrections, not vocabulary.
    """
    t = term.strip()
    if len(t) < 2:
        return "too short"
    if not _VALID_TERM.match(t):
        return "not a valid word/phrase"
    tl = t.lower()
    if tl in existing_lower:
        return "already present"
    from voiceio.wordfreq import levenshtein
    for other in existing_lower:
        # Only compare single tokens of similar length — phrases legitimately
        # share many characters, and short words trivially fall within 2 edits.
        if " " in other or " " in tl:
            continue
        if abs(len(other) - len(tl)) > 2 or len(tl) < 4:
            continue
        d = levenshtein(tl, other)
        if 1 <= d <= 2:
            return f'looks like a misspelling of existing "{other}"'
    return None


def add_terms(terms: list[str], model_cfg: ModelConfig) -> int:
    """Append vocabulary `terms` to the user's file, deduped and sanity-checked.

    Case-insensitive dedupe against existing file content (and within the
    batch). Skips terms failing the sanity check (junk, single chars, or a
    Levenshtein 1-2 near-match to an existing entry — logged as a note).
    Creates the file if missing. Returns the number of terms actually added.
    """
    path = resolve_vocab_path(model_cfg)
    from voiceio import config
    if path.parent == config.CONFIG_DIR:
        config.private_dir(path.parent)
    else:   # a vocabulary_file the user chose: their directory, their modes
        path.parent.mkdir(parents=True, exist_ok=True)

    existing = _read_terms(path) if path.exists() else []
    existing_lower = {t.lower() for t in existing}

    to_add: list[str] = []
    for term in terms:
        t = (term or "").strip()
        reason = _is_sane_term(t, existing_lower)
        if reason:
            if reason != "already present":
                log.info("Skipping vocabulary term %r: %s", t, reason)
            continue
        to_add.append(t)
        existing_lower.add(t.lower())  # dedupe within the batch too

    if not to_add:
        return 0

    needs_nl = path.exists() and path.stat().st_size > 0 and \
        not path.read_text(encoding="utf-8").endswith("\n")
    with open(path, "a", encoding="utf-8") as f:
        if needs_nl:
            f.write("\n")
        for t in to_add:
            f.write(t + "\n")
    return len(to_add)


def remove_terms(terms: list[str], model_cfg: ModelConfig) -> list[str]:
    """Delete `terms` (case-insensitive) from the vocabulary file, keeping its
    comments and order. Returns the terms actually removed."""
    path = resolve_vocab_path(model_cfg)
    if not path.exists():
        return []
    drop = {t.strip().lower() for t in terms}
    kept, removed = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().lower() in drop and not line.lstrip().startswith("#"):
            removed.append(line.strip())
        else:
            kept.append(line)
    if removed:
        path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return removed


class VocabularyLoader:
    """mtime-cached vocabulary loader for the per-recording hot path.

    `get()` re-reads and re-ranks only when vocabulary.txt or vocab_stats.json
    changed; otherwise it pays two `stat` calls and returns the cached result.
    This lets the daemon pick up `voiceio vocab` edits without a restart while
    keeping `_do_start` cheap — the tokenizer load (~53ms) and ranking (~17ms)
    happen on a cache miss, which is rare, never on every recording.
    """

    def __init__(self, model_cfg: ModelConfig, *, usage: bool = True):
        self._model_cfg = model_cfg
        self.usage = usage      # False: file order, and nothing of what was said is kept
        self._mtime: float | None = None
        self._stats_mtime: float | None = None
        self._budget: int | None = None
        self._all: list[str] = []
        self._selected: list[str] = []
        self._loaded_all = False
        self._selection_valid = False

    @staticmethod
    def _mtime_of(path: Path) -> float | None:
        try:
            return path.stat().st_mtime
        except OSError:
            return None

    def _ensure_all(self) -> None:
        mtime = self._mtime_of(resolve_vocab_path(self._model_cfg))
        if self._loaded_all and mtime == self._mtime:
            return
        self._all = load_terms(self._model_cfg)
        self._mtime = mtime
        self._loaded_all = True
        self._selection_valid = False  # terms changed → re-rank

    @property
    def model_name(self) -> str:
        return self._model_cfg.name

    def get_all(self) -> list[str]:
        """Every term, untruncated — for postcorrect, which has no token budget."""
        self._ensure_all()
        return self._all

    def get_selected(self, *, token_budget: int) -> list[str]:
        """Highest-scoring terms that fit the hotword token budget.

        Re-ranks only when the vocabulary, the usage stats, or the budget
        changed — the tokenizer load and encode happen here, not per recording.
        """
        from voiceio.vocab_stats import VocabStats, _path as stats_path

        self._ensure_all()
        smtime = self._mtime_of(stats_path()) if self.usage else None
        if (self._selection_valid and smtime == self._stats_mtime
                and self._budget == token_budget):
            return self._selected

        stats = VocabStats() if self.usage else None
        if stats is not None:
            stats.load()
        self._selected = select_terms(
            self._all,
            token_budget=token_budget,
            model_name=self._model_cfg.name,
            stats=stats,
        )
        self._stats_mtime = smtime
        self._budget = token_budget
        self._selection_valid = True
        return self._selected

    def get(self) -> str:
        """Full vocabulary as a string (NOT budget-safe — see get_selected)."""
        return ", ".join(self.get_all())


# A run of letters, not part of an address, a path or an identifier.
_WORD = re.compile(r"(?<![\w@/\\.])[^\W\d_]+(?![\w@/\\]|\.\w)")
# Below this Zipf frequency English (or whatever is dictated) hardly has the
# word: what a decoder writes for a name it nearly got ("Quilhaven").
_NON_WORD_ZIPF = 1.5
_MIN_LETTERS = 5
_TWO_EDITS_FROM = 7
# Names keep one form here (but for an "s"). Elsewhere the end of a name is
# grammar: "Otwórz Grafanę" is right, with "Grafana" in the list.
_NAMES_KEEP_THEIR_FORM = frozenset({"en", "de", "fr", "es", "it", "pt", "nl"})
_ENDING = 2


def _same_stem(word: str, term: str) -> bool:
    """Different in nothing but the ending."""
    if term.endswith("nen") and word.startswith(term[:-3] + "s"):     # Finnish: "Virtanen", "Virtasen"
        return True
    return len(os.path.commonprefix((word, term))) >= max(len(word), len(term)) - _ENDING


# "unpublish" is no misspelling of "publish", but its opposite.
_TURNS_ROUND = frozenset({"un", "de", "re", "in", "im", "ir", "il", "a", "s"})
# Endings of ordinary words, where names keep their form: "teletrabaja" with
# "teletrabajo" in the list. German nouns are capitalized like names, so there
# only what a name rarely ends in by mistake ("Hoffman" is "Hoffmann").
_WORD_ENDINGS = {
    **dict.fromkeys(("fr", "es", "it", "pt"), frozenset(
        ["", *"aeiosn", "as", "es", "os", "is", "an", "en", "le", "er", "ez", "ei", "am", "em", "ou"])),
    **dict.fromkeys(("de", "nl"), frozenset({"", "e", "en", "er", "es", "em"})),
}


def _bare(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def _another_word(low: str, term: str, language: str) -> bool:
    """Is `low` a word of its own beside `term`: its opposite or another form?"""
    longer, shorter = sorted((low, term.lower()), key=len, reverse=True)
    if longer.endswith(shorter) and longer.removesuffix(shorter) in _TURNS_ROUND:
        return True
    endings = _WORD_ENDINGS.get(language)
    if endings is None or (language != "de" and term != term.lower()):
        return False
    a, b = _bare(low), _bare(term.lower())
    stem = len(os.path.commonprefix((a, b)))
    return a[stem:] in endings and b[stem:] in endings and (a != b or low[-1] != term[-1])


class NearMisses:
    """Non-words one letter off a listed term (two from 7 letters on), spelled
    as listed: "Quilhaven" → "Quillhaven".

    The decoder's hotwords get most terms right; what is left is mostly this.
    A word the language has is never touched, nor one as close to two terms.
    `keep` are more words that are right as they are. `remember=False`: the
    words looked up are forgotten after each text."""

    def __init__(self, terms: list[str], keep: list[str], language: str, *, remember: bool = True):
        self._language = language
        self._known = {w.lower() for t in (*terms, *keep) for w in _WORD.findall(t)}
        self._targets = list({
            w.lower(): w for t in terms for w in _WORD.findall(t)
            if len(w) >= _MIN_LETTERS and (w == t or w != w.lower())}.values())
        self._inflects = language not in _NAMES_KEEP_THEIR_FORM
        self._seen: dict[str, str | None] | None = {} if remember else None

    def _listed(self, word: str) -> str | None:
        from voiceio.wordfreq import levenshtein, zipf
        low = word.lower()
        if low in self._known or low.removesuffix("s") in self._known:
            return None
        freq = zipf(low, self._language)
        if freq is None or freq >= _NON_WORD_ZIPF:
            return None
        best, found = 3, None
        for term in self._targets:
            limit = 2 if min(len(low), len(term)) >= _TWO_EDITS_FROM else 1
            d = levenshtein(low, term.lower(), limit)
            if d > limit or d > best:
                continue
            if self._inflects and d and _same_stem(low, term.lower()):
                return None
            if d and _another_word(low, term, self._language):
                return None
            best, found = d, term if d < best else None     # None: a tie
        return found

    def apply(self, text: str) -> str:
        seen = {} if self._seen is None else self._seen
        where = addresses.spans(text)

        def spell(m: re.Match) -> str:
            word = m.group()
            if len(word) < _MIN_LETTERS or addresses.inside(where, *m.span()):
                return word
            if word not in seen:
                seen[word] = self._listed(word)
            right = seen[word]
            # "Call Alysson, not Allison": two people.
            around = [*text[:m.start()].split()[-3:], *text[m.end():].split()[:3]]
            if right and right.lower() in (w.strip(".,;:!?\"'“”()").lower() for w in around):
                return word
            return right or word
        return _WORD.sub(spell, text)
