"""The text post-processing pipeline as composable stages.

Raw decoder text → [disfluency → clean rules → cleanup → numbers → commands → corrections →
vocabulary → postcorrect → llm → prefix] → what gets typed. Each stage is a small object
that can be configured, tested and timed on its own; front ends pick a stack
with `Pipeline.from_config(..., profile=...)`.

Stages are pure with respect to the pipeline: they return text plus
*effects* ("the user said scratch that", "flag this word") instead of setting
flags on shared objects. The pipeline applies side effects only on the final
pass, so interim passes never write to disk and a finalizer that overlaps the
next recording can't leak state into it.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from voiceio.commands import CommandProcessor
    from voiceio.config import Config
    from voiceio.corrections import CorrectionDict
    from voiceio.llm import LLMProcessor
    from voiceio.postcorrect import PostCorrector
    from voiceio.style import Profile
    from voiceio.vocabulary import NearMisses, VocabularyLoader

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageContext:
    final: bool
    language: str = "en"


@dataclass(frozen=True)
class StageResult:
    text: str
    abort: bool = False                 # discard the utterance (e.g. "scratch that")
    flagged_word: str | None = None     # "correct that": queue this word for review


class Stage(Protocol):
    name: str
    final_only: bool

    def __call__(self, text: str, ctx: StageContext) -> StageResult: ...


@dataclass
class PipelineResult:
    text: str
    abort: bool = False
    timings: dict[str, float] = field(default_factory=dict)


class Pipeline:
    def __init__(self, stages: Sequence[Stage], *, language: str = "en",
                 on_flag: Callable[[str], None] | None = None,
                 may_use_model: Callable[[], bool] | None = None, raw: bool = False):
        self.stages = list(stages)
        self.raw = raw          # the words as recognised, for no model ever
        self._language = language
        self._on_flag = on_flag
        self._may_use_model = may_use_model

    @property
    def rewrites(self) -> bool:
        """Later words can change earlier ones ("at 3, no wait, 4"): a typer
        that cannot take text back shows nothing until the end."""
        return any(isinstance(s, (CleanRules, Edit)) for s in self.stages)

    def __call__(self, text: str, *, final: bool = False) -> PipelineResult:
        ctx = StageContext(final=final, language=self._language)
        timings: dict[str, float] = {}
        allowed: bool | None = None     # asked once, right before the first model
        for stage in self.stages:
            if not text:
                break
            if stage.final_only and not final:
                continue
            t0 = time.monotonic()
            try:
                if isinstance(stage, (PostCorrect, LLMCleanup, Edit)):
                    if allowed is None:
                        allowed = self._may_use_model is None or self._may_use_model()
                    if not allowed:
                        continue
                result = stage(text, ctx)
            except Exception as e:  # noqa: BLE001 — one failed edit must not cost the dictation
                # Not the message or the traceback's locals: they can hold the text.
                log.error("Stage %s failed (%s), skipped", stage.name, type(e).__name__)
                continue
            timings[stage.name] = round(time.monotonic() - t0, 3)
            if result.abort:
                if final and result.flagged_word and self._on_flag is not None:
                    self._on_flag(result.flagged_word)
                return PipelineResult("", abort=True, timings=timings)
            text = result.text
        return PipelineResult(text, timings=timings)

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        *,
        corrections: CorrectionDict | None = None,
        vocabulary: VocabularyLoader | None = None,
        commands: CommandProcessor | None = None,
        postcorrect: PostCorrector | None = None,
        llm: LLMProcessor | None = None,
        prefix: bool = True,
        profile: Profile | None = None,
        may_use_model: Callable[[], bool] | None = None,
    ) -> Pipeline:
        """`profile`: the style, and maybe the level, of the app the text goes to.
        `may_use_model` is asked before a dictation is given to a model."""
        out = cfg.output
        level = profile.level if profile is not None and profile.level else cfg.polish.level
        stages: list[Stage] = []
        raw = level == "raw"
        style = Style(profile.style) if profile is not None and profile.style != "neutral" and not raw else None
        if raw:     # what the user set up by hand still applies: corrections, commands
            postcorrect = llm = None
        cleaner = level in ("clean", "polish")
        if style is not None and profile.style == "technical":
            stages.append(LoneDots())
        if out.remove_disfluencies and not raw or cleaner:
            stages.append(Disfluency())
        if cleaner:
            stages.append(CleanRules(commands))
        if out.punctuation_cleanup and not raw:
            stages.append(Cleanup())
        if out.number_conversion and not raw:
            stages.append(Numbers())
        if style is not None:       # before commands: a full stop the user asked for stays
            stages.append(style)
        if commands is not None:
            stages.append(Commands(commands))
        if corrections is not None:
            stages.append(Corrections(corrections))
        if vocabulary is not None and out.vocabulary_spelling and not raw:
            stages.append(Vocabulary(vocabulary, corrections))
        editors = [e for e in (postcorrect, llm) if e is not None]
        if cleaner:
            if editors:
                stages.append(Edit(editors, level, profile.tone if style is not None else ""))
        else:
            if postcorrect is not None:
                stages.append(PostCorrect(postcorrect))
            if llm is not None:
                stages.append(LLMCleanup(llm))
        if style is not None and editors:       # a model writes full stops of its own
            stages.append(style)
        if prefix and out.voice_input_prefix:
            stages.append(Prefix(out.voice_input_prefix))
        on_flag = corrections.flag_word if corrections is not None else None
        return cls(stages, language=cfg.model.language, on_flag=on_flag,
                   may_use_model=may_use_model, raw=raw)


# ── stages ───────────────────────────────────────────────────────────────

class LoneDots:
    """Hides the "." of "git add ." from the stages that would join it to the
    word before; Style puts it back."""
    name = "dots"
    final_only = False

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        from voiceio import style
        return StageResult(style.hide_lone_dots(text))


class Disfluency:
    """Delete filler sounds and duplicated re-decode sentences. Runs before
    cleanup so cleanup repairs the spacing the deletions leave."""
    name = "disfluency"
    final_only = False

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        from voiceio.postprocess import strip_disfluencies
        return StageResult(strip_disfluencies(text, ctx.language))


class CleanRules:
    """Repetitions and what the speaker took back. Before cleanup, for the
    spacing, and before numbers, which would join "nine, sorry, ten"."""
    name = "clean"
    final_only = False

    def __init__(self, commands: CommandProcessor | None = None):
        self._commands = commands

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        from voiceio.clean_rules import clean
        if self._commands is not None and self._commands.parse(text, ctx.language).drops_all:
            return StageResult(text)    # "scratch that": the command's, not a slip to mend
        return StageResult(clean(text, ctx.language))


class Cleanup:
    name = "cleanup"
    final_only = False

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        from voiceio.postprocess import cleanup
        return StageResult(cleanup(text, ctx.language))


class Numbers:
    name = "numbers"
    final_only = False

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        from voiceio.numbers import convert_numbers
        return StageResult(convert_numbers(text, ctx.language))


class Style:
    """Capitals and the last full stop, the way the focused app wants them."""
    name = "style"
    final_only = False

    def __init__(self, style: str):
        self._style = style

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        from voiceio import style
        return StageResult(style.apply(
            self._style, text, final=ctx.final, language=ctx.language))


class Commands:
    """Spoken punctuation/formatting, and (with editing on) "scratch that" /
    "correct that"."""
    name = "commands"
    final_only = False

    def __init__(self, processor: CommandProcessor):
        self._processor = processor

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        parsed = self._processor.parse(text, ctx.language)
        if parsed.drops_all:
            return StageResult("", abort=True, flagged_word=parsed.flagged_word or None)
        return StageResult(parsed.text)


class Corrections:
    name = "corrections"
    final_only = False

    def __init__(self, corrections: CorrectionDict):
        self._corrections = corrections

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        return StageResult(self._corrections.apply(text))


class Vocabulary:
    """Listed terms the decoder nearly got, spelled as listed. On every pass:
    a name must not change under the reader when the final text comes."""
    name = "vocabulary"
    final_only = False

    def __init__(self, vocabulary: VocabularyLoader, corrections: CorrectionDict | None = None):
        self._vocabulary = vocabulary
        self._corrections = corrections
        self._built: tuple[object, NearMisses] | None = None

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        from voiceio.vocabulary import NearMisses
        terms = self._vocabulary.get_all()
        if not terms:
            return StageResult(text)
        keep = self._corrections.vocabulary_terms() if self._corrections is not None else []
        key = (terms, keep, ctx.language)
        built = self._built
        if built is None or built[0] != key:
            built = self._built = (key, NearMisses(
                terms, keep, ctx.language, remember=self._vocabulary.usage))
        return StageResult(built[1].apply(text))


class PostCorrect:
    """Opt-in constrained cloud LLM fix of misheard words (final only)."""
    name = "postcorrect"
    final_only = True

    def __init__(self, postcorrect: PostCorrector):
        self._pc = postcorrect

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        return StageResult(self._pc.correct(text))


class LLMCleanup:
    name = "llm"
    final_only = True

    def __init__(self, llm: LLMProcessor):
        self._llm = llm

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        return StageResult(self._llm.process(text))


class Editor(Protocol):
    """A model that edits a finished dictation: an LLM, or a tagger that only
    marks words to delete. Bounded in time, guarded (guard.check), and never
    raises: what it cannot do safely it returns as it came."""

    def is_available(self) -> bool: ...

    def edit(self, text: str, *, level: str, tone: str, language: str) -> str: ...


class Edit:
    """The model stage of "clean" and "polish": the first editor that is there."""
    name = "postcorrect"    # the latency log's name for the model's share
    final_only = True

    def __init__(self, editors: Sequence[Editor], level: str, tone: str = ""):
        self._editors = editors
        self._level = level
        self._tone = tone

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        editor = next((e for e in self._editors if e.is_available()), None)
        if editor is None:
            return StageResult(text)
        return StageResult(editor.edit(text, level=self._level, tone=self._tone, language=ctx.language))


class Prefix:
    """Marks dictated text (e.g. "[voice]"). Applied on every pass so the
    marker appears from the first streaming chunk."""
    name = "prefix"
    final_only = False

    def __init__(self, prefix: str):
        self.prefix = prefix

    def __call__(self, text: str, ctx: StageContext) -> StageResult:
        return StageResult(f"{self.prefix} {text}")

    def strip(self, text: str) -> str:
        if text.startswith(self.prefix):
            return text[len(self.prefix):].lstrip()
        return text
