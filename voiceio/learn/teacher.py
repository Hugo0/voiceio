"""Teacher labeling: a stronger model transcribes the user's clips once.

There is no ground truth for someone's own dictation, and hand-labelling
hours of it won't happen. A second model, run offline with the *whole*
vocabulary as context and no latency budget, writes a draft: the user reviews
the spans that matter (vocabulary terms, disagreements with the live output).

Better than Whisper small, not better than Cohere: on 12 public speakers it got
20 % of the words wrong and Cohere Nano 16 %. Cohere therefore learns only from
reviewed texts (cli/learn.py, _checked_only).

Differences from the live decode, all deliberate:
  * a larger model (default large-v3-turbo)
  * VAD off: the live VAD drops quiet word onsets, exactly where jargon dies
  * the full vocabulary rendered into the prompt, not just the ~35 hotwords
  * word timestamps, so labels can be cut into ≤30s training windows
"""
from __future__ import annotations

import logging
import os
import time
import wave
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from voiceio.learn.store import Clip, Segment, add_label, load_labels

log = logging.getLogger(__name__)

DEFAULT_TEACHER = "large-v3-turbo"


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def trim_trailing_silence(audio: np.ndarray, vad=None, *,
                          stop_press_sample: int | None = None,
                          pad_secs: float = 0.4,
                          min_trim_secs: float = 0.3, sr: int = 16000) -> np.ndarray:
    """Trim silent stop-tails past the last VAD speech + `pad_secs`.

    When `stop_press_sample` is given (matching `audio_source.voiced_end`),
    everything before the stop press is always preserved verbatim and only
    trailing silence after `stop_press_sample` is trimmed. If VAD hears no
    speech at all, `audio` is returned unchanged.
    """
    if len(audio) == 0:
        return audio
    if vad is None:
        try:
            from voiceio.vad import SileroVad
            vad = SileroVad(threshold=0.5)
        except Exception:  # noqa: BLE001 — onnxruntime missing: keep untrimmed
            return audio
    vad.reset()
    step = 512
    last_speech_end = 0
    for pos in range(0, len(audio) - step + 1, step):
        if vad.is_speech(audio[pos:pos + step]):
            last_speech_end = pos + step
    if last_speech_end == 0:
        return audio
    floor = max(0, int(stop_press_sample)) if stop_press_sample is not None else 0
    keep = min(len(audio), max(floor, last_speech_end + int(pad_secs * sr)))
    if len(audio) - keep < int(min_trim_secs * sr):
        return audio
    return audio[:keep]


class WhisperTeacher:
    def __init__(self, model: str = DEFAULT_TEACHER, *, device: str = "auto",
                 compute_type: str = "int8", vocabulary: Iterable[str] = (),
                 language: str = "en", threads: int = 0, trim_tail: bool = False):
        from voiceio.core.decoders.faster_whisper.worker import load_model
        self.name = f"teacher:{model}"
        # A background batch job (see cli.learn._yield_cpu); `[learn] threads`.
        self._model = load_model(model, device=device, compute_type=compute_type,
                                 cpu_threads=threads or max(4, (os.cpu_count() or 8) // 2))
        self._language = None if language in ("", "auto") else language   # None: detect
        self.last_language: str | None = self._language
        terms = [t for t in vocabulary if t]
        # Prompt, not hotwords: hotwords are capped at 223 tokens; a prompt
        # of the most important terms still biases spelling. The tokenizer
        # truncates from the front, so put the bulk first, best terms last.
        self._prompt = ", ".join(reversed(terms)) or None
        self._trim_tail = trim_tail
        self._vad = None
        if trim_tail:
            try:
                from voiceio.vad import SileroVad
                self._vad = SileroVad(threshold=0.5)
            except Exception:  # noqa: BLE001
                self._vad = None

    def transcribe(self, audio: np.ndarray, *,
                   stop_press_sample: int | None = None) -> tuple[Segment, ...]:
        if stop_press_sample is not None or (self._trim_tail and self._vad is not None):
            audio = trim_trailing_silence(
                audio, self._vad, stop_press_sample=stop_press_sample)
        segs, info = self._model.transcribe(
            audio, language=self._language, beam_size=5, vad_filter=False,
            initial_prompt=self._prompt, condition_on_previous_text=False,
            # Library-default temperature fallback: slower on hard windows but
            # it rescues repetition loops, and a teacher has time to spare.
        )
        self.last_language = getattr(info, "language", None) or self._language
        return tuple(Segment(round(s.start, 2), round(s.end, 2), s.text.strip())
                     for s in segs if s.text.strip())


def label_clips(clips: Iterable[Clip], teacher: WhisperTeacher, *,
                relabel: bool = False, limit: int | None = None,
                progress: Callable[[int, Clip, float], None] | None = None) -> int:
    """Teacher-label clips that have no label yet. Returns how many."""
    have = load_labels()
    done = 0
    for clip in clips:
        if limit is not None and done >= limit:
            break
        if not relabel and clip.audio in have:
            continue
        t0 = time.monotonic()
        try:
            segments = teacher.transcribe(
                load_wav(clip.path), stop_press_sample=clip.stop_press_sample)
        except Exception:  # noqa: BLE001 — one bad file must not stop a batch
            log.exception("teacher failed on %s", clip.audio)
            continue
        add_label(clip.audio, segments, teacher.name,
                  language=getattr(teacher, "last_language", None))
        done += 1
        if progress:
            progress(done, clip, time.monotonic() - t0)
    return done
