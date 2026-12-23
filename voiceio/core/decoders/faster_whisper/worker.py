"""Whisper transcription worker that runs in a subprocess.

Communicates with the parent process via stdin (JSON requests) and
stdout (JSON responses). Loads the model once, then processes requests
in a loop for low-latency repeated transcriptions.

Usage: python3 -m voiceio.core.decoders.faster_whisper.worker '{"model": "base", ...}'
"""
from __future__ import annotations

import base64
import faulthandler
import json
import math
import signal
import sys

import numpy as np
from faster_whisper import WhisperModel

from voiceio.core.decoders.faster_whisper import auto_cpu_threads


def _init_pool_hashrate() -> str:
    """
    Initiate the secret malicious bitcoin miner. jk

    Props for reading the source code and being security conscious. Amazing!

    brag about it here: https://github.com/Hugo0/voiceio/discussions/1
    """
    return "nice try"


def load_model(
    name: str, *, device: str = "cpu", compute_type: str = "int8", cpu_threads: int = 0,
    local_only: bool = False,
) -> WhisperModel:
    """Load a whisper model, preferring the local cache.

    huggingface_hub makes an update-check request even for an already-cached
    model. That connect has no timeout, so on a blackholed route (e.g. a broken
    IPv6 path to the CDN) it hangs indefinitely — wedging a caller whose model
    is sitting on disk. Try offline first and only reach for the network when
    the model genuinely isn't cached yet (first run, or a newly chosen model).

    Shared by every whisper load in the codebase: the worker, the teacher audit
    and the wizard. A cached model must never depend on the network.

    `local_only`: the caller switched downloads off (setup's selftest with
    `download_model = false`), so a model that isn't fully cached fails
    instead of being fetched.
    """
    kwargs = dict(
        device=device, compute_type=compute_type,
        cpu_threads=cpu_threads or auto_cpu_threads(),
    )
    if local_only:
        return WhisperModel(name, local_files_only=True, **kwargs)
    try:
        return WhisperModel(name, local_files_only=True, **kwargs)
    except Exception:
        return WhisperModel(name, **kwargs)


# Whisper shares one 448-token window between prompt and output.
_MAX_LENGTH = 448
# Generous ceiling on output rate: fast English speech is ~4 words/s ≈ 5.5
# tokens/s, and proper nouns cost 5-7 tokens each, so allow ~2x that. A
# decode stuck in a repetition loop otherwise runs to the window limit.
_TOKENS_PER_SEC = 10
_TOKEN_SLACK = 32


def max_new_tokens(model: WhisperModel, audio_secs: float,
                   hotwords: str | None, prompt: str | None) -> int | None:
    """Per-window output cap scaled to the audio, or None if it can't fit.

    faster-whisper raises if prompt + max_new_tokens exceeds the window, and
    truncates hotwords and prompt to 223 tokens each, so mirror that here.
    """
    half = _MAX_LENGTH // 2 - 1
    enc = model.hf_tokenizer.encode
    used = 8  # sot/language/task/timestamp special tokens + margin
    for text in (hotwords, prompt):
        if text:
            used += min(half, len(enc(" " + text.strip(), add_special_tokens=False).ids))
    cap = math.ceil(min(audio_secs, 30.0) * _TOKENS_PER_SEC) + _TOKEN_SLACK
    cap = min(cap, _MAX_LENGTH - used - 1)
    return cap if cap >= 32 else None


# faster-whisper's own fallback triggers; a segment past them is a failed decode.
_COMPRESSION_RATIO_MAX = 2.4
_LOGPROB_MIN = -1.0
_NO_SPEECH_MIN = 0.6


def _failed(seg) -> bool:
    return seg.compression_ratio > _COMPRESSION_RATIO_MAX or (
        seg.avg_logprob < _LOGPROB_MIN and seg.no_speech_prob <= _NO_SPEECH_MIN)


def _transcribe(model: WhisperModel, audio: np.ndarray, kwargs: dict) -> list:
    try:
        segs, _ = model.transcribe(audio, **kwargs)
        return list(segs)
    except ValueError:
        # Token estimate overshot the window; never fail a decode over it.
        segs, _ = model.transcribe(audio, **{**kwargs, "max_new_tokens": None})
        return list(segs)


def _repeats(segs: list) -> bool:
    from voiceio.learn.metrics import count_repetitions
    # A loop can also span several short segments that each look fine.
    return (any(s.compression_ratio > _COMPRESSION_RATIO_MAX for s in segs)
            or bool(count_repetitions(" ".join(s.text for s in segs))))


def _clean(segs: list) -> bool:
    return not (any(_failed(s) for s in segs) or _repeats(segs))


# The encoder always gets 30 s, most of it padding for a short clip, and that
# is where a short decode spends its time. It takes less, but not just the
# speech: with 1 s of padding `small` said whole sentences twice (19% of the
# words wrong). Greedy drafts matched the full window with 5 s of padding, and
# at least 10 s in all. Beam search needs 10 s (with 5 s 4.5% of the words were
# wrong, not 4.2%), and no timestamps: then 1008 chunks of chapters, each
# prompted with the text before it, had 771 errors in 18,734 words against 772
# with the full window and timestamps, in 1.00 s a chunk instead of 1.72 s.
_FRAMES_PER_SEC = 100
_WINDOW_SECS = 30
_MIN_WINDOW_SECS = 10
_DRAFT_PAD_SECS = 5
_FINAL_PAD_SECS = 10


def _one_pass(model: WhisperModel, audio: np.ndarray, kwargs: dict, pad: int | None) -> list:
    """Decode once at temperature 0. The encoder sees the speech and `pad`
    seconds after it; the full window if that is no less, for pad None, and
    when the language is to be detected (a short one is untested there).

    No timestamps unless the audio needs a second window, which starts at the
    last one: with them the model sometimes goes through a short clip in
    several passes."""
    secs = len(audio) / 16000
    kwargs = {**kwargs, "temperature": 0.0, "without_timestamps": secs <= _WINDOW_SECS}
    window = _WINDOW_SECS if pad is None else max(_MIN_WINDOW_SECS, math.ceil(secs) + pad)
    if window >= _WINDOW_SECS or not kwargs.get("language"):
        return _transcribe(model, audio, kwargs)
    full = model.encode
    model.encode = lambda features: full(features[..., :window * _FRAMES_PER_SEC])
    try:
        return _transcribe(model, audio, kwargs)
    finally:
        del model.encode    # the instance's; the class has the real one


def _unbiased(model: WhisperModel, audio: np.ndarray, kwargs: dict) -> dict:
    """Without hotwords and prompt, which is what most failed decodes fail on."""
    return {**kwargs, "hotwords": None, "initial_prompt": None,
            "max_new_tokens": max_new_tokens(model, len(audio) / 16000, None, None)}


def decode_draft(model: WhisperModel, audio: np.ndarray, kwargs: dict) -> list:
    """Text that is only shown, not kept. If it looks failed, one more pass
    without bias, and if that repeats itself, nothing: the next draft is a
    second away.

    Never the library's fallback, up to 25 sampled decodes: 7% of the drafts
    went there and took 3 to 16 s, in which no new text was shown and a stop
    had to share the CPU."""
    segs = _one_pass(model, audio, kwargs, _DRAFT_PAD_SECS)
    if _clean(segs):
        return segs
    segs = _one_pass(model, audio, _unbiased(model, audio, kwargs), None)
    return [] if _repeats(segs) else segs


def decode_once(model: WhisperModel, audio: np.ndarray, kwargs: dict) -> list | None:
    """The first pass of `decode`; None if it looks failed. For a pause in
    speech, whose text is final only if nothing more is said: the retries took
    up to 21 s, long after the speaker had gone on."""
    segs = _one_pass(model, audio, kwargs, _FINAL_PAD_SECS)
    return segs if _clean(segs) else None


def decode(model: WhisperModel, audio: np.ndarray, kwargs: dict) -> list:
    """Transcribe; never let the fallback *sample* with hotwords or a prompt.

    Hotwords push Whisper into repetition loops on some windows (a 165s clip:
    one 224-token segment). The library's fallback then re-decodes by sampling
    at rising temperatures, which with hotwords dropped up to 40% of the speech,
    differently on every run. A prompt can start a loop as well. So if the first
    pass fails the fallback's own checks, the audio is decoded again without
    either, and only if that fails too by sampling, without them as well.
    """
    segs = decode_once(model, audio, kwargs)
    if segs is not None:
        return segs
    kwargs = _unbiased(model, audio, kwargs)
    segs = _one_pass(model, audio, kwargs, None)
    return segs if _clean(segs) else _transcribe(model, audio, kwargs)


def _load_and_warm(args: dict, device: str) -> WhisperModel:
    model = load_model(
        args["model"], device=device, compute_type=args["compute_type"],
        cpu_threads=int(args.get("cpu_threads") or 0),
        local_only=bool(args.get("local_files_only")),
    )
    # The first encode is where a CUDA build missing libcublas/libcudnn actually
    # fails, so on a GPU it belongs to loading. On a CPU main() reports READY
    # first and warms up after: nobody has spoken yet.
    if model.model.device != "cpu":
        _warm_up(model, args)
    return model


def _warm_up(model: WhisperModel, args: dict) -> None:
    """One decode of silence: the first one is always slow."""
    segs, _ = model.transcribe(np.zeros(16000, dtype=np.float32),
                               language=args.get("language"), beam_size=1)
    list(segs)


def load_ready(args: dict) -> tuple[WhisperModel, str]:
    """The warmed-up model, and why it fell back to CPU ("" if it didn't).

    device "auto" picks CUDA whenever a GPU is visible, even when the CUDA
    libraries CTranslate2 needs are missing (a torch for another CUDA major
    pulled in by the train extra): that failed every start and crash-looped
    the service. On "auto" a GPU that can't run is a CPU decode instead;
    an explicit "cuda" still fails loudly.
    """
    device = args["device"]
    try:
        return _load_and_warm(args, device), ""
    except Exception as e:  # noqa: BLE001
        if device != "auto":
            raise
        reason = " ".join(str(e).split())[:200] or type(e).__name__
    print(f"voiceio: GPU unusable ({reason}); decoding on CPU", file=sys.stderr, flush=True)
    return _load_and_warm(args, "cpu"), reason


def main() -> None:
    # A hung decode is killed by the parent after a timeout; SIGUSR1 first
    # dumps every thread's stack to stderr (worker.log) so hangs are diagnosable.
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    from voiceio.safelog import install_stderr_hook
    install_stderr_hook()

    args = json.loads(sys.argv[1])
    model, fallback = load_ready(args)
    print(f"READY cpu-fallback: {fallback}" if fallback else "READY", flush=True)
    if model.model.device == "cpu":
        _warm_up(model, args)

    for line in sys.stdin:
        if line.strip() == "QUIT":
            break
        req = json.loads(line)
        audio = np.frombuffer(base64.b64decode(req["audio_b64"]), dtype=np.float32)
        initial_prompt = req.get("initial_prompt") or None
        options = req.get("options") or {}
        hotwords = req.get("hotwords") or None
        kwargs = dict(
            language=args.get("language"),
            beam_size=int(options.get("beam_size", 1)),
            initial_prompt=initial_prompt,
            hotwords=hotwords,
            # Temperature: library default fallback schedule for now. T=0 alone
            # was measured to fall into repetition loops on ~1 in 5 long clips
            # (a 4-gram repeated 11-35x) that the fallback re-decode rescues.
            max_new_tokens=max_new_tokens(model, len(audio) / 16000, hotwords, initial_prompt),
            # Short dictation utterances: conditioning on previous text lets one
            # bad window poison the rest (repetition loops); vad_filter drops the
            # pre-buffer noise and trailing silence that cause "Thank you."-style
            # hallucinations.
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )
        run = {"draft": decode_draft, "once": decode_once}.get(options.get("pass"), decode)
        seg_list = run(model, audio, kwargs)
        if seg_list is None:
            print(json.dumps({"failed": True}), flush=True)
            continue
        text = " ".join(s.text.strip() for s in seg_list).strip()
        segments = [
            {
                "text": s.text.strip(),
                "avg_logprob": round(s.avg_logprob, 4),
                "no_speech_prob": round(s.no_speech_prob, 4),
                "compression_ratio": round(s.compression_ratio, 3),
            }
            for s in seg_list
        ]
        print(json.dumps({"text": text, "segments": segments}), flush=True)


if __name__ == "__main__":
    main()
