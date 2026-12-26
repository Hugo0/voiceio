"""faster-whisper decoder in an isolated subprocess, with crash recovery.

Implements `voiceio.core.decoders.Decoder`. The model runs in its own process
(voiceio.core.decoders.faster_whisper.worker) so a native crash or hang costs a restart, not the daemon.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

from voiceio import memory
from voiceio.core.decoders.base import (
    Bias,
    BiasMode,
    Capabilities,
    DecodeError,
    DecodeResult,
    transcribe_timeout,
)
from voiceio.privacy import describe_transcript
from voiceio.tokens import HOTWORDS_TOKEN_BUDGET, PROMPT_TOKEN_BUDGET, truncate_to_tokens

if TYPE_CHECKING:
    from voiceio.config import ModelConfig

log = logging.getLogger(__name__)

MAX_RESTARTS = 3
# Ceiling on the worker's model-load handshake. A cached load is ~4s (worst
# observed: 53s), so this only trips on a genuinely stuck start — but it must
# also leave room for a cold first-run download. Unbounded, a start that hangs
# (blackholed network, see worker._load_model) holds the transcribe lock
# forever and every later dictation silently returns "".
WORKER_START_TIMEOUT = 300
# A crash-free stretch this long means earlier crashes were transient (suspend,
# device churn) rather than a fatal loop — reset the restart budget so three
# unrelated crashes spread over weeks don't permanently kill the daemon.
RESTART_RESET_SECS = 600


def auto_cpu_threads(lanes: int = 1) -> int:
    """Physical cores (≈ half the logical ones) shared across decode lanes,
    2..4 each. More doesn't pay: on a 7940HS whisper-small decodes 7.9s of
    audio in 4.6s at 4 threads and 4.7s at 8, and two lanes at 8 threads each
    collapse to 13.9s under load (6.0s at 4) — OpenMP oversubscription.

    Here and not in worker.py: importing that loads CTranslate2 and PyAV,
    which only the worker process needs."""
    return max(2, min(4, (os.cpu_count() or 8) // 2 // max(1, lanes)))


# Both processes start at once, and rotate and open the same worker.log.
_STDERR_LOCK = threading.Lock()


# Loudness normalization: Whisper's log-mel frontend is not scale-invariant at
# extremes, so too-quiet audio transcribes poorly. Normalize RMS toward a
# speech-typical level, but never amplify noise unboundedly and never push the
# peak into clipping.
_TARGET_RMS = 10 ** (-20 / 20)  # -20 dBFS
_MAX_GAIN = 10 ** (30 / 20)     # +30 dB cap
_PEAK_LIMIT = 10 ** (-1 / 20)   # -1 dBFS


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """RMS-normalize float32 audio toward -20 dBFS, peak-limited to -1 dBFS."""
    if len(audio) == 0:
        return audio
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if rms < 1e-6:  # digital silence — nothing to normalize
        return audio
    gain = min(_TARGET_RMS / rms, _MAX_GAIN)
    peak = float(np.max(np.abs(audio)))
    if peak * gain > _PEAK_LIMIT:
        gain = _PEAK_LIMIT / peak
    if abs(gain - 1.0) < 0.05:
        return audio
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


# Distil-Whisper checkpoints before large-v3 were distilled without prompt
# conditioning: a hotword/context prompt derails them. Measured on
# distil-small.en (our 115-token hotwords): 0, 33, 110 or 56 words for a
# 21-word clip depending only on max_new_tokens — WER 96% over 30 clips.
# distil-large-v3 trained with prompts half the time and is not affected.
_PROMPTLESS = re.compile(r"distil-(small|medium|large-v2)")


def capabilities_for(name: str) -> Capabilities:
    """What a Transcriber for `[model] name` can be biased with."""
    return Capabilities(bias=BiasMode.NONE) if _PROMPTLESS.search(name) \
        else Transcriber.capabilities


class Transcriber:
    """faster-whisper `Decoder`. Bias travels with each request; the object
    holds no per-recording state, so concurrent sessions can share it."""

    capabilities = Capabilities(
        bias=BiasMode.PROMPT | BiasMode.HOTWORDS,
        max_bias_tokens=HOTWORDS_TOKEN_BUDGET,
    )

    def __init__(self, cfg: ModelConfig, *, local_files_only: bool = False):
        self._cfg = cfg
        # Downloads off: the worker (and every restart of it) loads only
        # what is cached, never fetching a missing model.
        self._local_only = local_files_only
        self.name = f"faster-whisper:{cfg.name}"
        if cfg.beam_size != 5:   # scored separately from the default
            self.name += f"@beam{cfg.beam_size}"
        self.capabilities = capabilities_for(cfg.name)
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._closed = False
        self._restarts = 0
        self._last_crash_time = 0.0  # monotonic; for restart-budget reset
        # The worker has decoded once. On a CPU it reports READY before that.
        self._warm = False
        self._reader: tuple | None = None   # a read of the pipe nobody waits for now
        self._unread = 0                    # answers to requests given up on
        self._start_worker()

    def _start_worker(self, until_warm: bool = False) -> None:
        log.info(
            "Loading model '%s' (device=%s, compute_type=%s)...",
            self._cfg.name, self._cfg.device, self._cfg.compute_type,
        )
        # Whisper's codes have no region: "pt-BR" is "pt".
        language = self._cfg.language.strip().lower().replace("_", "-").split("-")[0]
        if language == "auto":
            language = ""

        args = json.dumps({
            "model": self._cfg.name,
            "device": self._cfg.device,
            "compute_type": self._cfg.compute_type,
            "cpu_threads": self._cfg.cpu_threads,
            "language": language or None,
            "local_files_only": self._local_only,
            "report_warm": True,
        })
        from voiceio.config import LOG_DIR, private_dir
        private_dir(LOG_DIR)
        self._stderr_path = LOG_DIR / "worker.log"
        # Append (rotating at 1 MB) so a crash's stack dump survives the restart.
        with _STDERR_LOCK:
            if self._stderr_path.exists() and self._stderr_path.stat().st_size > 1_000_000:
                self._stderr_path.replace(self._stderr_path.with_suffix(".log.1"))
            self._stderr_file = open(self._stderr_path, "a")
        self._warm = False
        self._reader, self._unread = None, 0
        self._proc = subprocess.Popen(
            # -P: `-m` alone imports from the working directory first, so voiceio
            # started in a folder with a six.py would run that file.
            [sys.executable, "-P", "-m", "voiceio.core.decoders.faster_whisper.worker", args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            text=True,
            env=memory.child_env(),
        )

        t0 = time.monotonic()
        try:
            ready = self._read_with_timeout(WORKER_START_TIMEOUT)
        except BaseException:   # Ctrl-C: a later decode would take READY for its answer
            self._kill_worker()
            raise
        if ready is None or ready.split(" ", 1)[0].strip() != "READY":
            self._kill_worker()
            if ready and ready.startswith("ERROR "):
                raise DecodeError(ready.removeprefix("ERROR ").strip())
            detail = "timed out" if ready is None else f"said {ready.strip()!r}"
            raise DecodeError(
                f"worker failed to start ({detail} after {time.monotonic() - t0:.0f}s)"
            )
        self.fell_back = "cpu-fallback: " in ready
        if fallback := ready.strip().partition("cpu-fallback: ")[2]:
            log.warning("GPU unusable, decoding on CPU instead: %s "
                        "(voiceio doctor shows the fix; model.device = \"cpu\" silences this)",
                        fallback)
        if until_warm and not self._read_warm():
            self._kill_worker()
            raise DecodeError("worker failed to start (the model loads, but its first decode "
                              f"ends the process; see {self._stderr_path})")
        elapsed = time.monotonic() - t0
        log.info("Model ready (%.1fs)", elapsed)

    def _read_warm(self) -> bool:
        """The line after READY: the first decode, of silence, worked."""
        self._warm = (self._read_with_timeout(WORKER_START_TIMEOUT) or "").strip() == "WARM"
        return self._warm

    def is_worker_alive(self) -> bool:
        """Check if the worker subprocess is still running."""
        return self._proc is not None and self._proc.poll() is None

    def _ensure_worker(self) -> None:
        """Restart worker if it has died."""
        if self._closed:
            raise DecodeError("transcriber closed")
        if self._proc is not None and self._proc.poll() is None:
            return
        if hasattr(self, "_stderr_path") and self._stderr_path.exists():
            try:
                stderr = self._stderr_path.read_text().strip()
                if stderr:
                    log.error("Worker stderr: %s", stderr[-500:])
            except OSError:
                pass
        # Reset the restart budget after a sustained crash-free period: three
        # transient crashes spread over weeks (suspend/device churn) must not
        # permanently disable the daemon. Only counts as sustained health if
        # we had actually crashed before (_last_crash_time set).
        now = time.monotonic()
        if (self._restarts > 0 and self._last_crash_time > 0
                and now - self._last_crash_time > RESTART_RESET_SECS):
            log.info(
                "Transcriber healthy for %.0fs since last crash, resetting restart budget",
                now - self._last_crash_time,
            )
            self._restarts = 0
        if self._restarts >= MAX_RESTARTS:
            raise RuntimeError(f"Transcriber worker crashed {MAX_RESTARTS} times, giving up")
        self._restarts += 1
        self._last_crash_time = now
        log.warning("Worker died, restarting (attempt %d/%d)", self._restarts, MAX_RESTARTS)
        # One that died before it had decoded anything is no better for being
        # READY again: this start counts only once it has decoded.
        self._start_worker(until_warm=not self._warm)

    def healthy(self) -> bool:
        return self.is_worker_alive()

    def recover(self) -> None:
        with self._lock:
            self._ensure_worker()

    def close(self) -> None:
        self.shutdown()

    def decode(self, audio: np.ndarray, *, final: bool = False,
               bias: Bias = Bias()) -> DecodeResult:
        """Decode audio. `final=True` marks the pass whose text the user
        keeps (streaming final / batch): it gets beam search; interim streaming
        passes stay greedy for latency.

        `bias.context` is appended to `bias.prompt` — incremental finalization
        conditions a tail decode on the already-frozen transcript so sentences
        stay coherent across the cut.
        """
        result = self._decode(audio, "final" if final else "draft", bias)
        assert result is not None   # only a "once" pass gives up
        return result

    def decode_once(self, audio: np.ndarray, *, bias: Bias = Bias()) -> DecodeResult | None:
        """A final decode without retries: None if the text looks failed."""
        return self._decode(audio, "once", bias)

    def _decode(self, audio: np.ndarray, kind: str, bias: Bias) -> DecodeResult | None:
        if not self.capabilities.bias:
            bias = Bias()   # a model that can't take a prompt gets none at all
        with self._lock:
            self._ensure_worker()

            duration = len(audio) / 16000
            t0 = time.monotonic()

            audio = normalize_audio(audio)
            audio_b64 = base64.b64encode(audio.tobytes()).decode("ascii")
            req = {"audio_b64": audio_b64, "options": {
                "beam_size": 1 if kind == "draft" else self._cfg.beam_size, "pass": kind}}
            # Cap the combined prompt. initial_prompt (recent transcripts) and
            # `context` (streaming's frozen-text tail) are both bounded in CHARS
            # by their callers, but nothing bounded their SUM in tokens — and
            # Whisper shares one 448-token budget across hotwords + prompt +
            # output. At ~171 tokens of prompt on top of a 223-token hotwords
            # list, only ~50 tokens were left to transcribe: freeze chunks hold
            # 45-60 words and were being cut off mid-sentence.
            prompt = "\n".join(p for p in (bias.prompt, bias.context) if p)
            if prompt:
                prompt = truncate_to_tokens(prompt, PROMPT_TOKEN_BUDGET, self._cfg.name)
                req["initial_prompt"] = prompt
            if bias.hotwords:
                req["hotwords"] = bias.hotwords
            proc = self._proc
            if proc is None or proc.stdin is None:
                raise DecodeError("worker shut down")
            # Read with a timeout scaled to the audio length (never kill a
            # long dictation mid-decode).
            timeout = transcribe_timeout(duration)
            try:
                result_line = self._ask(proc, req, timeout)
                if result_line == "" and not self._warm:
                    raise BrokenPipeError("worker died in its first decode")
            except (BrokenPipeError, OSError):
                log.warning("Worker pipe broken, restarting")
                self._kill_worker()
                self._ensure_worker()
                proc = self._proc
                if proc is None or proc.stdin is None:
                    raise DecodeError("worker unavailable after restart")
                result_line = self._ask(proc, req, timeout)
            if result_line is None:
                log.warning("Transcription timed out after %.0fs, killing worker "
                            "(stack dump in %s)", timeout, self._stderr_path)
                self._dump_worker_stack()
                # Kill only: this call fails regardless, so reloading the model
                # here would hold the lock through a multi-second start and
                # starve the pass that matters (the final one) behind it. The
                # next transcribe — or the health watchdog — restarts lazily.
                self._kill_worker()
                raise DecodeError(f"decode timed out after {timeout:.0f}s")

            try:
                result = json.loads(result_line)
            except (json.JSONDecodeError, TypeError):
                # Its length only: a line cut short can hold the transcript.
                log.warning("Invalid response from worker (%d characters)", len(result_line))
                raise DecodeError("invalid worker response")
            if result.get("failed"):
                self._restarts = 0
                return None
            text = result.get("text", "")

            elapsed = time.monotonic() - t0
            ratio = duration / elapsed if elapsed > 0 else 999
            # Transcript text stays at DEBUG: INFO lands in journald and the
            # rotating log, which must never become an archive of dictation.
            log.info(
                "Transcribed %.1fs audio in %.1fs (%.1fx realtime): %s",
                duration, elapsed, ratio, describe_transcript(text),
            )
            # Reset restart counter on success
            self._restarts = 0
            return DecodeResult(text, tuple(result.get("segments", ())), elapsed)

    def _ask(self, proc: subprocess.Popen, req: dict, timeout: float) -> str | None:
        """The answer to a request: "" when the worker died, None when it took
        too long. The request waits for the WARM of the worker's first decode:
        until then nothing reads the pipe, and a write that fills it would
        block without a timeout. Ctrl-C may end the wait: the next request
        first reads, and drops, the answer nobody took."""
        if not self._warm:
            line = self._read_with_timeout(timeout)
            if not line:
                return line
            self._warm = line.strip() == "WARM"
        while self._unread:
            line = self._read_with_timeout(timeout)
            if not line:
                return line
            self._unread -= 1
        try:
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
        except BaseException:
            self._kill_worker()   # half a request may be in the pipe
            raise
        self._unread += 1
        line = self._read_with_timeout(timeout)
        self._unread -= 1
        return line

    def _read_with_timeout(self, timeout: float) -> str | None:
        """Read a line from stdout with a timeout. A read that was given up on
        (timeout, Ctrl-C) still takes the next line, so the next call waits for
        that one: a second reader would leave its line with the first."""
        proc = self._proc
        if proc is None or proc.stdout is None:
            return None
        if self._reader is None:
            result, done = [None], threading.Event()

            def read():
                try:
                    result[0] = proc.stdout.readline()
                except (OSError, ValueError):
                    pass
                done.set()

            self._reader = done, result
            threading.Thread(target=read, daemon=True).start()
        done, result = self._reader
        # Not Thread.join(): one that Ctrl-C ends takes the thread for finished.
        if not done.wait(timeout):
            return None
        self._reader = None
        return result[0]

    def _dump_worker_stack(self) -> None:
        """Ask a hung worker to write its thread stacks to worker.log."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            os.kill(proc.pid, signal.SIGUSR1)
            time.sleep(0.3)
        except OSError:
            pass

    def _close_stderr(self) -> None:
        f = getattr(self, "_stderr_file", None)
        self._stderr_file = None
        if f is not None:
            try:
                f.close()
            except OSError:
                pass

    def _terminate_proc(self, proc: subprocess.Popen) -> None:
        """Terminate a worker subprocess and reap it (escalating to SIGKILL)."""
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except (subprocess.TimeoutExpired, OSError):
            try:
                proc.kill()
                proc.wait(timeout=2)
            except (subprocess.TimeoutExpired, OSError):
                pass
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def _kill_worker(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            self._terminate_proc(proc)
        self._close_stderr()

    def shutdown(self) -> None:
        """Graceful shutdown (never blocks behind a hung decode lock)."""
        self._closed = True
        proc, self._proc = self._proc, None
        try:
            if proc is not None and proc.poll() is None:
                acquired = self._lock.acquire(blocking=False)
                try:
                    if acquired and proc.stdin is not None:
                        try:
                            proc.stdin.write("QUIT\n")
                            proc.stdin.flush()
                            proc.wait(timeout=2)
                        except (BrokenPipeError, OSError, ValueError,
                                RuntimeError, subprocess.TimeoutExpired):
                            self._terminate_proc(proc)
                    else:
                        self._terminate_proc(proc)
                finally:
                    if acquired:
                        self._lock.release()
            elif proc is not None:
                for pipe in (proc.stdin, proc.stdout):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
        finally:
            self._close_stderr()

    def __del__(self):
        self._kill_worker()
