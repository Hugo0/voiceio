"""espeak-ng TTS engine — lightweight system fallback."""
from __future__ import annotations

import io
import logging
import shutil
import subprocess
import threading
import wave

import numpy as np

from voiceio.backends import ProbeResult
from voiceio.tts.base import check

log = logging.getLogger(__name__)


class EspeakEngine:
    name = "espeak"

    def probe(self) -> ProbeResult:
        if not shutil.which("espeak-ng"):
            return ProbeResult(ok=False, reason="espeak-ng not installed",
                               fix_hint="install espeak-ng")
        return ProbeResult(ok=True)

    def synthesize(self, text: str, voice: str, speed: float,
                   stop: threading.Event | None = None) -> tuple[np.ndarray, int]:
        """Synthesize text using espeak-ng --stdout."""
        check(stop)   # a sentence takes milliseconds: not worth interrupting
        wpm = int(175 * speed)
        cmd = ["espeak-ng", "--stdout", "-s", str(wpm)]
        if voice:
            cmd.extend(["-v", voice])
        else:
            cmd.extend(["-v", "en"])
        # Over stdin: an argument shows in the process list, and one that
        # starts with "-" was read as an option.
        cmd.append("--stdin")

        result = subprocess.run(cmd, input=text.encode(), capture_output=True, timeout=30)
        if result.returncode != 0:
            raise RuntimeError(f"espeak-ng failed: {result.stderr.decode()[:200]}")

        with wave.open(io.BytesIO(result.stdout), "rb") as wf:
            sample_rate = wf.getframerate()
            audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

        return audio, sample_rate

    def shutdown(self) -> None:
        pass
