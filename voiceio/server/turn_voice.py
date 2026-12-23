"""Has the speaker finished, judged by the voice before a pause?

A decoder ends nearly every fragment with a full stop, so its text says little
about that (turn_end.py), and it comes late. This model hears it: turn-1-mini
by p99lab (Apache-2.0), 5.3 million parameters that run along with the audio,
1 to 3 ms of one core for each 160 ms. The numbers behind its thresholds are in
docs/phone.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from voiceio.core.decoders.catalog import HubFiles
from voiceio.server.turn_end import Kind

__all__ = ["LANGUAGES", "TurnVoice", "VoiceStream", "voice_kind"]

NAME = "turn-1-mini"
_FILE = "turn-1-mini.step.int8dyn.onnx"
_HUB = HubFiles(
    "p99lab/turn-1-mini", "d548240397d5449901559eb09f87cdfcad70420e",
    ((f"onnx/{_FILE}", "a59a5b627190e7bf52a46dd25026ec8d4d0b01e1b0146643bb39161808c0619e", 7000932),
     ("LICENSE", "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4", 11357),
     ("NOTICE", "1b5e92d065b2dfbb6576de151f32fdb616625bbae3e3175f4ca0897252d117a3", 1977)))

# Trained on English; in Spanish it measured as well as a multilingual model.
# Nobody has measured the others.
LANGUAGES = ("en", "es")
_FINISHED, _UNCLEAR = 0.4, 0.3      # from these scores on

_STEP = 2560        # samples the model takes at a time (160 ms)
_FRAME = 320        # and it gives one score for each of these


def voice_kind(score: float) -> Kind:
    return "finished" if score >= _FINISHED else "unclear" if score >= _UNCLEAR else "trailing"


class TurnVoice:
    """The model. One for the server, with a `VoiceStream` for each turn."""

    def __init__(self, path: str | Path):
        import onnxruntime
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.start = {i.name: np.zeros(i.shape, np.float32)
                      for i in self._session.get_inputs() if i.name != "audio"}
        self._outputs = ["probs"] + [f"new_{name}" for name in self.start]
        self.step(np.zeros(_STEP, np.float32), self.start)      # the first one is slow

    @classmethod
    def fetch(cls) -> TurnVoice:
        """Loads it, after a download the first time."""
        from voiceio.core.decoders import fetch
        path = fetch.download_archive(NAME, "", "", 0, lambda d: (d / "onnx" / _FILE).is_file(),
                                      what=_FILE, hub=_HUB)
        return cls(path / "onnx" / _FILE)

    def step(self, audio: np.ndarray, state: dict) -> tuple[np.ndarray, dict]:
        scores, *new = self._session.run(self._outputs, {"audio": audio[None], **state})
        return scores, dict(zip(self.start, new))

    def stream(self) -> VoiceStream:
        return VoiceStream(self)


class VoiceStream:
    """One turn, heard from its start."""

    def __init__(self, model: TurnVoice):
        self._model = model
        self._state = model.start
        self._rest = np.zeros(0, np.float32)    # not a whole step yet
        self._score = 0.0

    def add(self, audio: np.ndarray) -> None:
        self._rest = np.concatenate([self._rest, audio])
        while len(self._rest) >= _STEP:
            scores, self._state = self._model.step(self._rest[:_STEP], self._state)
            self._score = float(scores[-1])
            self._rest = self._rest[_STEP:]

    def score(self) -> float:
        """0 to 1: how sure it is, by now, that the speaker has finished."""
        frames = len(self._rest) // _FRAME
        if not frames:
            return self._score
        # Ahead of its step, on a copy of the state.
        scores, _ = self._model.step(np.pad(self._rest, (0, _STEP - len(self._rest))), self._state)
        return float(scores[frames - 1])
