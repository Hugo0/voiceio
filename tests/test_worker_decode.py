"""Hotwords must never be combined with the sampling fallback."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from voiceio.core.decoders.faster_whisper import worker


def _seg(text="ok", ratio=1.5, logprob=-0.3, no_speech=0.01):
    return SimpleNamespace(text=text, compression_ratio=ratio, avg_logprob=logprob,
                           no_speech_prob=no_speech, tokens=[1, 2])


class FakeModel:
    def __init__(self, with_hotwords, without_hotwords):
        self.calls: list[dict] = []
        self._with, self._without = with_hotwords, without_hotwords
        self.hf_tokenizer = SimpleNamespace(
            encode=lambda s, add_special_tokens=False: SimpleNamespace(ids=s.split()))

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        return iter(self._with if kw.get("hotwords") else self._without), None


AUDIO = np.zeros(16000 * 5, dtype=np.float32)


def test_hotwords_decode_greedily_and_keep_a_clean_result():
    m = FakeModel([_seg("Kalshi")], [_seg("kalchi")])
    segs = worker.decode(m, AUDIO, {"hotwords": "Kalshi", "max_new_tokens": 80})
    assert [s.text for s in segs] == ["Kalshi"]
    assert len(m.calls) == 1 and m.calls[0]["temperature"] == 0.0


def test_a_looping_hotwords_decode_is_redone_without_them():
    m = FakeModel([_seg("go go go go go go", ratio=6.0)], [_seg("go")])
    segs = worker.decode(m, AUDIO, {"hotwords": "Kalshi", "max_new_tokens": 80})
    assert [s.text for s in segs] == ["go"]
    retry = m.calls[1]
    assert retry["hotwords"] is None and "temperature" not in retry  # library fallback


def test_low_confidence_silence_is_not_a_failure():
    m = FakeModel([_seg("", logprob=-1.5, no_speech=0.9)], [_seg("x")])
    worker.decode(m, AUDIO, {"hotwords": "Kalshi"})
    assert len(m.calls) == 1


def test_without_hotwords_the_library_fallback_is_untouched():
    m = FakeModel([], [_seg("hello")])
    worker.decode(m, AUDIO, {"hotwords": None})
    assert len(m.calls) == 1 and "temperature" not in m.calls[0]


def test_a_loop_spread_over_segments_is_redone_without_hotwords():
    loop = [_seg("because it should not work out in the complex world")] * 4
    m = FakeModel(loop, [_seg("because it should not work out")])
    segs = worker.decode(m, AUDIO, {"hotwords": "Kalshi"})
    assert [s.text for s in segs] == ["because it should not work out"]


# ── drafts: a smaller encoder window ─────────────────────────────────────

class WindowModel(FakeModel):
    """Notes how many frames reach the encoder in each decode; `results` are
    the segments of each decode in turn."""

    def __init__(self, *results):
        super().__init__([], [])
        self.results, self.frames = list(results), []

    def encode(self, features):
        self.frames.append(features.shape[-1])

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        self.encode(np.zeros((80, 3000), dtype=np.float32))   # padded to 30 s
        return iter(self.results.pop(0)), None


def _audio(secs):
    return np.zeros(int(16000 * secs), dtype=np.float32)


def test_a_draft_encodes_the_speech_and_a_little_padding():
    for secs, frames in ((2, 1000), (5, 1000), (8.2, 1400), (24, 2900)):
        m = WindowModel([_seg("hi")])
        assert worker.decode_draft(m, _audio(secs), {"language": "en"})[0].text == "hi"
        assert m.frames == [frames], secs


def test_long_or_undetected_audio_keeps_the_full_window():
    for secs, language in ((26, "en"), (60, "en"), (5, None)):
        m = WindowModel([_seg("hi")])
        worker.decode_draft(m, _audio(secs), {"language": language})
        assert m.frames == [3000]


def test_a_failed_draft_is_decoded_again_with_the_full_window():
    for bad in (_seg("go go go go go go go go", ratio=6.0), _seg("mumble", logprob=-2.0)):
        m = WindowModel([bad], [_seg("go")])
        assert worker.decode_draft(m, _audio(5), {"language": "en"})[0].text == "go"
        assert m.frames == [1000, 3000]


def test_a_draft_never_starts_the_sampling_fallback():
    """25 sampled decodes for text that is only shown held up the next drafts
    and the stop for up to 16 s."""
    loop = _seg("go go go go go go go go", ratio=6.0)
    for secs, kwargs, passes in ((5, {"language": "en"}, 2),
                                 (40, {"language": "en"}, 1),
                                 (40, {"language": "en", "hotwords": "Kalshi"}, 2),
                                 (5, {"language": None}, 1)):
        m = WindowModel([loop], [loop])
        assert worker.decode_draft(m, _audio(secs), kwargs) == []
        assert [c["temperature"] for c in m.calls] == [0.0] * passes
        assert not (passes == 2 and m.calls[1].get("hotwords"))


def test_an_unsure_draft_is_shown_all_the_same():
    m = WindowModel([_seg("mumble", logprob=-2.0)], [_seg("mumble", logprob=-2.0)])
    assert worker.decode_draft(m, _audio(5), {"language": "en"})[0].text == "mumble"


def test_a_final_after_a_draft_has_the_full_window():
    m = WindowModel([_seg("a")], [_seg("b")])
    worker.decode_draft(m, _audio(5), {"language": "en"})
    worker.decode(m, _audio(5), {"language": "en"})
    assert m.frames == [1000, 3000]


def test_only_drafts_are_marked_as_drafts():
    import json
    from unittest.mock import MagicMock, patch

    from voiceio.config import ModelConfig
    from voiceio.core.decoders.faster_whisper import Transcriber

    sent = []
    with patch.object(Transcriber, "_start_worker"), \
            patch.object(Transcriber, "_ensure_worker"), \
            patch.object(Transcriber, "_read_with_timeout", return_value='{"text": "hi"}'):
        d = Transcriber(ModelConfig(name="small"))
        d._proc = MagicMock()
        d._proc.stdin.write = lambda line: sent.append(json.loads(line)["options"])
        for final in (False, True):
            assert d.decode(_audio(1), final=final).text == "hi"
    assert sent == [{"beam_size": 1, "draft": True}, {"beam_size": 5, "draft": False}]
