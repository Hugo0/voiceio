"""Hotwords and prompts must never be combined with the sampling fallback."""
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
    assert len(m.calls) == 2
    assert m.calls[1]["hotwords"] is None and m.calls[1]["temperature"] == 0.0


def test_low_confidence_silence_is_not_a_failure():
    m = FakeModel([_seg("", logprob=-1.5, no_speech=0.9)], [_seg("x")])
    worker.decode(m, AUDIO, {"hotwords": "Kalshi"})
    assert len(m.calls) == 1


def test_sampling_is_the_last_resort_and_never_with_bias():
    loop = [_seg("go go go go go go", ratio=6.0)]
    m = FakeModel(loop, loop)
    worker.decode(m, AUDIO, {"hotwords": "Kalshi", "initial_prompt": "Send it."})
    assert [c.get("temperature") for c in m.calls] == [0.0, 0.0, None]     # None: the library's
    assert [bool(c["hotwords"] or c["initial_prompt"]) for c in m.calls] == [True, False, False]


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
    for secs, language in ((5, "en"), (40, "en"), (5, None)):
        m = WindowModel([loop], [loop])
        kwargs = {"language": language, "hotwords": "Kalshi", "initial_prompt": "Send it."}
        assert worker.decode_draft(m, _audio(secs), kwargs) == []
        assert [c["temperature"] for c in m.calls] == [0.0, 0.0]
        assert not m.calls[1]["hotwords"] and not m.calls[1]["initial_prompt"]


def test_timestamps_only_where_a_second_window_needs_them():
    for decode in (worker.decode, worker.decode_once, worker.decode_draft):
        for secs, without in ((5, True), (30, True), (31, False)):
            m = WindowModel([_seg("a")])
            decode(m, _audio(secs), {"language": "en"})
            assert m.calls[0]["without_timestamps"] is without


def test_an_unsure_draft_is_shown_all_the_same():
    m = WindowModel([_seg("mumble", logprob=-2.0)], [_seg("mumble", logprob=-2.0)])
    assert worker.decode_draft(m, _audio(5), {"language": "en"})[0].text == "mumble"


def test_a_final_gets_more_padding_than_a_draft():
    for secs, frames in ((5, 1500), (10, 2000), (20, 3000)):
        for decode in (worker.decode, worker.decode_once):
            m = WindowModel([_seg("a")])
            assert decode(m, _audio(secs), {"language": "en"})[0].text == "a"
            assert m.frames == [frames]


def test_a_failed_final_starts_over_with_the_fallback():
    loop = _seg("go go go go go go", ratio=6.0)
    m = WindowModel([loop], [loop], [_seg("go")])
    assert worker.decode(m, _audio(5), {"language": "en"})[0].text == "go"
    assert m.frames == [1500, 3000, 3000]


def test_a_pause_decode_gives_up_after_one_pass():
    for secs in (5, 25):
        m = WindowModel([_seg("go go go go go go", ratio=6.0)])
        assert worker.decode_once(m, _audio(secs), {"language": "en"}) is None
        assert len(m.calls) == 1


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
        assert d.decode_once(_audio(1)).text == "hi"
        d._read_with_timeout = lambda _secs: '{"failed": true}'
        assert d.decode_once(_audio(1)) is None
    assert sent[:3] == [{"beam_size": 1, "pass": "draft"}, {"beam_size": 5, "pass": "final"},
                        {"beam_size": 5, "pass": "once"}]
