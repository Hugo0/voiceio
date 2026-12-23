"""Hotwords and prompts must never be combined with the sampling fallback."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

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

    def encode(self, features):
        pass

    def generate_with_fallback(self, *args):
        raise AssertionError("no decode here reaches the library's generate")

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
    segs = worker.decode(m, AUDIO, {"language": "en", "hotwords": "Kalshi", "max_new_tokens": 80})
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
    worker.decode(m, AUDIO, {"language": "en", "hotwords": "Kalshi", "initial_prompt": "Send it."})
    assert [c.get("temperature") for c in m.calls] == [0.0, 0.0, None]     # None: the library's
    assert [bool(c["hotwords"] or c["initial_prompt"]) for c in m.calls] == [True, False, False]


def test_over_30_s_only_the_failed_window_is_sampled():
    """One bad window used to start a long recording over, up to three times."""
    audio = np.zeros(16000 * 40, dtype=np.float32)
    loop = [_seg("go go go go go go", ratio=6.0)]
    m = FakeModel(loop, loop)
    worker.decode(m, audio, {"language": "en", "initial_prompt": "Send it."})
    assert [c.get("temperature") for c in m.calls] == [None]    # window by window, in one go
    assert m.calls[0]["initial_prompt"] == "Send it."
    m = FakeModel(loop, loop)
    worker.decode(m, audio, {"language": "en", "hotwords": "Kalshi"})
    assert [(c["hotwords"], c.get("temperature")) for c in m.calls] == [("Kalshi", 0.0), (None, None)]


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


def test_timestamps_only_where_the_text_may_not_fit_in_one_pass():
    for decode in (worker.decode, worker.decode_once, worker.decode_draft):
        for secs, language, without in ((5, "en", True), (30, "ja", True), (31, "en", False),
                                        (5, "hi", False), (5, "bn", False), (5, None, False)):
            m = WindowModel([_seg("a")])
            decode(m, _audio(secs), {"language": language})
            assert m.calls[0].get("without_timestamps", False) is without
            if not without:
                assert m.frames == [3000]


class LimitModel(FakeModel):
    """Speech of `words` words, one token each, and CTranslate2's limit: half
    of prompt + max_new_tokens. As in faster-whisper, a decode with timestamps
    goes on where the last one stopped, one without has nothing to go on from."""

    def __init__(self, words):
        super().__init__([], [])
        self.words = [f"w{i}" for i in range(words)]

    def generate_with_fallback(self, encoded, prompt, tokenizer, options):
        total = min(448, len(prompt) + (options.max_new_tokens or 448))
        n = min(total // 2, total - len(prompt))
        return (SimpleNamespace(sequences_ids=[encoded[:n]]), -0.3, 0.0, 1.5)

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        left, segs = self.words, []
        prompt = [0] * (4 + len((kw.get("initial_prompt") or "").split()))
        while left:
            self.encode(np.zeros((80, 3000), dtype=np.float32))
            options = SimpleNamespace(max_new_tokens=kw["max_new_tokens"])
            said = self.generate_with_fallback(left, prompt, None, options)[0].sequences_ids[0]
            segs.append(_seg(" ".join(said)))
            left = left[len(said):] if not kw.get("without_timestamps") else []
        return iter(segs), None


def _said(model, decode, secs, language, prompt=None):
    limit = worker.max_new_tokens(model, secs, None, prompt)
    segs = decode(model, _audio(secs), {"language": language, "initial_prompt": prompt,
                                        "max_new_tokens": limit})
    return " ".join(s.text for s in segs).split()


def test_text_is_never_cut_off_at_the_token_limit():
    """Hindi needs 12 tokens a second, not 3 as English: half of what was said
    in 11 s was missing, without a trace."""
    for decode in (worker.decode, worker.decode_draft):
        for words, secs, language, prompt in (
                (141, 11, "hi", None), (400, 11, "bn", None),
                (73, 11, "en", None),                   # 290 words a minute
                (180, 11, "en", None), (223, 25, "zh", None),   # past any estimate
                (180, 11, "en", "word " * 150)):
            m = LimitModel(words)
            assert _said(m, decode, secs, language, prompt) == m.words, (decode, words, language)


def test_the_limit_is_the_one_that_max_new_tokens_gives():
    """Fast English fits in one pass; it was cut at half of the limit."""
    m = LimitModel(120)
    assert _said(m, worker.decode, 11, "en") == m.words
    assert len(m.calls) == 1


def test_a_pause_decode_that_was_cut_off_is_no_final_text():
    m = LimitModel(180)
    kwargs = {"language": "en", "max_new_tokens": worker.max_new_tokens(m, 11, None, None)}
    assert worker.decode_once(m, _audio(11), kwargs) is None


def test_a_hindi_clip_is_decoded_to_its_end(tmp_path):
    """The real model, where it is already on this machine."""
    import shutil
    import subprocess
    import wave
    if not shutil.which("espeak-ng"):
        pytest.skip("no espeak-ng")
    try:
        model = worker.load_model("small", local_only=True, cpu_threads=4)
    except Exception:  # noqa: BLE001
        pytest.skip("whisper small is not downloaded")
    text = "मैं कल सुबह बाज़ार गया था। वहाँ मैंने बहुत सारी सब्ज़ियाँ खरीदीं।"
    subprocess.run(["espeak-ng", "-v", "hi", "-w", tmp_path / "hi.wav", text], check=True)
    with wave.open(str(tmp_path / "hi.wav")) as w:
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16) / 32768
    at = np.arange(0, len(pcm) / rate, 1 / 16000)
    audio = np.interp(at, np.arange(len(pcm)) / rate, pcm).astype(np.float32)
    segs = worker.decode(model, audio, {
        "language": "hi", "beam_size": 5, "vad_filter": True,
        "max_new_tokens": worker.max_new_tokens(model, len(audio) / 16000, None, None)})
    assert len(" ".join(s.text for s in segs)) > 0.7 * len(text)


def test_the_model_is_left_as_it_was():
    m = LimitModel(10)
    _said(m, worker.decode, 5, "en")
    assert "encode" not in vars(m) and "generate_with_fallback" not in vars(m)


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
