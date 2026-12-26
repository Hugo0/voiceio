"""Parakeet / sherpa-onnx: one recognizer, per-stream hotwords, chunking,
default selection, model download. sherpa-onnx is faked: no weights."""
from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import threading
import types

import numpy as np
import pytest

from voiceio import config
from voiceio.config import ModelConfig
from voiceio.core.decoders import BiasMode, build_decoder, catalog, fetch, sherpa
from voiceio.core.decoders.base import Bias, DecodeError
from voiceio.core.decoders.sherpa import SherpaFeatures, SherpaTransducer, Tokenizer

# conftest replaces `sherpa.features` in every test; keep the real one.
REAL_FEATURES = sherpa.features

# Upstream sherpa-onnx >= 2.0.2: both fixes, length_reward only per stream.
FIXED = SherpaFeatures(installed=True, length_reward=True, pretokenized_hotwords=True)
# voiceio's old patched build: from_transducer(length_reward=…) as well.
PATCHED = SherpaFeatures(True, True, True, length_reward_kwarg=True)
TOKENS = "\n".join(f"{p} {i}" for i, p in enumerate(
    ["<unk>", "▁K", "al", "▁Kal", "sh", "hi", "shi", "▁", "K", "a", "l", "s", "h", "i",
     "▁H", "▁Hy", "per", "p", "e", "r", "y", "H", "▁k", "k", "er"])) + "\n"


class FakeSherpa:
    """Records recognizers built and the hotwords of every stream."""

    def __init__(self, text="hello world", block: threading.Event | None = None):
        self.created: list[dict] = []
        self.streams: list[dict] = []
        self.text = text
        self.block = block
        self.running = 0
        self.max_running = 0
        fake = self

        class Stream:
            def __init__(self, hotwords):
                self.rec = {"hotwords": hotwords, "samples": 0}
                fake.streams.append(self.rec)

            def set_option(self, key, value):
                assert isinstance(value, str)
                self.rec[key] = value

            def accept_waveform(self, sr, a):
                assert sr == 16000 and a.dtype == np.float32
                self.rec["samples"] = len(a)

            @property
            def result(self):
                return types.SimpleNamespace(text=f" {fake.text} ")

        class Rec:
            def create_stream(self, hotwords=None):
                return Stream(hotwords)

            def decode_stream(self, s):
                fake.running += 1
                fake.max_running = max(fake.max_running, fake.running)
                if fake.block is not None:
                    fake.block.wait(5)
                fake.running -= 1

        class OfflineRecognizer:
            @staticmethod
            def from_transducer(**kw):
                fake.created.append(kw)
                return Rec()

            @staticmethod
            def from_cohere_transcribe(**kw):
                fake.created.append(kw)
                return Rec()

        self.module = types.SimpleNamespace(OfflineRecognizer=OfflineRecognizer)


@pytest.fixture
def fake(monkeypatch):
    f = FakeSherpa()
    monkeypatch.setitem(sys.modules, "sherpa_onnx", f.module)
    monkeypatch.setattr(sherpa, "features", lambda: FIXED)
    return f


def _model_dir(tmp_path):
    for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
        (tmp_path / name).write_text("x")
    (tmp_path / "tokens.txt").write_text(TOKENS, encoding="utf-8")
    return tmp_path


def _audio(secs: float) -> np.ndarray:
    return np.full(int(secs * 16000), 0.1, dtype=np.float32)


# ── tokenizer ────────────────────────────────────────────────────────────

def test_tokenizer_merges_by_rank_like_sentencepiece_bpe(tmp_path):
    tok = Tokenizer(_model_dir(tmp_path) / "tokens.txt")
    assert tok.encode("Kalshi") == ["▁Kal", "shi"]
    assert tok.encode("Hyper Kalshi") == ["▁Hy", "per", "▁Kal", "shi"]
    assert tok.encode("Kalshi™") is None          # a character with no piece
    assert "<unk>" not in tok.bpe_vocab() and "▁Kal\t-3\n" in tok.bpe_vocab()


# ── the decoder ──────────────────────────────────────────────────────────

def test_one_recognizer_and_per_stream_pretokenized_proper_nouns(fake, tmp_path):
    dec = SherpaTransducer(_model_dir(tmp_path), label="parakeet-tdt-0.6b-v2")
    assert dec.capabilities.bias == BiasMode.UNBOUNDED
    assert dec.name == "sherpa:parakeet-tdt-0.6b-v2"
    kw = fake.created[0]
    assert kw["decoding_method"] == "modified_beam_search"
    assert (kw["max_active_paths"], kw["hotwords_score"]) == (4, 2.0)
    assert "length_reward" not in kw, "upstream from_transducer has no such kwarg"
    assert "hotwords_file" not in kw and kw["modeling_unit"] == "bpe"
    assert (tmp_path / "bpe.vocab").exists()

    out = dec.decode(_audio(2), final=True, bias=Bias(hotwords="Kalshi, kalshi, Hyper, a/b"))
    assert out.text == "hello world"
    # Lowercase (mined jargon) and unusable terms never become hotwords.
    assert fake.streams[-1]["hotwords"] == "▁Kal shi/▁Hy per"
    assert fake.streams[-1]["length_reward"] == "0.5"   # per stream, as upstream reads it
    dec.decode(_audio(2), bias=Bias(hotwords="Hyper"))
    dec.decode(_audio(2), bias=Bias())
    assert [s["hotwords"] for s in fake.streams[1:]] == ["▁Hy per", None]
    assert len(fake.created) == 1, "a new hotword set must never reload the model"


def test_patched_build_also_gets_length_reward_at_load(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(sherpa, "features", lambda: PATCHED)
    dec = SherpaTransducer(_model_dir(tmp_path))
    assert fake.created[0]["length_reward"] == 0.5
    dec.decode(_audio(1), bias=Bias(hotwords="Kalshi"))
    assert fake.streams[-1]["length_reward"] == "0.5"
    assert fake.streams[-1]["hotwords"] == "▁Kal shi"


def _sherpa_module(version, *, config_attr=False, pretokenized_flag=False):
    """A sherpa_onnx module shaped like a given release (set_option on the
    stream in every one, as 2.0.1 already has it)."""
    class OfflineRecognizerConfig:
        pass
    if config_attr:
        OfflineRecognizerConfig.length_reward = 0.0

    class OfflineRecognizer:
        @staticmethod
        def from_transducer(encoder, decoder, joiner, tokens, num_threads=1,
                            decoding_method="greedy_search", max_active_paths=4):
            raise AssertionError("not called")

        @staticmethod
        def from_cohere_transcribe(encoder, decoder, tokens, num_threads=1, language=""):
            raise AssertionError("not called")

    mod = types.SimpleNamespace(OfflineRecognizer=OfflineRecognizer,
                                OfflineRecognizerConfig=OfflineRecognizerConfig,
                                OfflineStream=type("OfflineStream", (), {"set_option": None}))
    if version is not None:
        mod.__version__ = version
    if pretokenized_flag:
        mod.HOTWORDS_PRETOKENIZED = True
    return mod


@pytest.mark.parametrize("module, expected", [
    (_sherpa_module("2.0.2"), SherpaFeatures(True, True, True, False)),
    (_sherpa_module("2.0.4"), SherpaFeatures(True, True, True, False)),
    (_sherpa_module("2.0.10"), SherpaFeatures(True, True, True, False, cohere_v2=True)),
    (_sherpa_module("2.1.0.dev20261201+cuda"),
     SherpaFeatures(True, True, True, False, cohere_v2=True)),
    (_sherpa_module("3.0"), SherpaFeatures(True, True, True, False, cohere_v2=True)),
    (_sherpa_module("2.0.1"), SherpaFeatures(True, False, False, False)),
    (_sherpa_module("1.13.8"), SherpaFeatures(True, False, False, False)),
    (_sherpa_module("2.0.1+cuda12"), SherpaFeatures(True, False, False, False)),
    (_sherpa_module(None), SherpaFeatures(True, False, False, False)),
    (_sherpa_module("weird"), SherpaFeatures(True, False, False, False)),
    # voiceio's patched wheels (built off 1.13.x/2.0.x).
    (_sherpa_module("1.13.4", config_attr=True, pretokenized_flag=True),
     SherpaFeatures(True, True, True, True)),
    (_sherpa_module("2.0.1", config_attr=True), SherpaFeatures(True, True, False, True)),
], ids=["2.0.2", "2.0.4", "2.0.10", "2.1-dev", "3.0", "2.0.1", "1.13.8", "2.0.1-local", "no-version",
        "junk-version", "patched", "patched-no-pretok"])
def test_features_detects_upstream_by_version_and_patched_builds_by_signal(
        monkeypatch, module, expected):
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    REAL_FEATURES.cache_clear()
    try:
        assert REAL_FEATURES() == expected
    finally:
        REAL_FEATURES.cache_clear()


def test_features_patched_kwarg_found_by_signature(monkeypatch):
    mod = _sherpa_module("2.0.1")

    class OfflineRecognizer:
        @staticmethod
        def from_transducer(encoder, length_reward=0.0):
            pass
    mod.OfflineRecognizer = OfflineRecognizer
    monkeypatch.setitem(sys.modules, "sherpa_onnx", mod)
    REAL_FEATURES.cache_clear()
    try:
        assert REAL_FEATURES() == SherpaFeatures(True, True, False, True)
    finally:
        REAL_FEATURES.cache_clear()


def test_features_without_sherpa(monkeypatch):
    monkeypatch.setitem(sys.modules, "sherpa_onnx", None)   # import raises ImportError
    REAL_FEATURES.cache_clear()
    try:
        assert REAL_FEATURES() == SherpaFeatures()
    finally:
        REAL_FEATURES.cache_clear()


def test_sherpa_tokenization_fallback_passes_terms(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(sherpa, "features", lambda: SherpaFeatures(True, True, False))
    dec = SherpaTransducer(_model_dir(tmp_path))
    dec.decode(_audio(1), bias=Bias(hotwords="Kalshi, Hyper Kalshi"))
    assert fake.streams[-1]["hotwords"] == "Kalshi/Hyper Kalshi"


def test_without_the_tdt_fix_decodes_greedy_and_unbiased(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(sherpa, "features", lambda: SherpaFeatures(True, False, False))
    dec = build_decoder(ModelConfig(name=f"sherpa:{_model_dir(tmp_path)}"))
    assert dec.capabilities.bias == BiasMode.NONE
    assert dec.name.endswith("@greedy_search")
    assert dec.decode(_audio(1), bias=Bias(hotwords="Kalshi")).text == "hello world"
    kw = fake.created[-1]
    assert kw["decoding_method"] == "greedy_search" and "length_reward" not in kw
    assert fake.streams[-1]["hotwords"] is None and "length_reward" not in fake.streams[-1]


def test_long_audio_is_decoded_in_pieces_of_at_most_30s(fake, tmp_path):
    dec = SherpaTransducer(_model_dir(tmp_path))
    audio = _audio(70)
    audio[int(25 * 16000):int(25.4 * 16000)] = 0.0   # a pause to cut at
    out = dec.decode(audio, final=True)
    sizes = [s["samples"] for s in fake.streams]
    assert sum(sizes) == len(audio) and all(n <= 30 * 16000 for n in sizes)
    assert len(sizes) == 3 and 24.5 * 16000 < sizes[0] <= 25.5 * 16000
    assert out.text == "hello world hello world hello world"


def test_empty_audio_is_silence_not_an_error(fake, tmp_path):
    dec = SherpaTransducer(_model_dir(tmp_path))
    assert dec.decode(np.zeros(0, dtype=np.float32)).text == ""


def test_decodes_run_concurrently_so_stop_never_queues(monkeypatch, tmp_path):
    gate = threading.Event()
    f = FakeSherpa(block=gate)
    monkeypatch.setitem(sys.modules, "sherpa_onnx", f.module)
    monkeypatch.setattr(sherpa, "features", lambda: FIXED)
    dec = SherpaTransducer(_model_dir(tmp_path))
    assert dec.draft is dec   # lets stop decode past a pending freeze
    threads = [threading.Thread(target=dec.decode, args=(_audio(1),)) for _ in range(2)]
    for t in threads:
        t.start()
    for _ in range(200):
        if f.running == 2:
            break
        threading.Event().wait(0.01)
    assert f.max_running == 2
    assert not dec.wait_idle(timeout=0.05)
    gate.set()
    for t in threads:
        t.join(5)
    assert dec.wait_idle(timeout=1)


def test_engine_errors_are_decode_errors(fake, tmp_path):
    dec = SherpaTransducer(_model_dir(tmp_path))

    def boom(s):
        raise RuntimeError("ort")
    dec._rec.decode_stream = boom
    with pytest.raises(DecodeError):
        dec.decode(_audio(1))
    assert dec.wait_idle(timeout=1)


# ── default selection ────────────────────────────────────────────────────

def test_default_is_parakeet_only_when_sherpa_has_the_fix(monkeypatch):
    assert catalog.default_model("en") == "small"     # conftest: no sherpa
    monkeypatch.setattr(sherpa, "features", lambda: SherpaFeatures(True, False, False))
    assert catalog.default_model("en") == "small"
    monkeypatch.setattr(sherpa, "features", lambda: SherpaFeatures(True, True, False))
    assert catalog.default_model("en") == catalog.PARAKEET
    assert catalog.default_model("es") == catalog.PARAKEET_ULTRA
    assert catalog.default_model("ja") == "small"      # outside Parakeet's languages


def _on_disk(root, name):
    d = root / name
    d.mkdir()
    for f in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        (d / f).write_bytes(b"")


def test_an_update_never_swaps_a_downloaded_v3_for_a_download(monkeypatch, tmp_path):
    from voiceio.setup import speech
    monkeypatch.setattr(sherpa, "features", lambda: FIXED)
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    _on_disk(tmp_path, catalog.PARAKEET_V3)
    assert catalog.default_model("de") == catalog.PARAKEET_V3
    assert catalog.default_model("en") == catalog.PARAKEET
    choices = speech.model_choices("de")
    assert [c[0] for c in choices[:2]] == [catalog.PARAKEET_V3, catalog.PARAKEET_ULTRA]
    assert speech.default_choice(choices) == 0
    _on_disk(tmp_path, catalog.PARAKEET_ULTRA)
    assert catalog.default_model("de") == catalog.PARAKEET_ULTRA


def test_doctor_names_ultra_to_v3_users_but_not_for_english(monkeypatch):
    from voiceio.health import _decoder_status
    monkeypatch.setattr(sherpa, "features", lambda: FIXED)
    cfg = config.Config()
    cfg.model.name, cfg.model.language = catalog.PARAKEET_V3, "de"
    assert f"voiceio models use {catalog.PARAKEET_ULTRA}" in _decoder_status(cfg)["Decoder"]
    cfg.model.language = "en"
    assert catalog.PARAKEET_ULTRA not in _decoder_status(cfg)["Decoder"]
    cfg.model.name, cfg.model.language = catalog.PARAKEET_ULTRA, "de"
    assert "models use" not in _decoder_status(cfg)["Decoder"]


def test_config_resolves_unset_or_auto_name_but_an_explicit_choice_wins(monkeypatch, tmp_path):
    monkeypatch.setattr(sherpa, "features", lambda: FIXED)
    path = tmp_path / "c.toml"
    path.write_text('[model]\nlanguage = "en"\n')
    assert config.load(path).model.name == catalog.PARAKEET
    path.write_text('[model]\nname = "auto"\n')
    assert config.load(path).model.name == catalog.PARAKEET
    for explicit in ("small", "/home/u/.local/share/voiceio/learn/models/v0001-small-x/ct2"):
        path.write_text(f'[model]\nname = "{explicit}"\n')
        assert config.load(path).model.name == explicit
    monkeypatch.setattr(sherpa, "features", lambda: SherpaFeatures())
    path.write_text('[model]\nlanguage = "en"\n')
    assert config.load(path).model.name == "small"


def test_runtime_and_whisper_detection():
    assert catalog.runtime_of(catalog.PARAKEET) == "sherpa-onnx"
    assert catalog.runtime_of("sherpa:/models/x") == "sherpa-onnx"
    assert catalog.is_whisper("small") and catalog.is_whisper("/learn/models/v1/ct2")
    assert not catalog.is_whisper(catalog.PARAKEET)
    m = catalog.info(catalog.PARAKEET)
    assert m.url.startswith("https://github.com/k2-fsa/sherpa-onnx/releases/")
    assert m.sha256s and all(len(h) == 64 for h in m.sha256s) and "huggingface" not in m.url


def test_every_downloaded_model_pins_valid_sha256s():
    for m in catalog.CATALOG:
        if m.url:
            assert m.sha256s, m.name
            assert all(len(h) == 64 and int(h, 16) >= 0 for h in m.sha256s), m.name


def test_parakeet_pins_both_the_reuploaded_and_the_old_archive():
    # Hugo0/voiceio#9: sherpa-onnx re-uploaded both archives on 2026-11-07,
    # and v3 again on 2026-12-14 (k2-fsa/sherpa-onnx#4510).
    v3 = catalog.info(catalog.PARAKEET_V3).sha256s
    assert "a2bc508667e1016024d4a335627c1f3d866a0b9e70a2279fed299b18e756e3d1" in v3
    assert "1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9" in v3
    assert "5793d0fd397c5778d2cf2126994d58e9d56b1be7c04d13c7a15bb1b4eafb16bf" in v3
    v2 = catalog.info(catalog.PARAKEET).sha256s
    assert "6fc4426b54aa549a0019b8a75b8dea59164e71790a37ac56a045ad57f915f714" in v2
    assert "157c157bc51155e03e37d2466522a3a737dd9c72bb25f36eb18912964161e1ad" in v2


def test_pins_accepts_a_string_or_a_tuple():
    assert catalog.pins("") == ()
    assert catalog.pins("AB") == ("ab",)
    assert catalog.pins(("a", "b")) == ("a", "b")
    assert catalog.ModelInfo("x", "sherpa-onnx", "1", "x", BiasMode.UNBOUNDED,
                             sha256="cd").sha256s == ("cd",)


def test_catalog_model_is_fetched_on_first_use(fake, monkeypatch, tmp_path):
    got = []
    (tmp_path / "m").mkdir()
    model = _model_dir(tmp_path / "m")
    monkeypatch.setattr(fetch, "download", lambda name, **k: got.append(name) or model)
    dec = build_decoder(ModelConfig(name=catalog.PARAKEET))
    assert got == [catalog.PARAKEET] and dec.name == f"sherpa:{catalog.PARAKEET}"


def test_no_download_when_sherpa_is_missing(monkeypatch):
    monkeypatch.setattr(fetch, "download", lambda *a, **k: pytest.fail("downloaded"))
    with pytest.raises(DecodeError, match="sherpa-onnx not installed"):
        build_decoder(ModelConfig(name=catalog.PARAKEET))


# ── download ─────────────────────────────────────────────────────────────

def _tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for name, data in (("encoder.int8.onnx", b"e"), ("decoder.int8.onnx", b"d"),
                           ("joiner.int8.onnx", b"j"), ("tokens.txt", TOKENS.encode()),
                           ("encoder.int8.weights", b"w"),
                           ("test_wavs/0.wav", b"w")):
            info = tarfile.TarInfo(f"sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _serve(monkeypatch, body: bytes):
    class Resp(io.BytesIO):
        headers = {"Content-Length": str(len(body))}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=0: Resp(body))


def _entry(monkeypatch, body: bytes, sha256=None):
    m = catalog.ModelInfo("pk-test", "sherpa-onnx", "1", "x", BiasMode.UNBOUNDED,
                          url="https://github.com/x.tar.bz2",
                          sha256=hashlib.sha256(body).hexdigest() if sha256 is None else sha256,
                          size_mb=1)
    monkeypatch.setattr(fetch, "info", lambda name: m if name == "pk-test" else None)


def test_download_verifies_and_unpacks_without_sample_wavs(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    body = _tarball()
    _entry(monkeypatch, body)
    _serve(monkeypatch, body)
    seen = []
    path = fetch.download("pk-test", progress=lambda d, t: seen.append((d, t)))
    assert path == tmp_path / "pk-test" and fetch.is_downloaded("pk-test")
    assert not (path / "test_wavs").exists()
    assert (path / "encoder.int8.weights").is_file()     # the encoder is nothing without it
    assert seen[-1] == (len(body), len(body))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pk-test"]   # no leftovers


def test_download_with_a_bad_checksum_leaves_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    body = _tarball()
    _entry(monkeypatch, body)
    _serve(monkeypatch, body[:-10] + b"0123456789")
    with pytest.raises(OSError, match="checksum"):
        fetch.download("pk-test")
    assert list(tmp_path.iterdir()) == []


def test_patched_wheel_is_picked_for_this_python_and_cpu():
    sums = ("aa  sherpa_onnx-1.13.8-cp312-cp312-linux_x86_64.whl\n"
            "bb  sherpa_onnx-1.13.8-cp313-cp313-manylinux_2_28_x86_64.whl\n"
            "cc  sherpa_onnx-1.13.8-cp313-cp313-linux_aarch64.whl\n")
    assert fetch.patched_sherpa_wheel(sums, (3, 13), "x86_64") == (
        "sherpa_onnx-1.13.8-cp313-cp313-manylinux_2_28_x86_64.whl", "bb")
    assert fetch.patched_sherpa_wheel(sums, (3, 11), "x86_64") is None


# ── learn / doctor / eval ────────────────────────────────────────────────

def test_learn_says_fine_tunes_are_unused_while_parakeet_decodes(monkeypatch):
    from voiceio.cli import learn
    monkeypatch.setattr(learn, "_cfg", lambda: types.SimpleNamespace(
        model=ModelConfig(name=catalog.PARAKEET)))
    assert "parakeet-tdt-0.6b-v2" in learn._whisper_unused()
    monkeypatch.setattr(learn, "_cfg", lambda: types.SimpleNamespace(
        model=ModelConfig(name="small")))
    assert learn._whisper_unused() == ""


def test_maintain_labels_but_does_not_train_for_an_unused_whisper(monkeypatch, capsys):
    """A decoder maintain can't retrain (whisper.cpp): a Whisper fine-tune would
    go unused. (While Parakeet dictates, maintain retrains Parakeet.)"""
    import argparse

    from voiceio.cli import learn
    from voiceio.config import LearnConfig
    monkeypatch.setattr(learn, "_cfg", lambda: types.SimpleNamespace(
        model=ModelConfig(name="whispercpp:/models/ggml-small.bin"), learn=LearnConfig()))
    labeled = []
    monkeypatch.setattr(learn, "cmd_label", lambda a: labeled.append(a))
    monkeypatch.setattr(learn, "_announce_learning", lambda n: None)
    monkeypatch.setattr(learn, "_train", lambda *a, **k: pytest.fail("trained"))
    learn._maintain(argparse.Namespace(), LearnConfig())
    assert labeled and "not retraining" in capsys.readouterr().out


def test_doctor_reports_the_decoder(monkeypatch):
    from voiceio.health import _decoder_status, _learning_status
    cfg = config.Config()
    cfg.model.name = catalog.PARAKEET
    assert "not installed" in _decoder_status(cfg)["Decoder"]
    monkeypatch.setattr(sherpa, "features", lambda: SherpaFeatures(True, False, False))
    assert "NO vocabulary biasing" in _decoder_status(cfg)["Decoder"]
    monkeypatch.setattr(sherpa, "features", lambda: FIXED)
    assert "pre-tokenized" in _decoder_status(cfg)["Decoder"]
    assert _learning_status(cfg)["Voice model"] == f"stock ({catalog.PARAKEET})"
    cfg.data.retain_audio = True
    assert "parakeet-tdt-0.6b-v2 --remote" in _learning_status(cfg)["Voice model"]
    cfg.model.name = catalog.PARAKEET_ULTRA
    assert "--base parakeet-tdt-0.6b-v3 --remote" in _learning_status(cfg)["Voice model"]
    cfg.model.name = "small"
    assert catalog.PARAKEET in _decoder_status(cfg)["Decoder"]
    cfg.model.language = "es"
    assert catalog.PARAKEET_ULTRA in _decoder_status(cfg)["Decoder"]
    cfg.model.language = "ja"
    assert _decoder_status(cfg) == {}


def test_eval_results_are_found_for_sherpa_models(monkeypatch, tmp_path):
    import json

    from voiceio.learn import evaluate, metrics
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "eval-1.json").write_text(json.dumps({
        "decoder": f"sherpa:{catalog.PARAKEET}", "dataset": "v1", "mode": "offline",
        "metrics": metrics.METRICS_VERSION, "wer": 0.07}))
    monkeypatch.setattr(evaluate, "learn_dir", lambda: tmp_path)
    assert evaluate.latest(catalog.PARAKEET, "v1", beam=2)["wer"] == 0.07
    assert evaluate.latest("small", "v1") is None


def test_wizard_offers_parakeet_first_only_where_it_can_bias(monkeypatch):
    from voiceio.setup import speech
    assert speech.model_choices("en") == speech.MODELS
    monkeypatch.setattr(sherpa, "features", lambda: FIXED)
    choices = speech.model_choices("en")
    assert choices[0][0] == catalog.PARAKEET and speech.default_choice(choices) == 0
    assert not any("recommended" in c[2] for c in choices[1:])
    # Every other language Ultra speaks gets Ultra, as `default_model` says; the rest Whisper.
    for language in catalog.PARAKEET_V3_LANGUAGES - {"en"}:
        choices = speech.model_choices(language)
        assert choices[0][0] == catalog.PARAKEET_ULTRA == catalog.default_model(language)
        assert choices[1][0] == catalog.PARAKEET_V3     # a pinned one survives a rerun of setup
        assert sum("recommended" in c[2] for c in choices) == 1
        assert speech.default_choice(choices) == 0
    for language in ("ja", "auto"):
        assert speech.model_choices(language) == [m for m in speech.MODELS if m[0] != "distil-large-v3"]


def test_download_accepts_any_pinned_sha256(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    body = _tarball()
    _entry(monkeypatch, body, sha256=("0" * 64, hashlib.sha256(body).hexdigest()))
    _serve(monkeypatch, body)
    assert fetch.download("pk-test") == tmp_path / "pk-test"


def test_checksum_mismatch_names_every_pin_and_the_issue_tracker(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    body = _tarball()
    _entry(monkeypatch, body, sha256=("a" * 64, "b" * 64))
    _serve(monkeypatch, body)
    with pytest.raises(OSError) as e:
        fetch.download("pk-test")
    msg = str(e.value)
    assert "checksum mismatch" in msg and "download again" in msg
    assert "aaaaaaaaaaaa… or bbbbbbbbbbbb…" in msg
    assert "re-uploaded" in msg and "https://github.com/Hugo0/voiceio/issues" in msg
    assert sorted(p.name for p in tmp_path.iterdir()) == []   # nothing left behind


def test_download_without_a_pin_refuses_before_fetching(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    _entry(monkeypatch, b"", sha256=())
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("fetched"))
    with pytest.raises(OSError, match="no pinned sha256"):
        fetch.download("pk-test")


def test_collapse_loops_drops_3x_phrase_repeats_and_keeps_natural_speech():
    # 4x back-to-back 3-word loop -> collapsed to 1 copy
    looped = "Okay, check the log. Check the log. Check the log. Check the log. Done."
    assert sherpa.collapse_loops(looped) == "Okay, check the log. Done."

    # 1-2 word emphases and 2x phrase repeats stay intact
    emph = "No, no, no, I said very very good! Check the log. Check the log."
    assert sherpa.collapse_loops(emph) == emph


def test_sherpa_decode_collapses_loops_and_uses_gentler_hotwords_for_finetunes(fake, tmp_path):
    fake.text = "alpha beta gamma alpha beta gamma alpha beta gamma tail"
    run_dir = tmp_path / "run1"
    (run_dir / "sherpa").mkdir(parents=True)
    model_dir = _model_dir(run_dir / "sherpa")
    (run_dir / "train.json").write_text('{"base": "parakeet-tdt-0.6b-v2"}\n', encoding="utf-8")

    dec = build_decoder(ModelConfig(name=f"sherpa:{model_dir}"))
    assert fake.created[-1]["hotwords_score"] == sherpa.FINETUNE_HOTWORDS_SCORE
    assert dec.decode(_audio(1.0), final=True).text == "alpha beta gamma tail"

    # Non-finetuned sherpa dir keeps stock HOTWORDS_SCORE
    plain_dir = tmp_path / "stock_sherpa"
    plain_dir.mkdir()
    _model_dir(plain_dir)
    build_decoder(ModelConfig(name=f"sherpa:{plain_dir}"))
    assert fake.created[-1]["hotwords_score"] == sherpa.HOTWORDS_SCORE


# ── Cohere Transcribe 2.0 on sherpa-onnx ─────────────────────────────────

COHERE_OK = SherpaFeatures(True, True, True, cohere_v2=True)
COHERE_TOKENS = "<unk> 0\n<|startoftranscript|> 4\n<|verbatim|> 221\n<|clean|> 222\n▁the 300\n"


def _cohere_dir(path, *, int8=False):
    path.mkdir(parents=True, exist_ok=True)
    suffix = ".int8.onnx" if int8 else ".onnx"
    for stem in ("cohere-encoder", "cohere-decoder"):
        (path / f"{stem}{suffix}").write_text("x")
    (path / "tokens.txt").write_text(COHERE_TOKENS, encoding="utf-8")
    return path


@pytest.fixture
def cohere_fake(fake, monkeypatch):
    monkeypatch.setattr(sherpa, "features", lambda: COHERE_OK)
    return fake


def test_cohere_catalog_entries_are_sherpa_models_without_biasing():
    for name in (catalog.COHERE_NANO_ONNX, catalog.COHERE_NANO_ONNX_INT8):
        m = catalog.info(name)
        assert m.runtime == "sherpa-onnx" and catalog.runtime_of(name) == "sherpa-onnx"
        assert m.license == "Apache-2.0" and m.bias == BiasMode.NONE
        assert set(m.languages.split(",")) == catalog.COHERE_LANGUAGES
        assert m.url.startswith("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/")
        assert len(m.sha256s) == 1 and m.size_mb > 400
        assert catalog.is_sherpa_cohere(name) and catalog.family(name) == "cohere"
        # Not what `voiceio learn` fine-tunes (that is the PyTorch model).
        assert not catalog.is_cohere(name) and not catalog.is_parakeet(name)
    assert "int8" not in catalog.info(catalog.COHERE_NANO_ONNX).url
    assert not catalog.is_sherpa_cohere(catalog.PARAKEET)
    assert not catalog.is_sherpa_cohere(catalog.COHERE_NANO)
    assert catalog.default_model("en") == "small", "never a default by itself"


def test_a_cohere_export_dir_is_recognized_by_its_tokens(tmp_path):
    coh = _cohere_dir(tmp_path / "coh")
    assert catalog.is_sherpa_cohere(f"sherpa:{coh}") and catalog.family(f"sherpa:{coh}") == "cohere"
    pk = _model_dir(tmp_path)
    assert not catalog.is_sherpa_cohere(f"sherpa:{pk}")
    assert not catalog.is_sherpa_cohere("sherpa:/does/not/exist")


def test_cohere_builds_from_cohere_transcribe_clean_and_unbiased(cohere_fake, tmp_path):
    dec = sherpa.SherpaCohere(_cohere_dir(tmp_path / "m", int8=True), threads=3,
                              language="de", label=catalog.COHERE_NANO_ONNX_INT8)
    kw = cohere_fake.created[0]
    assert kw["encoder"].endswith("cohere-encoder.int8.onnx")
    assert kw["decoder"].endswith("cohere-decoder.int8.onnx")
    assert kw["tokens"].endswith("tokens.txt") and kw["num_threads"] == 3
    assert kw["language"] == "de" and "joiner" not in kw and "hotwords_score" not in kw
    assert dec.name == f"sherpa:{catalog.COHERE_NANO_ONNX_INT8}"
    assert dec.capabilities.bias == BiasMode.NONE
    out = dec.decode(_audio(2), final=True, bias=Bias(hotwords="Kalshi"))
    assert out.text == "hello world"
    stream = cohere_fake.streams[-1]
    assert stream["transcript_mode"] == "clean" and stream["hotwords"] is None
    sherpa.SherpaCohere(tmp_path / "m", transcript_mode="verbatim").decode(_audio(1))
    assert cohere_fake.streams[-1]["transcript_mode"] == "verbatim"
    assert dec.decode(_audio(0)).text == ""


@pytest.mark.parametrize("configured, used", [
    ("en", "en"), ("ja", "ja"), ("auto", "auto"), ("", "auto"), ("sv", "en")])
def test_cohere_language_from_config_or_auto(cohere_fake, tmp_path, configured, used):
    sherpa.SherpaCohere(_cohere_dir(tmp_path), language=configured)
    assert cohere_fake.created[-1]["language"] == used


def test_cohere_long_audio_is_decoded_in_pieces(cohere_fake, tmp_path):
    dec = sherpa.SherpaCohere(_cohere_dir(tmp_path))
    dec.decode(_audio(70))
    assert len(cohere_fake.streams) == 3
    assert all(s["samples"] <= 30 * 16000 for s in cohere_fake.streams)


def test_cohere_refuses_a_sherpa_onnx_that_cannot_decode_it(fake, monkeypatch, tmp_path):
    # 2.0.4 loads the v2 export, then returns "" from every decode.
    monkeypatch.setattr(fetch, "download", lambda *a, **k: pytest.fail("downloaded"))
    with pytest.raises(DecodeError, match=r"sherpa-onnx>=2\.0\.5"):
        build_decoder(ModelConfig(name=catalog.COHERE_NANO_ONNX))
    with pytest.raises(DecodeError, match="can't run Cohere"):
        sherpa.SherpaCohere(_cohere_dir(tmp_path))
    assert fake.created == []


def test_cohere_catalog_model_is_fetched_and_built(cohere_fake, monkeypatch, tmp_path):
    got = []
    model = _cohere_dir(tmp_path / "m")
    monkeypatch.setattr(fetch, "download", lambda name, **k: got.append(name) or model)
    dec = build_decoder(ModelConfig(name=catalog.COHERE_NANO_ONNX, language="fr", cpu_threads=2))
    assert got == [catalog.COHERE_NANO_ONNX] and isinstance(dec, sherpa.SherpaCohere)
    assert cohere_fake.created[-1]["language"] == "fr"
    assert cohere_fake.created[-1]["num_threads"] == 2
    # A local export by path decodes the same way.
    dec = build_decoder(ModelConfig(name=f"sherpa:{model}"))
    assert isinstance(dec, sherpa.SherpaCohere) and dec.name == "sherpa:m"


def test_capabilities_of_a_cohere_export_without_loading_it(cohere_fake):
    from voiceio.core.decoders import capabilities_of
    assert capabilities_of(ModelConfig(name=catalog.COHERE_NANO_ONNX)).bias == BiasMode.NONE
    assert capabilities_of(ModelConfig(name=catalog.PARAKEET)).bias == BiasMode.UNBOUNDED


def test_cohere_download_needs_no_joiner(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for name, data in (("cohere-encoder.onnx", b"e"), ("cohere-decoder.onnx", b"d"),
                           ("tokens.txt", COHERE_TOKENS.encode()), ("test_wavs/en.wav", b"w")):
            info = tarfile.TarInfo(f"sherpa-onnx-cohere-transcribe-2.0-nano/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    body = buf.getvalue()
    m = catalog.ModelInfo(catalog.COHERE_NANO_ONNX, "sherpa-onnx", "1", "x", BiasMode.NONE,
                          url="https://github.com/x.tar.bz2",
                          sha256=hashlib.sha256(body).hexdigest(), size_mb=1)
    monkeypatch.setattr(fetch, "info", lambda name: m)
    _serve(monkeypatch, body)
    assert not fetch.is_downloaded(catalog.COHERE_NANO_ONNX)
    path = fetch.download(catalog.COHERE_NANO_ONNX)
    assert fetch.is_downloaded(catalog.COHERE_NANO_ONNX) and not (path / "test_wavs").exists()
    assert not fetch.is_complete(path), "not a transducer"


def test_doctor_and_models_list_explain_the_cohere_export(monkeypatch, capsys):
    from voiceio.cli import models
    from voiceio.health import _decoder_status, _learning_status
    cfg = config.Config()
    cfg.model.name = catalog.COHERE_NANO_ONNX
    assert "not installed" in _decoder_status(cfg)["Decoder"]
    monkeypatch.setattr(sherpa, "features", lambda: FIXED)
    assert "sherpa-onnx>=2.0.5" in _decoder_status(cfg)["Decoder"]
    assert "sherpa-onnx>=2.0.5" in models._sherpa_note(catalog.COHERE_NANO_ONNX)
    assert models._sherpa_note(catalog.PARAKEET) == ""
    monkeypatch.setattr(sherpa, "features", lambda: COHERE_OK)
    assert "NO vocabulary biasing" in _decoder_status(cfg)["Decoder"]
    assert models._sherpa_note(catalog.COHERE_NANO_ONNX) == ""
    assert "not this export" in _learning_status(cfg)["Voice model"]
    monkeypatch.setattr(config, "load", lambda *a, **k: cfg)
    models.cmd_list(types.SimpleNamespace())
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if catalog.COHERE_NANO_ONNX + " " in ln)
    assert "sherpa-onnx" in line and "none" in line and "Apache-2.0" in line
    assert line.startswith("* ")


def test_models_use_refuses_the_cohere_export_on_an_old_sherpa(monkeypatch):
    from voiceio.cli import models
    monkeypatch.setattr(sherpa, "features", lambda: FIXED)
    monkeypatch.setattr(models, "_download", lambda n: pytest.fail("downloaded"))
    monkeypatch.setattr(config, "set_value", lambda *a: pytest.fail("set"))
    with pytest.raises(SystemExit, match="2.0.5"):
        models.cmd_use(types.SimpleNamespace(name=catalog.COHERE_NANO_ONNX))


def test_a_pinned_parakeet_stays_on_the_menu_beside_cohere(monkeypatch):
    from types import SimpleNamespace

    from voiceio.core.decoders import cohere
    from voiceio.setup import speech
    monkeypatch.setattr(sherpa, "features", lambda: FIXED)
    monkeypatch.setattr(cohere, "features", lambda: SimpleNamespace(usable=True))
    for language, parakeets in (("de", [catalog.PARAKEET_ULTRA, catalog.PARAKEET_V3]),
                                ("en", [catalog.PARAKEET])):
        choices = speech.model_choices(language)
        names = [c[0] for c in choices]
        assert names[:len(parakeets) + 1] == [catalog.COHERE_NANO, *parakeets]
        assert speech.default_choice(choices) == 0
        assert sum("recommended" in c[2] for c in choices) == 1
    assert [c[0] for c in speech.model_choices("sv")[:2]] == [catalog.PARAKEET_ULTRA, catalog.PARAKEET_V3]


def test_doctors_training_hint_names_a_stock_model_for_a_fine_tune_elsewhere(monkeypatch, tmp_path):
    from voiceio.health import _learning_status
    run = tmp_path / "run"
    (run / "sherpa").mkdir(parents=True)
    (run / "train.json").write_text('{"base": "parakeet-tdt-0.6b-v3"}')
    cfg = config.Config()
    cfg.model.name, cfg.data.retain_audio = f"sherpa:{run / 'sherpa'}", True
    assert "--base parakeet-tdt-0.6b-v3 --remote" in _learning_status(cfg)["Voice model"]
