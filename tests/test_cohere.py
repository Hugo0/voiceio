"""Cohere Transcribe 2.0 decoder: catalog, dynamic int8, PEFT LoRA merge,
decode protocol, and error handling. All ML deps are faked (no weights)."""
from __future__ import annotations

import json
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from voiceio.config import ModelConfig
from voiceio.core.decoders import BiasMode, build_decoder, capabilities_of, catalog
from voiceio.core.decoders.base import DecodeError, Decoder
from voiceio.core.decoders.cohere import (
    CohereDecoder,
    CohereFeatures,
    resolve_source,
)


def _install_fake_stack(monkeypatch, *, text: str = "hello world", cuda: bool = False, bf16_cpu: bool = True):
    """Install lightweight fake torch, transformers, and peft modules."""
    state: dict = {
        "loaded": [],
        "quantized": 0,
        "peft_loaded": [],
        "merged": 0,
        "threads": None,
        "requests": [],
    }

    class FakeTensor:
        def __init__(self, data, floating=True):
            self.data = data
            self._floating = floating
            self.device = "cpu"
            self.dtype = "float32"

        def is_floating_point(self):
            return self._floating

        def to(self, device=None, dtype=None):
            if device is not None:
                self.device = device
            if dtype is not None:
                self.dtype = dtype
            return self

    class FakeModel:
        def __init__(self, src):
            self.src = src
            self.device = "cpu"
            self.is_eval = False

        def eval(self):
            self.is_eval = True
            return self

        def to(self, device):
            self.device = device
            return self

        def generate(self, **kwargs):
            state["last_generate_kwargs"] = kwargs
            return [[1, 2, 3]]

    class FakeProcessor:
        def __init__(self, src):
            self.src = src

        def apply_transcription_request(self, wav, *, language, transcript_mode):
            state["requests"].append({
                "samples": len(wav),
                "language": language,
                "transcript_mode": transcript_mode,
            })
            return {
                "input_features": FakeTensor(wav, floating=True),
                "input_ids": FakeTensor([1, 2], floating=False),
                "audio_chunk_index": [0],
            }

        def decode(self, out_ids, *, skip_special_tokens=True, audio_chunk_index=None):
            assert skip_special_tokens is True
            return [f"  {text}  "]

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def quantize(model, torch):
        state["quantized"] += 1
        return model, True

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.cpu = types.SimpleNamespace(_is_avx512_bf16_supported=lambda: bf16_cpu)
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    fake_torch.inference_mode = _NoGrad
    fake_torch.is_tensor = lambda x: isinstance(x, FakeTensor)
    fake_torch.set_num_threads = lambda n: state.__setitem__("threads", n)

    class AutoProcessor:
        @staticmethod
        def from_pretrained(src, local_files_only=False):
            state.setdefault("local_only", []).append(local_files_only)
            return FakeProcessor(src)

    class AutoModelForSpeechSeq2Seq:
        @staticmethod
        def from_pretrained(src, dtype=None, local_files_only=False):
            state.setdefault("local_only", []).append(local_files_only)
            state["loaded"].append((src, dtype))
            return FakeModel(src)

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = AutoProcessor
    fake_transformers.AutoModelForSpeechSeq2Seq = AutoModelForSpeechSeq2Seq
    fake_transformers.CohereAsrV2ForConditionalGeneration = object

    class FakePeft:
        def __init__(self, base, adapter_dir):
            self._base = base
            state["peft_loaded"].append((base.src, adapter_dir))

        def merge_and_unload(self):
            state["merged"] += 1
            return self._base

        @staticmethod
        def from_pretrained(base, adapter_dir):
            return FakePeft(base, adapter_dir)

    fake_peft = types.ModuleType("peft")
    fake_peft.PeftModel = FakePeft

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    from voiceio.core.decoders import cohere
    monkeypatch.setattr(cohere, "_quantize_linear_low_ram", quantize)
    monkeypatch.setattr(
        cohere, "features",
        lambda: CohereFeatures(torch_installed=True, transformers_installed=True, cohere_asr_v2=True),
    )
    return state


def test_catalog_and_routing():
    assert catalog.runtime_of(catalog.COHERE_NANO) == "cohere"
    assert catalog.runtime_of("cohere:/tmp/my-run") == "cohere"
    assert catalog.family(catalog.COHERE_NANO) == "cohere"
    assert catalog.is_cohere(catalog.COHERE_NANO) is True
    assert catalog.is_cohere("cohere:/tmp/x") is True
    assert catalog.is_cohere("small") is False
    info = catalog.info(catalog.COHERE_NANO)
    assert info is not None
    assert info.license == "Apache-2.0"
    assert info.experimental is False

    caps = capabilities_of(ModelConfig(name=catalog.COHERE_NANO))
    assert caps.bias == BiasMode.UNBOUNDED


def test_resolve_source(tmp_path: Path):
    src, label = resolve_source("cohere-transcribe-2.0-nano")
    assert src == "CohereLabs/cohere-transcribe-2.0-nano"
    assert label == "cohere-transcribe-2.0-nano"

    run_dir = tmp_path / "run-001" / "cohere"
    run_dir.mkdir(parents=True)
    src2, label2 = resolve_source(f"cohere:{run_dir}")
    assert src2 == str(run_dir)
    assert label2 == "run-001"


def test_decode_cpu_bfloat16_and_opt_in_int8(monkeypatch):
    state = _install_fake_stack(monkeypatch, text="testing cohere nano", cuda=False, bf16_cpu=True)
    dec = build_decoder(ModelConfig(name=catalog.COHERE_NANO, language="pt", compute_type="auto"))
    assert isinstance(dec, Decoder)
    assert isinstance(dec, CohereDecoder)
    assert dec.healthy() is True
    assert state["quantized"] == 0
    assert state["loaded"] == [("CohereLabs/cohere-transcribe-2.0-nano", "bfloat16")]

    res = dec.decode(np.zeros(16000, dtype=np.float32), final=True)
    assert res.text == "testing cohere nano"
    assert state["requests"][-1]["language"] == "pt"
    assert state["requests"][-1]["transcript_mode"] == "clean"

    empty = dec.decode(np.zeros(0, dtype=np.float32))
    assert empty.text == ""

    dec.close()
    assert dec.healthy() is False
    with pytest.raises(DecodeError):
        dec.decode(np.zeros(1600, dtype=np.float32))

    # On CPUs without AVX-512 BF16, compute_type="int8" automatically uses dynamic int8
    state_no_bf16 = _install_fake_stack(monkeypatch, text="older cpu", cuda=False, bf16_cpu=False)
    dec_old = build_decoder(ModelConfig(name=catalog.COHERE_NANO, compute_type="int8"))
    assert state_no_bf16["quantized"] == 1
    assert dec_old.healthy() is True

    # Opt-in dynamic_int8 still triggers dynamic quantization; language="auto" -> None
    dec_q = build_decoder(ModelConfig(name=catalog.COHERE_NANO, language="auto", compute_type="dynamic_int8"))
    assert state_no_bf16["quantized"] == 2
    assert dec_q.healthy() is True
    dec_q.decode(np.zeros(16000, dtype=np.float32))
    assert state_no_bf16["requests"][-1]["language"] is None


class _Param:
    def __init__(self, dtype="bfloat16"):
        self.dtype = dtype

    @property
    def data(self):
        return self

    @data.setter
    def data(self, new):
        self.dtype = new.dtype

    def float(self):
        return _Param("float32")


class _Module:
    """As much of torch.nn.Module as the int8 conversion walks."""

    def __init__(self, **children):
        self.__dict__.update(children)
        self.weight, self.bias = _Param(), None

    def named_children(self):
        return [(k, v) for k, v in vars(self).items() if isinstance(v, _Module)]

    def named_modules(self, prefix=""):
        yield prefix, self
        for k, v in self.named_children():
            yield from v.named_modules(f"{prefix}.{k}" if prefix else k)

    def parameters(self, recurse=True):
        assert not recurse
        return [self.weight]

    def named_buffers(self, recurse=True):
        return []

    def float(self):
        for _, m in self.named_modules():
            m.weight = _Param("float32")
        return self


class _Linear(_Module):
    pass


class _Int8(_Module):
    @classmethod
    def from_float(cls, linear):
        assert linear.weight.dtype == "float32" and linear.qconfig == "dynamic"
        return cls()


def _int8_torch():
    dynamic = types.SimpleNamespace(Linear=_Int8)
    return types.SimpleNamespace(
        float32="float32", nn=types.SimpleNamespace(Linear=_Linear),
        backends=types.SimpleNamespace(quantized=types.SimpleNamespace(engine="x86")),
        ao=types.SimpleNamespace(
            nn=types.SimpleNamespace(quantized=types.SimpleNamespace(dynamic=dynamic)),
            quantization=types.SimpleNamespace(default_dynamic_qconfig="dynamic")))


def _speech_model(down="down_proj"):
    def ff():
        return _Module(gate_proj=_Linear(), up_proj=_Linear(), **{down: _Linear()})
    enc = _Module(feed_forward1=ff(), self_attn=_Module(q_proj=_Linear()), feed_forward2=ff())
    dec = _Module(mlp=_Module(down_proj=_Linear()), encoder_attn=_Module(q_proj=_Linear()))
    return _Module(model=_Module(encoder=_Module(layers=_Module(**{"0": enc})),
                                 decoder=_Module(layers=_Module(**{"0": dec}))), proj_out=_Linear())


def test_int8_leaves_the_encoders_feed_forward_outputs_alone():
    # In int8 they cost little in English but broke every other language
    # (German 4.9 -> 12.3 % word errors, Japanese 3.7 -> 20.9 %).
    from voiceio.core.decoders import cohere
    model, int8 = cohere._quantize_linear_low_ram(_speech_model(), _int8_torch())
    assert int8
    kinds = {n: m for n, m in model.named_modules() if isinstance(m, (_Linear, _Int8))}
    floats = {n for n, m in kinds.items() if isinstance(m, _Linear)}
    assert floats == {"model.encoder.layers.0.feed_forward1.down_proj",
                      "model.encoder.layers.0.feed_forward2.down_proj"}
    assert all(kinds[n].weight.dtype == "float32" for n in floats)
    assert len(kinds) == 10


@pytest.mark.parametrize("missing", ["layer names", "int8 layers", "engine"])
def test_unknown_layers_run_in_float32_not_in_broken_int8(missing, caplog):
    from voiceio.core.decoders import cohere
    torch = _int8_torch()
    if missing == "int8 layers":
        torch.ao = None
    if missing == "engine":
        torch.backends.quantized.engine = "none"
    model, int8 = cohere._quantize_linear_low_ram(
        _speech_model(down="w2" if missing == "layer names" else "down_proj"), torch)
    assert not int8 and not any(isinstance(m, _Int8) for _, m in model.named_modules())
    assert {m.weight.dtype for _, m in model.named_modules()} == {"float32"}
    assert "float32" in caplog.text


def test_peft_lora_adapter_merges_cleanly(monkeypatch, tmp_path: Path):
    state = _install_fake_stack(monkeypatch, text="SwarmRider works", cuda=False, bf16_cpu=True)
    adapter = tmp_path / "run-002" / "cohere"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "CohereLabs/cohere-transcribe-2.0-nano"}),
        encoding="utf-8",
    )

    dec = build_decoder(ModelConfig(name=f"cohere:{adapter}", language="en"))
    assert dec.name == "run-002"
    assert state["merged"] == 1
    assert state["quantized"] == 0
    assert state["peft_loaded"] == [("CohereLabs/cohere-transcribe-2.0-nano", str(adapter))]
    res = dec.decode(np.ones(8000, dtype=np.float32))
    assert res.text == "SwarmRider works"


@pytest.mark.parametrize("own_choice", [None, "YES"])
def test_no_compiled_code_is_fetched_from_the_hub_unless_asked(monkeypatch, own_choice):
    """transformers 5.27 replaces layers on a CUDA card by compiled "kernels"
    from the Hub, by itself, unless this says no before the model loads."""
    monkeypatch.setenv("USE_HUB_KERNELS", own_choice or "")     # restored afterwards
    if own_choice is None:
        monkeypatch.delenv("USE_HUB_KERNELS")
    _install_fake_stack(monkeypatch, text="hi", cuda=True, bf16_cpu=False)
    build_decoder(ModelConfig(name="cohere-transcribe-2.0-nano", language="en", device="cuda"))
    assert os.environ["USE_HUB_KERNELS"] == (own_choice or "0")


def test_every_file_that_loads_a_transformers_model_says_no_to_hub_code():
    root = Path(sys.modules[CohereDecoder.__module__].__file__).parents[2]
    loads = [p for p in root.rglob("*.py")
             if re.search(r"import .*For(SpeechSeq2Seq|ConditionalGeneration)", p.read_text(encoding="utf-8"))]
    assert len(loads) >= 3
    for p in loads:
        assert 'os.environ.setdefault("USE_HUB_KERNELS", "0")' in p.read_text(encoding="utf-8"), p.name


def test_local_files_only_reaches_every_hub_load(monkeypatch, tmp_path: Path):
    """Setup with downloads off: neither the plain model nor a LoRA adapter's
    base and processor may be fetched; the daemon's normal path still may."""
    from voiceio.core.decoders import local_files_only
    state = _install_fake_stack(monkeypatch)
    build_decoder(ModelConfig(name=catalog.COHERE_NANO))
    assert state["local_only"] == [False, False]
    with local_files_only():
        build_decoder(ModelConfig(name=catalog.COHERE_NANO))
    assert state["local_only"] == [False, False, True, True]
    adapter = tmp_path / "run" / "cohere"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    with local_files_only():
        build_decoder(ModelConfig(name=f"cohere:{adapter}"))
    assert state["local_only"][-2:] == [True, True]
    build_decoder(ModelConfig(name=catalog.COHERE_NANO))
    assert state["local_only"][-2:] == [False, False]


def test_resolve_source_survives_an_unknown_home():
    assert resolve_source("cohere:~no_such_voiceio_user_xyz/run") == (
        "~no_such_voiceio_user_xyz/run", "~no_such_voiceio_user_xyz/run")


def test_missing_transformers_raises_decode_error(monkeypatch):
    from voiceio.core.decoders import cohere
    monkeypatch.setattr(
        cohere, "features",
        lambda: CohereFeatures(torch_installed=True, transformers_installed=True, cohere_asr_v2=False),
    )
    with pytest.raises(DecodeError, match="transformers>=5.27.0"):
        build_decoder(ModelConfig(name=catalog.COHERE_NANO))


def test_long_audio_splits_into_bounded_chunks(monkeypatch):
    state = _install_fake_stack(monkeypatch, text="chunk", cuda=False, bf16_cpu=True)
    dec = build_decoder(ModelConfig(name=catalog.COHERE_NANO, language="en"))
    # 70s audio -> 3 sequential <=30s chunks (bounded RAM on multi-minute clips)
    wav = np.ones(16000 * 70, dtype=np.float32) * 0.1
    wav[16000 * 25 : 16000 * 26] = 0.0  # quiet spot at 25s
    res = dec.decode(wav, final=True)
    assert len(state["requests"]) == 3
    assert all(r["samples"] <= 16000 * 30 for r in state["requests"])
    assert res.text == "chunk chunk chunk"


def test_proper_nouns_filtering():
    from voiceio.core.decoders.cohere import _proper_nouns

    assert _proper_nouns("SwarmRider, voiceio, Kalshi, hetzner, SwarmRider") == ("SwarmRider", "Kalshi")
    assert _proper_nouns("all, lowercase, only") == ()


def test_trie_logits_processor():
    torch = pytest.importorskip("torch")
    from voiceio.core.decoders.cohere import TrieHotwordLogitsProcessor

    class TinyTokenizer:
        vocab = {"Swarm": 10, "Rider": 11, "Kal": 20, "shi": 21}

        def encode(self, text, add_special_tokens=False):
            t = text.strip()
            if t == "SwarmRider":
                return [10, 11]
            if t == "Kalshi":
                return [20, 21]
            return []

    proc = TrieHotwordLogitsProcessor(
        TinyTokenizer(), ("SwarmRider", "Kalshi"), start_boost=1.5, cont_boost=3.0
    )
    # No prefix yet: only start tokens (10, 20) get +1.5
    scores = torch.zeros((1, 30), dtype=torch.float32)
    out = proc(torch.tensor([[1, 2, 3]], dtype=torch.long), scores.clone())
    assert float(out[0, 10]) == pytest.approx(1.5)
    assert float(out[0, 20]) == pytest.approx(1.5)
    assert float(out[0, 11]) == pytest.approx(0.0)

    # After emitting token 10 ("Swarm"), continuation token 11 ("Rider") gets +3.0
    out2 = proc(torch.tensor([[1, 2, 10]], dtype=torch.long), scores.clone())
    assert float(out2[0, 11]) == pytest.approx(3.0)
    assert float(out2[0, 21]) == pytest.approx(0.0)


def test_default_model_and_setup_prefer_cohere_when_installed(monkeypatch):
    from voiceio.core.decoders import cohere
    from voiceio.setup import speech

    # Default (cohere not installed in test sandbox) stays Whisper small
    assert catalog.default_model("en") == "small"

    monkeypatch.setattr(
        cohere, "features",
        lambda: CohereFeatures(torch_installed=True, transformers_installed=True, cohere_asr_v2=True),
    )
    assert catalog.default_model("en") == catalog.COHERE_NANO
    assert catalog.default_model("es") == catalog.COHERE_NANO
    assert catalog.default_model("auto") == catalog.COHERE_NANO
    assert catalog.default_model("sw") == "small"  # unsupported language falls back

    choices = speech.model_choices("en", offer_install=True)
    assert choices[0][0] == catalog.COHERE_NANO
    assert speech.default_choice(choices) == 0
