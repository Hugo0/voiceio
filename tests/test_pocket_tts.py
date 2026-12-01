"""Tests for Kyutai Pocket TTS engine (voiceio/tts/pocket_engine.py) and
fine-tuner (voiceio/learn/pocket_tts.py).
"""
from __future__ import annotations

import builtins
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from voiceio.config import TTSConfig
from voiceio.tts import chain
from voiceio.tts.pocket_engine import (
    PocketTTSEngine,
    _discover_sidecar_voice,
    _normalize_language,
)


def test_pocket_registered_as_local_engine():
    assert "pocket" in chain._ENGINES
    assert "pocket" not in chain.CLOUD_ENGINES


def test_normalize_language():
    assert _normalize_language("") == "english"
    assert _normalize_language("auto") == "english"
    assert _normalize_language("en") == "english"
    assert _normalize_language("en-US") == "english"
    assert _normalize_language("es") == "spanish"
    assert _normalize_language("fr_FR") == "french"
    assert _normalize_language("english_2026-10") == "english_2026-10"


def test_discover_sidecar_voice(tmp_path: Path):
    model = tmp_path / "custom_pocket.safetensors"
    model.write_bytes(b"weights")
    assert _discover_sidecar_voice(model) is None

    ref = tmp_path / "custom_pocket_ref.wav"
    ref.write_bytes(b"wav")
    assert _discover_sidecar_voice(model) == ref

    state = tmp_path / "custom_pocket_voice.safetensors"
    state.write_bytes(b"state")
    assert _discover_sidecar_voice(model) == state


def test_probe_missing_package():
    engine = PocketTTSEngine()
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pocket_tts":
            raise ImportError("no pocket_tts")
        return real_import(name, *args, **kwargs)

    with patch.object(builtins, "__import__", side_effect=fake_import):
        res = engine.probe()
    assert not res.ok
    assert "pocket-tts" in res.reason
    assert res.fix_hint


def test_probe_missing_custom_model(tmp_path: Path):
    fake_mod = types.ModuleType("pocket_tts")
    fake_mod.TTSModel = MagicMock()
    missing_model = tmp_path / "does_not_exist.safetensors"
    engine = PocketTTSEngine(model=str(missing_model))

    with patch.dict(sys.modules, {"pocket_tts": fake_mod}):
        res = engine.probe()
    assert not res.ok
    assert "not found" in res.reason


def test_probe_ok_with_existing_custom_model(tmp_path: Path):
    fake_mod = types.ModuleType("pocket_tts")
    fake_mod.TTSModel = MagicMock()
    model_file = tmp_path / "my_voice.safetensors"
    model_file.write_bytes(b"fake")
    engine = PocketTTSEngine(model=str(model_file))

    with patch.dict(sys.modules, {"pocket_tts": fake_mod}):
        res = engine.probe()
    assert res.ok


def test_synthesize_caches_voice_and_converts_int16(tmp_path: Path):
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"RIFF")

    fake_tts = MagicMock()
    fake_tts.sample_rate = 24000
    fake_tts.get_state_for_audio_prompt.return_value = {"cached": True}
    fake_tts.generate_audio.return_value = np.array([0.0, 0.5, -1.5, 1.5], dtype=np.float32)

    engine = PocketTTSEngine()
    engine._tts = fake_tts
    engine._sample_rate = 24000

    pcm, sr = engine.synthesize("Hello world", voice=str(ref_wav), speed=1.0)
    assert sr == 24000
    assert pcm.dtype == np.int16
    assert list(pcm) == [0, 16383, -32767, 32767]
    fake_tts.get_state_for_audio_prompt.assert_called_once_with(ref_wav)
    fake_tts.generate_audio.assert_called_once_with({"cached": True}, "Hello world", copy_state=True)

    # Second call reuses cached voice state
    pcm2, sr2 = engine.synthesize("Second line", voice=str(ref_wav), speed=1.0)
    assert sr2 == 24000
    assert len(pcm2) == 4
    assert fake_tts.get_state_for_audio_prompt.call_count == 1

    # Empty text is a clean no-op
    empty, sr3 = engine.synthesize("   ", voice=str(ref_wav), speed=1.0)
    assert len(empty) == 0
    assert sr3 == 24000

    engine.shutdown()
    assert engine._tts is None
    assert engine._voice_cache == {}


def test_chain_select_pocket_offline_allowed(tmp_path: Path):
    fake_mod = types.ModuleType("pocket_tts")
    fake_mod.TTSModel = MagicMock()
    model_file = tmp_path / "voice.safetensors"
    model_file.write_bytes(b"fake")

    cfg = TTSConfig(engine="pocket", model=str(model_file), language="en")
    with patch.dict(sys.modules, {"pocket_tts": fake_mod}):
        eng = chain.select(cfg, allow_network=False)
    assert isinstance(eng, PocketTTSEngine)
    assert eng._language == "english"


def test_pocket_ignores_foreign_model_name():
    from voiceio.tts.pocket_engine import _is_pocket_preset

    assert _is_pocket_preset("english")
    assert _is_pocket_preset("english_2026-10")
    assert _is_pocket_preset("french_24l")
    assert not _is_pocket_preset("en_US-lessac-medium")
    assert not _is_pocket_preset("gpt-4o-mini-tts")

    fake_tts_cls = MagicMock()
    fake_instance = MagicMock()
    fake_instance.sample_rate = 24000
    fake_tts_cls.load_model.return_value = fake_instance
    fake_mod = types.ModuleType("pocket_tts")
    fake_mod.TTSModel = fake_tts_cls
    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = MagicMock()

    eng = PocketTTSEngine(model="en_US-lessac-medium", language="en")
    with patch.dict(sys.modules, {"pocket_tts": fake_mod, "torch": fake_torch}):
        eng._ensure_model()
    fake_tts_cls.load_model.assert_called_once_with(language="english", quantize=False)


def test_lora_inject_merge_and_lsd_loss():
    torch = pytest.importorskip("torch")
    from torch import nn

    from voiceio.learn.pocket_tts import _lsd_loss, inject_lora, merge_lora_to_state_dict

    class _FakeAttn(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.in_proj = nn.Linear(d, d * 3, bias=False)
            self.out_proj = nn.Linear(d, d, bias=False)

    class _FakeLayer(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.self_attn = _FakeAttn(d)
            self.linear1 = nn.Linear(d, d * 2, bias=False)
            self.linear2 = nn.Linear(d * 2, d, bias=False)

    class _FakeResBlock(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, d))

    class _FakeFlowNet(nn.Module):
        def __init__(self, c_dim: int, d: int, ldim: int):
            super().__init__()
            self.cond_embed = nn.Linear(c_dim, d)
            self.in_proj = nn.Linear(ldim + 2, d)
            self.res_blocks = nn.ModuleList([_FakeResBlock(d)])
            self.final_layer = types.SimpleNamespace()
            self.final_layer = nn.Module()
            self.final_layer.linear = nn.Linear(d, ldim)

        def forward(self, cond, s, t, x):
            h = self.cond_embed(cond) + self.in_proj(torch.cat([x, s, t], dim=-1))
            for blk in self.res_blocks:
                h = h + blk.mlp(h) + blk.adaLN_modulation(h)
            return self.final_layer.linear(h)

    class _FakeFlowLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.layers = nn.ModuleList([_FakeLayer(16)])
            self.flow_net = _FakeFlowNet(16, 16, 8)

    class _FakeTTS(nn.Module):
        def __init__(self):
            super().__init__()
            self.flow_lm = _FakeFlowLM()

    torch.manual_seed(0)
    model = _FakeTTS()
    base_keys = set(model.state_dict().keys())

    wrapped = inject_lora(model.flow_lm, r=4, alpha=8.0, dropout=0.0, include_flow_net=True)
    assert len(wrapped) == 4 + 1 + 3 + 1

    # Zero-init lora_B means merged weights initially equal base weights
    # Now perturb lora_B so delta is non-trivial and verify exact merge parity!
    for mod in model.modules():
        if hasattr(mod, "lora_B"):
            nn.init.normal_(mod.lora_B.weight, std=0.1)

    z = torch.randn(6, 16)
    tgt = torch.randn(6, 8)
    s = torch.full((6, 1), 0.25)
    t = torch.full((6, 1), 0.75)

    out_lora = model.flow_lm.flow_net(z, s, t, tgt)
    merged_sd = merge_lora_to_state_dict(model)
    assert set(merged_sd.keys()) == base_keys

    clean = _FakeTTS()
    clean.load_state_dict(merged_sd, strict=True)
    out_merged = clean.flow_lm.flow_net(z, s, t, tgt)
    assert torch.allclose(out_lora, out_merged, atol=1e-5)

    # bfloat16 export keeps exact key set and loads cleanly back into float32
    bf16_sd = merge_lora_to_state_dict(model, bfloat16=True)
    assert set(bf16_sd.keys()) == base_keys
    assert all(t.dtype == torch.bfloat16 for t in bf16_sd.values() if t.is_floating_point())
    clean.load_state_dict(bf16_sd, strict=True)

    # Verify LSD diagonal + off-diagonal JVP loss produces finite gradients
    loss, diag_val = _lsd_loss(
        model.flow_lm.flow_net,
        z,
        tgt,
        step_idx=0,
        distill_prob=0.25,
        compute_distill=True,
    )
    assert diag_val >= 0.0
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
