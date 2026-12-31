"""Cohere and Parakeet training, stopped at any point, ends where an
uninterrupted one does. Tiny stand-ins for the models; the loops are the real ones.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
import types
import wave

import numpy as np
import pytest

from voiceio.learn import cohere, parakeet, train


class Stopped(Exception):
    pass


def _windows(folder, n=9, dev=0):
    rng = np.random.default_rng(5)
    for split, count in (("train", n), ("dev", dev)):
        (folder / split).mkdir(parents=True, exist_ok=True)
        lines = []
        for i in range(count):
            pcm = (rng.normal(size=16000 + 800 * i) * 3000).astype(np.int16)
            with wave.open(str(folder / split / f"{i:06d}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm.tobytes())
            lines.append(json.dumps({"audio": f"{split}/{i:06d}.wav", "text": f"clip number {i}"}))
        (folder / f"{split}.jsonl").write_text("\n".join(lines) + "\n")
    return folder


def _module(monkeypatch, name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, m)
    return m


def test_both_trainers_keep_progress_the_same_way():
    """Each file runs on its own, so the class is there twice."""
    assert inspect.getsource(cohere._Progress) == inspect.getsource(parakeet._Progress)
    assert (cohere.RESUME_DIR, cohere.SAVE_SECS) == (parakeet.RESUME_DIR, parakeet.SAVE_SECS)


def test_progress_for_other_clips_is_thrown_away(tmp_path):
    p = cohere._Progress(tmp_path / "r", "these")
    (p.folder / "x.pt").write_text("")
    assert (cohere._Progress(tmp_path / "r", "these").folder / "x.pt").exists()
    assert not (cohere._Progress(tmp_path / "r", "those").folder / "x.pt").exists()


@pytest.mark.parametrize("module", [cohere, parakeet])
def test_progress_is_for_the_same_recordings_and_base_model(tmp_path, module):
    windows = _windows(tmp_path / "w", n=2)
    base = tmp_path / "base"
    base.mkdir()
    (base / "weights").write_text("one")

    def mark():
        if module is cohere:
            samples = [{"path": p, "text": "x", "sound": hashlib.sha256(p.read_bytes()).hexdigest()}
                       for p in sorted((windows / "train").glob("*.wav"))]
            return cohere._fingerprint(cohere.CohereTrainConfig(), samples, cohere._files_state(base))
        manifests = parakeet.export_nemo_manifests(windows)[:2]
        return parakeet._fingerprint(parakeet.ParakeetTrainConfig(), manifests, parakeet._files_state(base))
    first = mark()
    assert mark() == first
    wav = windows / "train" / "000001.wav"
    data = wav.read_bytes()
    wav.write_bytes(data[:-2] + b"\x01\x02")       # as long as before, another sound
    assert mark() != first
    wav.write_bytes(data)
    assert mark() == first
    (base / "weights").write_text("two!")
    assert mark() != first


def test_a_finished_run_keeps_nothing_to_carry_on_from(tmp_path):
    cohere._Progress(tmp_path / cohere.RESUME_DIR / "cpu", "x")
    train.discard_resume_state(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_progress_that_can_not_be_read_or_saved_costs_only_time(tmp_path, monkeypatch, caplog):
    torch = pytest.importorskip("torch")
    p = cohere._Progress(tmp_path / "r", "x")
    p.save("a.pt", {"n": torch.ones(2)})
    assert p.load("a.pt")["n"].sum() == 2 and p.load("b.pt") is None
    (p.folder / "a.pt").write_bytes((p.folder / "a.pt").read_bytes()[:60])
    assert p.load("a.pt") is None

    def full(what, f):
        f.write(b"half")
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(torch, "save", full)
    p.save("c.pt", {})
    assert sorted(f.name for f in p.folder.iterdir()) == ["a.pt", "for.txt"]
    assert "could not save" in caplog.text


# ── Cohere ───────────────────────────────────────────────────────────────

def _cohere_stack(monkeypatch, torch, stop_at, calls, *, encoder_too):
    nn = torch.nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 6)

        def forward(self, input_features, attention_mask=None):
            calls["encoded"] += 1
            if calls["encoded"] == stop_at.get("encoded"):
                raise Stopped
            return types.SimpleNamespace(last_hidden_state=torch.tanh(self.lin(input_features)))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.encoder = Encoder()
            self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(6, 50))
            self.model.encoder.requires_grad_(encoder_too)

        def forward(self, attention_mask, decoder_input_ids, labels, encoder_outputs=None,
                    input_features=None):
            calls["trained"] += 1
            if calls["trained"] == stop_at.get("trained"):
                raise Stopped
            h = (encoder_outputs or self.model.encoder(input_features)).last_hidden_state
            logits = self.out(h.mean(1))[:, None].expand(-1, labels.shape[1], -1)
            return types.SimpleNamespace(loss=nn.functional.cross_entropy(
                logits.reshape(-1, 50), labels.reshape(-1), ignore_index=-100))

        def print_trainable_parameters(self):
            pass

        def save_pretrained(self, folder):
            torch.save(self.state_dict(), f"{folder}/weights.pt")

    class Processor:
        tokenizer = types.SimpleNamespace(
            eos_token_id=3, pad_token_id=2,
            encode=lambda text, add_special_tokens: [5 + ord(c) % 40 for c in text])

        def apply_transcription_request(self, wav, language, transcript_mode):
            feats = torch.tensor(wav[:wav.size // 400 * 400]).reshape(1, -1, 400)[:, :, :4]
            return {"input_features": feats, "attention_mask": torch.ones(feats.shape[:2], dtype=torch.bool),
                    "decoder_input_ids": torch.tensor([[4, 7]])}

        def save_pretrained(self, folder):
            pass
    load = lambda what: types.SimpleNamespace(from_pretrained=lambda *a, **k: what())  # noqa: E731
    _module(monkeypatch, "transformers", AutoProcessor=load(Processor), AutoModelForSpeechSeq2Seq=load(Model))
    _module(monkeypatch, "transformers.modeling_outputs", BaseModelOutput=types.SimpleNamespace)
    _module(monkeypatch, "peft", LoraConfig=lambda **k: None, get_peft_model=lambda model, cfg: model)


def _train_cohere(monkeypatch, windows, out, *, full, **stop_at):
    torch = pytest.importorskip("torch")
    calls = {"encoded": 0, "trained": 0}
    monkeypatch.setattr(cohere, "SAVE_SECS", 0.0)
    monkeypatch.setattr(cohere, "_ENCODED_PART", 4)
    monkeypatch.setattr(cohere, "_cpu_bf16_ok", lambda torch: False)
    monkeypatch.setenv("VOICEIO_TRAIN_DEVICE", "cpu")
    torch.manual_seed(1)
    _cohere_stack(monkeypatch, torch, stop_at, calls, encoder_too=full)
    cfg = cohere.CohereTrainConfig(epochs=3, batch_size=2, grad_accum=2, lr=1e-2, decoder_only=not full)
    try:
        meta = cohere.train(windows, out, cfg)
    except Stopped:
        return None, calls, None
    return torch.load(out / "cohere" / "weights.pt"), calls, meta


@pytest.mark.parametrize("full, stops", [
    (False, [{"encoded": 6}]),                      # while the encoder's output is made
    (False, [{"trained": 2}]),                      # before the first save
    (False, [{"trained": 4}, {"trained": 4}, {"trained": 5}]),
    (True, [{"trained": 9}, {"trained": 3}]),       # with the simulated microphones
])
def test_cohere_ends_where_an_uninterrupted_training_does(monkeypatch, tmp_path, full, stops):
    windows = _windows(tmp_path / "windows")
    whole, calls, meta = _train_cohere(monkeypatch, windows, tmp_path / "a", full=full)
    assert calls["trained"] == 15 and meta["steps"] == 9        # 3 epochs of 5 batches, 3 updates
    trained = 0
    for stop in stops:
        weights, calls, _ = _train_cohere(monkeypatch, windows, tmp_path / "b", full=full, **stop)
        assert weights is None
        trained += calls["trained"]
    resumed, calls, meta_b = _train_cohere(monkeypatch, windows, tmp_path / "b", full=full)
    for name, value in whole.items():
        np.testing.assert_allclose(resumed[name].numpy(), value.numpy(), atol=1e-6, err_msg=name)
    assert meta_b["steps"] == 9 and meta_b["final_loss"] == meta["final_loss"]
    assert trained + calls["trained"] <= 15 + 2 * len(stops)    # at most one update again, each time
    if not full and "encoded" not in stops[0]:
        assert calls["encoded"] == 0                            # nor is the audio encoded twice
    assert not (tmp_path / "b" / "resume").exists()


# ── Parakeet ─────────────────────────────────────────────────────────────

def _train_parakeet(monkeypatch, windows, out, stop_at=None):
    torch = pytest.importorskip("torch")
    calls = {"trained": 0}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = torch.nn.Linear(4, 6)
            self.joint = types.SimpleNamespace(fuse_loss_wer=False)
            self.loss = types.SimpleNamespace(_loss=types.SimpleNamespace(blank=0, durations=[0, 1], sigma=0.0))
            self.tokenizer = types.SimpleNamespace(text_to_ids=lambda text: [ord(c) % 6 for c in text])

    def step(model, batch, device, *, train_mode):
        sig, sig_len, toks, tok_len = batch
        if train_mode:
            calls["trained"] += 1
            if calls["trained"] == stop_at:
                raise Stopped
        x = sig[:, :sig.shape[1] // 400 * 400].reshape(sig.shape[0], -1, 400)[:, :, :4].mean(1) * 10
        return torch.nn.functional.cross_entropy(model.linear1(x), toks[:, 0])
    made = {}

    def export(model, folder, **kw):
        made.update({n: p.detach().clone() for n, p in model.state_dict().items()})
        return folder
    models = types.SimpleNamespace(ASRModel=types.SimpleNamespace(from_pretrained=lambda model_name: Model()))
    asr = _module(monkeypatch, "nemo.collections.asr", models=models)
    _module(monkeypatch, "nemo", collections=_module(monkeypatch, "nemo.collections", asr=asr))
    monkeypatch.setattr(parakeet, "require_parakeet_deps", lambda: None)
    monkeypatch.setattr(parakeet, "_tdt_step", step)
    monkeypatch.setattr(parakeet, "export_sherpa", export)
    monkeypatch.setattr(parakeet, "SAVE_SECS", 0.0)
    monkeypatch.setenv("VOICEIO_TRAIN_DEVICE", "cpu")
    torch.manual_seed(1)
    cfg = parakeet.ParakeetTrainConfig(epochs=3, batch_size=2, grad_accum=2, lr=1e-2, lora_r=2)
    try:
        parakeet.train(windows, out, cfg)
    except Stopped:
        return None, calls["trained"]
    return made, calls["trained"]


@pytest.mark.parametrize("stops", [[2], [4, 4, 5], [11]])
def test_parakeet_ends_where_an_uninterrupted_training_does(monkeypatch, tmp_path, stops):
    windows = _windows(tmp_path / "windows", dev=3)
    whole, trained = _train_parakeet(monkeypatch, windows, tmp_path / "a")
    assert trained == 15
    before = 0
    for stop in stops:
        made, trained = _train_parakeet(monkeypatch, windows, tmp_path / "b", stop)
        assert made is None
        before += trained
    resumed, trained = _train_parakeet(monkeypatch, windows, tmp_path / "b")
    assert resumed.keys() == whole.keys()
    for name, value in whole.items():
        np.testing.assert_allclose(resumed[name].numpy(), value.numpy(), atol=1e-6, err_msg=name)
    assert before + trained <= 15 + 2 * len(stops)
    a, b = (json.loads((tmp_path / d / "train.json").read_text()) for d in "ab")
    assert a["best_dev_loss"] == b["best_dev_loss"] and a["dev_loss_before"] == b["dev_loss_before"]
    assert not (tmp_path / "b" / "resume").exists()
