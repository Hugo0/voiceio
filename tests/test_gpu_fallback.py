"""device = "auto" with a GPU whose CUDA libraries are missing: CPU, not a crash loop."""
from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

worker = pytest.importorskip("voiceio.core.decoders.faster_whisper.worker")

ARGS = {"model": "small", "compute_type": "int8", "language": "en"}


def _loader(fail_on: set[str]):
    devices = []

    def load(args, device):
        devices.append(device)
        if device in fail_on:
            raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        return SimpleNamespace(device=device)
    return load, devices


def test_auto_falls_back_to_cpu_when_cuda_fails_at_first_encode(capsys):
    load, devices = _loader({"auto"})
    with patch.object(worker, "_load_and_warm", load):
        model, why = worker.load_ready({**ARGS, "device": "auto"})
    assert model.device == "cpu" and devices == ["auto", "cpu"]
    assert "libcublas.so.12" in why
    assert "decoding on CPU" in capsys.readouterr().err


def test_explicit_cuda_still_fails_loudly():
    load, _ = _loader({"cuda"})
    with patch.object(worker, "_load_and_warm", load), pytest.raises(RuntimeError):
        worker.load_ready({**ARGS, "device": "cuda"})


def test_working_device_reports_no_fallback():
    load, devices = _loader(set())
    with patch.object(worker, "_load_and_warm", load):
        assert worker.load_ready({**ARGS, "device": "auto"})[1] == ""
    assert devices == ["auto"]


def test_doctor_names_missing_cuda_libs(monkeypatch):
    from voiceio import health
    from voiceio.config import Config
    cfg = Config()
    cfg.model.name, cfg.model.device = "small", "auto"
    monkeypatch.setattr("voiceio.config.load", lambda: cfg)
    monkeypatch.setitem(sys.modules, "ctranslate2",
                        SimpleNamespace(get_cuda_device_count=lambda: 1))

    def cdll(name, *a, **k):
        if name == "libcublas.so.12":
            raise OSError(name)
        return SimpleNamespace()
    monkeypatch.setattr("ctypes.CDLL", cdll)
    msg = health._gpu_libs_warning()
    assert "libcublas.so.12" in msg and "libcudnn" not in msg and 'model.device = "cpu"' in msg
    cfg.model.device = "cpu"
    assert health._gpu_libs_warning() == ""


def test_daemon_accepts_the_fallback_handshake_and_logs_it(caplog):
    from unittest.mock import MagicMock

    from voiceio.config import ModelConfig
    from voiceio.core.decoders.faster_whisper import Transcriber
    proc = MagicMock()
    proc.stdout.readline.return_value = "READY cpu-fallback: libcublas.so.12 missing\n"
    proc.poll.return_value = None
    with patch("voiceio.core.decoders.faster_whisper.subprocess.Popen", return_value=proc), \
         caplog.at_level("WARNING"):
        Transcriber(ModelConfig())
    assert "decoding on CPU instead: libcublas.so.12 missing" in caplog.text


def test_local_only_load_never_retries_online():
    """review: downloads off, a partial cache must fail, not be fetched."""
    calls = []

    def fake_model(name, **kw):
        calls.append(kw.get("local_files_only", False))
        if kw.get("local_files_only"):
            raise OSError("not fully cached")
        return "model"
    with patch.object(worker, "WhisperModel", fake_model):
        with pytest.raises(OSError):
            worker.load_model("small", local_only=True)
        assert calls == [True]
        calls.clear()
        assert worker.load_model("small") == "model"   # downloads allowed: unchanged
        assert calls == [True, False]


def test_worker_args_carry_local_only():
    from unittest.mock import MagicMock
    calls = []
    model = MagicMock()
    model.transcribe.return_value = ([], None)
    with patch.object(worker, "load_model", lambda *a, **k: calls.append(k) or model):
        worker._load_and_warm({**ARGS, "local_files_only": True}, "cpu")
        worker._load_and_warm(dict(ARGS), "cpu")
    assert [c["local_only"] for c in calls] == [True, False]


def test_build_decoder_tells_the_worker_downloads_are_off(monkeypatch):
    import json
    from unittest.mock import MagicMock

    from voiceio.config import ModelConfig
    from voiceio.core import decoders
    from voiceio.core.decoders import faster_whisper as fw
    sent = []

    def popen(argv, **kw):
        sent.append(json.loads(argv[-1])["local_files_only"])
        proc = MagicMock()
        proc.stdout.readline.return_value = "READY\n"
        proc.poll.return_value = None
        return proc
    monkeypatch.setattr(fw.subprocess, "Popen", popen)
    with decoders.local_files_only():
        t = decoders.build_decoder(ModelConfig(name="small"), lanes=1)
    t._start_worker()   # a restart after the block keeps the setting
    decoders.build_decoder(ModelConfig(name="small"), lanes=1)
    assert sent == [True, True, False]
