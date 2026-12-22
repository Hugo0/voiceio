"""Starting the two Whisper processes: together, and never at the price of one."""
from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import voiceio.core.decoders.faster_whisper as fw
from voiceio.config import ModelConfig
from voiceio.core.decoders import build_decoder
from voiceio.core.decoders.base import DecodeError
from voiceio.core.decoders.lanes import DualLane


def _fake(monkeypatch, start):
    """Transcriber stand-in: start(local_only) may raise. Returns the made ones."""
    made = []

    class Fake:
        name = "small"

        def __init__(self, cfg, *, local_files_only=False):
            start(local_files_only)
            self.closed = False
            made.append(self)

        def close(self):
            self.closed = True
    monkeypatch.setattr(fw, "Transcriber", Fake)
    return made


def test_both_lanes_load_at_the_same_time(monkeypatch):
    both = threading.Barrier(2, timeout=10)     # breaks if one waits for the other
    made = _fake(monkeypatch, lambda local: both.wait())
    dec = build_decoder(ModelConfig(name="small"), lanes=2)
    assert isinstance(dec, DualLane) and len(made) == 2


def test_first_run_downloads_once_then_starts_the_draft(monkeypatch):
    on_disk = threading.Event()
    downloads = []

    def start(local_only):
        if on_disk.is_set():
            return
        if local_only:
            raise DecodeError("not cached")
        downloads.append(1)
        on_disk.set()
    _fake(monkeypatch, start)
    assert isinstance(build_decoder(ModelConfig(name="small"), lanes=2), DualLane)
    assert downloads == [1]


def test_no_room_for_a_second_process_leaves_one_lane(monkeypatch):
    lock, started = threading.Lock(), []

    def start(local_only):
        with lock:
            if local_only or started:
                raise DecodeError("out of memory")
            started.append(1)
    made = _fake(monkeypatch, start)
    assert build_decoder(ModelConfig(name="small"), lanes=2) is made[0]


def test_a_failed_start_leaves_no_process_behind(monkeypatch):
    def start(local_only):
        if not local_only:
            raise DecodeError("broken model")
    made = _fake(monkeypatch, start)
    with pytest.raises(DecodeError):
        build_decoder(ModelConfig(name="small"), lanes=2)
    assert [t.closed for t in made] == [True]


def test_the_daemon_never_loads_the_worker_s_libraries():
    """CTranslate2, PyAV and tokenizers cost 0.2 s and 30 MB, and were loaded
    into the daemon for a three-line function."""
    code = ("import voiceio.core.decoders.faster_whisper as fw, voiceio.core.decoders as d, sys\n"
            "from voiceio.config import ModelConfig\n"
            "fw.Transcriber = lambda *a, **k: type('T', (), {'name': 'small'})()\n"
            "d.build_decoder(ModelConfig(name='small'), lanes=2)\n"
            "print([m for m in ('ctranslate2', 'av', 'faster_whisper') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parent.parent)
    assert out.stdout.strip() == "[]"


@pytest.mark.parametrize("device, order", [("cpu", ["READY", "warm"]), ("cuda", ["warm", "READY"])])
def test_a_cpu_worker_reports_ready_before_its_warm_up(monkeypatch, device, order):
    """On a GPU the warm-up is what shows missing CUDA libraries, so there it
    stays part of the start."""
    worker = pytest.importorskip("voiceio.core.decoders.faster_whisper.worker")
    seen = []

    class Model:
        model = SimpleNamespace(device=device)

        def transcribe(self, *a, **k):
            seen.append("warm")
            return [], None
    monkeypatch.setattr(worker, "load_model", lambda *a, **k: Model())
    monkeypatch.setattr(worker.faulthandler, "enable", lambda: None)
    monkeypatch.setattr(worker.faulthandler, "register", lambda *a, **k: None)
    monkeypatch.setattr("voiceio.safelog.install_stderr_hook", lambda: None)
    monkeypatch.setattr(worker, "print", lambda *a, **k: seen.append(a[0]), raising=False)
    monkeypatch.setattr(sys, "argv", ["worker", '{"model": "small", "device": "auto", '
                                                '"compute_type": "int8"}'])
    monkeypatch.setattr(sys, "stdin", iter(()))
    worker.main()
    assert seen == order
