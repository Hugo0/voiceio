"""Starting the two Whisper processes: together, and never at the price of one."""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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
    monkeypatch.setattr("voiceio.platform.nvidia_gpu_present", lambda: False)
    both = threading.Barrier(2, timeout=10)     # breaks if one waits for the other
    made = _fake(monkeypatch, lambda local: both.wait())
    dec = build_decoder(ModelConfig(name="small"), lanes=2)
    assert isinstance(dec, DualLane) and len(made) == 2


@pytest.mark.parametrize("device, gpu", [("cuda", True), ("auto", True)])
def test_on_a_gpu_the_final_lane_is_served_first(monkeypatch, device, gpu):
    """With room for one copy the draft one could take it: "cuda" then did not
    start at all, "auto" decoded the final text on the CPU."""
    monkeypatch.setattr("voiceio.platform.nvidia_gpu_present", lambda: gpu)
    in_use, order = threading.Lock(), []

    def start(local_only):
        assert in_use.acquire(blocking=False), "two copies at once"
        order.append(local_only)
        time.sleep(0.05)
        in_use.release()
        if len(order) > 1:
            raise DecodeError("CUDA out of memory")
    made = _fake(monkeypatch, start)
    assert build_decoder(ModelConfig(name="small", device=device), lanes=2) is made[0]
    assert len(made) == 1 and len(order) == 2


def test_no_gpu_means_both_at_once_with_the_default_device(monkeypatch):
    monkeypatch.setattr("voiceio.platform.nvidia_gpu_present", lambda: False)
    both = threading.Barrier(2, timeout=10)
    _fake(monkeypatch, lambda local: both.wait())
    assert isinstance(build_decoder(ModelConfig(name="small", device="auto"), lanes=2), DualLane)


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


@pytest.mark.parametrize("device, order", [("cpu", ["READY", "warm", "WARM"]),
                                           ("cuda", ["warm", "READY", "WARM"])])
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
                                                '"compute_type": "int8", "report_warm": true}'])
    monkeypatch.setattr(sys, "stdin", iter(()))
    worker.main()
    assert seen == order
    # A daemon from before 1.28.0 that starts this worker after an upgrade
    # would take WARM for the answer to its first request.
    seen.clear()
    monkeypatch.setattr(sys, "argv", ["worker", '{"model": "small", "device": "auto", '
                                                '"compute_type": "int8"}'])
    worker.main()
    assert seen == [x for x in order if x != "WARM"]


def test_an_unknown_language_is_named_at_start(monkeypatch):
    worker = pytest.importorskip("voiceio.core.decoders.faster_whisper.worker")
    said = []
    monkeypatch.setattr(worker, "load_ready", lambda a: pytest.fail("loaded the model"))
    monkeypatch.setattr(worker.faulthandler, "enable", lambda: None)
    monkeypatch.setattr(worker.faulthandler, "register", lambda *a, **k: None)
    monkeypatch.setattr("voiceio.safelog.install_stderr_hook", lambda: None)
    monkeypatch.setattr(worker, "print", lambda *a, **k: said.append(a[0]), raising=False)
    monkeypatch.setattr(sys, "argv", ["worker", '{"model": "small", "language": "xx"}'])
    worker.main()
    assert len(said) == 1 and said[0].startswith("ERROR ") and "'xx'" in said[0]

    _worker_starts(monkeypatch, _Proc([said[0] + "\n"]))
    with pytest.raises(DecodeError, match="no language 'xx'"):
        fw.Transcriber(ModelConfig(name="small", language="xx"))


@pytest.mark.parametrize("setting, sent", [("pt-BR", "pt"), ("zh_CN", "zh"), ("EN", "en"),
                                           ("auto", None), ("", None), ("yue", "yue")])
def test_the_language_setting_is_sent_as_whisper_s_code(monkeypatch, setting, sent):
    import json
    seen = []

    def popen(cmd, **k):
        seen.append(json.loads(cmd[-1]))
        return _Proc(["READY\n"])
    _worker_starts(monkeypatch, _Proc(["READY\n"]))
    monkeypatch.setattr(fw.subprocess, "Popen", popen)
    fw.Transcriber(ModelConfig(name="small", language=setting))
    assert seen[0]["language"] == sent and seen[0]["report_warm"] is True


def test_two_starts_rotate_the_worker_s_log_once(monkeypatch, tmp_path):
    """Both processes start at once: one moved the full log away under the
    other's stat() and that start failed, or a crash dump was overwritten."""
    log = tmp_path / "worker.log"
    log.write_bytes(b"dump" * 300_000)
    monkeypatch.setattr("voiceio.config.LOG_DIR", tmp_path)
    monkeypatch.setattr("voiceio.config.private_dir", lambda d: d)
    monkeypatch.setattr(fw.subprocess, "Popen", lambda *a, **k: _Proc(["READY\n"]))
    seen = threading.Barrier(2)
    real = Path.replace

    def slow_replace(self, target):
        # The other start gets here too, unless something keeps it out.
        try:
            seen.wait(0.5)
        except threading.BrokenBarrierError:
            pass
        return real(self, target)
    monkeypatch.setattr(Path, "replace", slow_replace)
    failed = []

    def start():
        try:
            fw.Transcriber(ModelConfig(name="small"))
        except OSError as e:
            failed.append(e)
    starts = [threading.Thread(target=start) for _ in range(2)]
    for t in starts:
        t.start()
    for t in starts:
        t.join(10)
    assert failed == []
    assert (tmp_path / "worker.log.1").stat().st_size == 1_200_000


class _Proc:
    """A worker process that says `lines` and then is gone (if `dies`)."""

    def __init__(self, lines, dies=False):
        self.lines, self.dies, self.pid = list(lines), dies, 0
        self.stdin = SimpleNamespace(write=lambda s: None, flush=lambda: None, close=lambda: None)
        self.stdout = SimpleNamespace(readline=self._readline, close=lambda: None)

    def _readline(self):
        return self.lines.pop(0) if self.lines else ""

    def poll(self):
        return -9 if self.dies and not self.lines else None

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0


def _worker_starts(monkeypatch, *procs):
    procs, started = list(procs), []

    def popen(*a, **k):
        started.append(procs.pop(0))
        return started[-1]
    monkeypatch.setattr(fw.subprocess, "Popen", popen)
    return started


@pytest.mark.parametrize("noticed", ["before", "during"])
def test_a_worker_that_dies_in_its_warm_up_is_a_failed_start(monkeypatch, noticed):
    """On a CPU it says READY first. The first dictation then failed on an
    "invalid worker response", and so did the next ones."""
    first = _Proc(["READY\n"], dies=noticed == "before")
    started = _worker_starts(monkeypatch, first, _Proc(["READY\n"], dies=True))
    dec = fw.Transcriber(ModelConfig(name="small"))
    with pytest.raises(DecodeError, match="failed to start .*first decode"):
        dec.decode(np.zeros(16000, dtype=np.float32))
    assert len(started) == 2


@pytest.mark.parametrize("noticed", ["before", "during"])
def test_a_warm_up_that_fails_once_costs_no_dictation(monkeypatch, noticed):
    answer = '{"text": "Send it."}\n'
    started = _worker_starts(monkeypatch, _Proc(["READY\n"], dies=noticed == "before"),
                             _Proc(["READY\n", "WARM\n", answer, answer]))
    dec = fw.Transcriber(ModelConfig(name="small"))
    for _ in range(2):
        assert dec.decode(np.zeros(16000, dtype=np.float32)).text == "Send it."
    assert len(started) == 2


def test_a_crash_after_the_warm_up_does_not_wait_for_another(monkeypatch):
    """A restart in the middle of a dictation is ready when the model is."""
    answer = '{"text": "Send it."}\n'
    _worker_starts(monkeypatch, _Proc(["READY\n", "WARM\n", answer], dies=True),
                   _Proc(["READY\n", "WARM\n", answer]))
    dec = fw.Transcriber(ModelConfig(name="small"))
    assert dec.decode(np.zeros(16000, dtype=np.float32)).text == "Send it."
    dec.recover()
    assert dec._proc.lines == ["WARM\n", answer]
    assert dec.decode(np.zeros(16000, dtype=np.float32)).text == "Send it."


def test_a_warm_up_that_hangs_times_out(monkeypatch):
    """Nothing reads the pipe before WARM: a request that filled it blocked
    in the write for good, with the decoder's lock held."""
    hung, wrote = threading.Event(), []
    proc = _Proc(["READY\n"])
    first = proc.stdout.readline
    proc.stdout.readline = lambda: first() if proc.lines else hung.wait(10) and ""
    proc.stdin.write = wrote.append
    _worker_starts(monkeypatch, proc)
    monkeypatch.setattr(fw, "transcribe_timeout", lambda secs: 0.2)
    dec = fw.Transcriber(ModelConfig(name="small"))
    monkeypatch.setattr(dec, "_dump_worker_stack", lambda: None)
    with pytest.raises(DecodeError, match="timed out"):
        dec.decode(np.zeros(16000, dtype=np.float32))
    hung.set()
    assert wrote == []


def test_with_memory_for_one_copy_the_final_lane_still_starts(monkeypatch):
    """Loading together, the draft one can get the memory first."""
    monkeypatch.setattr("voiceio.platform.nvidia_gpu_present", lambda: False)
    lock, room, drafted, made = threading.Lock(), [1], threading.Event(), []

    class Fake:
        name = "small"

        def __init__(self, cfg, *, local_files_only=False):
            if not local_files_only and not made:
                drafted.wait(5)
            with lock:
                if not room[0]:
                    raise DecodeError("worker failed to start")
                room[0] -= 1
                made.append(self)
                self.local_only = local_files_only
            drafted.set()

        def close(self):
            room[0] += 1
    monkeypatch.setattr(fw, "Transcriber", Fake)
    dec = build_decoder(ModelConfig(name="small"), lanes=2)
    assert dec is made[1] and [m.local_only for m in made] == [True, False]
