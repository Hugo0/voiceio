"""The daemon hands freed memory back instead of keeping gigabytes of it."""
from __future__ import annotations

import ctypes
import inspect
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest

from voiceio import memory

_glibc = pytest.mark.skipif(
    not hasattr(ctypes.CDLL(None) if sys.platform != "win32" else object(), "mallinfo2"),
    reason="glibc only")

_POOLS_NOW = """
import ctypes, re, sys, tempfile, threading
from voiceio import memory
libc = ctypes.CDLL(None)
libc.malloc.restype = libc.fopen.restype = ctypes.c_void_p
libc.free.argtypes = libc.fclose.argtypes = [ctypes.c_void_p]
def pools():
    with tempfile.NamedTemporaryFile() as f:
        out = libc.fopen(f.name.encode(), b"w")
        libc.malloc_info(0, ctypes.c_void_p(out))
        libc.fclose(out)
        return len(re.findall(rb"<heap nr=", f.read()))
"""
# 24 threads allocate at the same time, then free: how many pools did glibc make?
_COUNT_POOLS = _POOLS_NOW + """
if sys.argv[1] == "limit" and not memory.limit_pools():
    sys.exit("no limit set")
gate = threading.Barrier(24)
def work():
    gate.wait()
    blocks = [libc.malloc(1000) for _ in range(50)]
    gate.wait()
    for b in blocks:
        libc.free(b)
threads = [threading.Thread(target=work) for _ in range(24)]
[t.start() for t in threads]
[t.join() for t in threads]
print(pools())
"""


def _pools(mode: str, monkeypatch) -> int:
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    monkeypatch.delenv("GLIBC_TUNABLES", raising=False)
    done = subprocess.run([sys.executable, "-c", _COUNT_POOLS, mode],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return int(done.stdout)


@_glibc
def test_threads_share_two_pools(monkeypatch):
    assert _pools("default", monkeypatch) > 2, "the test no longer shows the problem"
    assert _pools("limit", monkeypatch) <= 2


@pytest.mark.parametrize("name, value", [
    ("MALLOC_ARENA_MAX", "8"), ("GLIBC_TUNABLES", "glibc.malloc.arena_max=8")])
def test_a_limit_set_by_the_user_stays(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with patch.object(memory, "_libc_function") as libc:
        assert memory.limit_pools() is False
    libc.assert_not_called()


def test_without_glibc_both_do_nothing(monkeypatch):
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    monkeypatch.delenv("GLIBC_TUNABLES", raising=False)
    with patch.object(memory.ctypes, "CDLL", return_value=object()):
        assert memory.limit_pools() is False
        memory.give_back()


def test_give_back_trims_every_pool():
    trim = MagicMock()
    with patch.object(memory.ctypes, "CDLL", return_value=MagicMock(malloc_trim=trim)):
        memory.give_back()
    trim.assert_called_once_with(0)


# Runs a real entry point up to limit_pools(), then says what happened before it.
_START = _POOLS_NOW + """
def reached():
    print("pools", pools(), "threads", threading.active_count(),
          "heavy", sorted({"numpy", "torch", "onnxruntime", "ctranslate2"} & set(sys.modules)))
    raise SystemExit(0)
memory.limit_pools = reached
"""


@_glibc
@pytest.mark.parametrize("start", [
    'sys.argv = ["voiceio", "run"]\nfrom voiceio.cli import _entry_point\n_entry_point()',
    'sys.argv = ["voiceio.server"]\nimport shutil\nshutil.which = lambda name: "/x"\n'
    "from voiceio.server.__main__ import main\nmain()",
], ids=["daemon", "server"])
def test_the_limit_comes_before_any_thread_or_pool(start):
    if "server" in start:
        pytest.importorskip("aiohttp")
    done = subprocess.run([sys.executable, "-c", _START + start],
                          capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "pools 1 threads 1 heavy []", done.stdout + done.stderr


def test_loading_gives_memory_back_before_the_mic_exists():
    order: list[str] = []

    class MicOpened(Exception):
        pass

    def mic(*args, **kwargs):
        order.append("mic")
        raise MicOpened

    from voiceio import app
    from voiceio.config import Config
    with patch.object(app, "build_decoder", side_effect=lambda *a, **k: order.append("load")), \
            patch.object(app.memory, "give_back", side_effect=lambda: order.append("give_back")), \
            patch.object(app, "AudioRecorder", side_effect=mic), \
            patch.object(app, "load_vad"), patch.object(app.plat, "import_graphical_env"), \
            patch.object(app.hotkey_chain, "select"), patch.object(app.typer_chain, "select"), \
            pytest.raises(MicOpened):
        app.VoiceIO(Config())
    assert order == ["load", "give_back", "mic"]


def test_the_app_gives_memory_back_only_once():
    """Never after a dictation: it would hold up the open mic."""
    from voiceio import app
    assert inspect.getsource(app).count("give_back") == 1


def _worker_env() -> dict[str, str]:
    from voiceio.config import ModelConfig
    from voiceio.core.decoders import faster_whisper

    class Started(Exception):
        pass

    with patch.object(faster_whisper.subprocess, "Popen", side_effect=Started) as popen, \
            pytest.raises(Started):
        faster_whisper.Transcriber(ModelConfig())
    return popen.call_args.kwargs["env"]


def test_the_whisper_worker_gets_the_limit_and_the_rest_of_the_environment(monkeypatch):
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    monkeypatch.delenv("GLIBC_TUNABLES", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    env = _worker_env()
    assert env["MALLOC_ARENA_MAX"] == "2"
    assert env["CUDA_VISIBLE_DEVICES"] == "1"


def test_the_whisper_worker_keeps_a_limit_set_by_the_user(monkeypatch):
    monkeypatch.setenv("MALLOC_ARENA_MAX", "8")
    assert _worker_env()["MALLOC_ARENA_MAX"] == "8"
