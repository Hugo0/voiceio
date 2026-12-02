import subprocess
import sys

import pytest

from voiceio.ibus import engine_pids

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="engine_pids reads /proc; the IBus engine is Linux-only")


def test_engine_pids_match_exact_argv_not_lookalikes(tmp_path):
    log = tmp_path / "voiceio-ibus-engine.log"
    log.write_text("")
    sleeper = "import time; time.sleep(30)"
    # argv after -c is passed through untouched: [python, -c, code, -m, module]
    engine = subprocess.Popen([sys.executable, "-c", sleeper, "-m", "voiceio.ibus.engine"])
    lookalike = subprocess.Popen(["tail", "-f", str(log)])  # what pgrep -f used to kill
    try:
        pids = engine_pids()
        assert engine.pid in pids
        assert lookalike.pid not in pids
    finally:
        engine.kill()
        lookalike.kill()


def test_kill_stale_engines_waits_for_exit(tmp_path):
    from voiceio.ibus.session import _running, kill_stale_engines
    # Exits ~0.15s after SIGTERM — a slow engine whose cleanup used to run
    # after the successor had already bound the socket.
    code = ("import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, lambda *a: (time.sleep(0.15), sys.exit(0)))\n"
            "print('READY', flush=True)\n"
            "time.sleep(30)")
    with subprocess.Popen(
        [sys.executable, "-c", code, "-m", "voiceio.ibus.engine"],
        stdout=subprocess.PIPE, text=True,
    ) as slow:
        try:
            assert slow.stdout is not None
            assert slow.stdout.readline().strip() == "READY"
            kill_stale_engines(tmp_path / "sock")
            assert not _running(slow.pid)
            slow.wait(timeout=1)  # already gone (reaped here), not still exiting
        finally:
            if slow.poll() is None:
                slow.kill()
                slow.wait(timeout=1)
