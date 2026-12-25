"""The crash spool: a dictation's audio survives a killed daemon."""
import os
import threading
from types import SimpleNamespace

import numpy as np

from voiceio import spool


def _wait(s):
    s.flush()


def test_recording_is_spooled_then_removed(tmp_path):
    s = spool.Spool(tmp_path)
    s.begin(7, 16000, prebuffer=np.ones(160, np.float32))
    s.write(7, np.full((320, 1), 0.5, np.float32))
    _wait(s)
    path = s.path(7, 16000)
    audio = np.fromfile(path, dtype=np.float32)
    assert len(audio) == 480 and audio[-1] == 0.5
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    s.finish(7)
    _wait(s)
    assert not path.exists()


def test_writes_for_unknown_or_finished_recordings_are_ignored(tmp_path):
    s = spool.Spool(tmp_path)
    s.write(1, np.ones(10, np.float32))
    s.finish(1)
    _wait(s)
    assert list(tmp_path.iterdir()) == []


def test_orphans_are_files_of_dead_processes(tmp_path, monkeypatch):
    long = np.zeros(32000, np.float32)
    (tmp_path / "recording-999999-3-16000.f32").write_bytes(long.tobytes())      # dead
    (tmp_path / f"recording-{os.getpid()}-4-16000.f32").write_bytes(long.tobytes())  # us
    (tmp_path / "recording-999998-1-16000.f32").write_bytes(np.zeros(100, np.float32).tobytes())
    (tmp_path / "notes.txt").write_text("x")
    monkeypatch.setattr(spool, "_alive", lambda pid: pid != 999999 and pid != 999998)
    found = spool.orphans(tmp_path)
    assert [(p.name, len(a), r) for p, a, r in found] == [("recording-999999-3-16000.f32", 32000, 16000)]
    assert not (tmp_path / "recording-999998-1-16000.f32").exists()   # too short: dropped
    assert (tmp_path / f"recording-{os.getpid()}-4-16000.f32").exists()


def test_a_short_word_is_no_less_an_orphan(tmp_path, monkeypatch):
    monkeypatch.setattr(spool, "_alive", lambda pid: False)
    for rid, secs in ((1, 0.7), (2, 0.2)):
        (tmp_path / f"recording-999999-{rid}-16000.f32").write_bytes(
            np.zeros(int(16000 * secs), np.float32).tobytes())
    assert [p.name for p, _, _ in spool.orphans(tmp_path)] == ["recording-999999-1-16000.f32"]


def test_missing_dir_has_no_orphans(tmp_path):
    assert spool.orphans(tmp_path / "nope") == []


def test_recorder_taps_every_chunk_of_a_recording():
    from unittest.mock import MagicMock
    from voiceio.config import AudioConfig
    from voiceio.recorder import AudioRecorder
    rec = AudioRecorder(AudioConfig())
    rec._stream = MagicMock()
    rec._ring.append(np.ones((80, 1), np.float32))
    got = []
    rec.start(tap=got.append)
    rec._callback(np.full((160, 1), 0.2, np.float32), 160, None, None)
    rec.stop()
    rec._callback(np.full((160, 1), 0.3, np.float32), 160, None, None)   # after stop: not tapped
    assert [len(c) for c in got] == [80, 160]


def test_daemon_recovers_an_orphan_into_history(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from voiceio import app, feedback, history
    orphan = tmp_path / "recording-999999-1-16000.f32"
    orphan.write_bytes(np.zeros(32000, np.float32).tobytes())
    monkeypatch.setattr(spool, "spool_dir", lambda: tmp_path)
    monkeypatch.setattr(spool, "_alive", lambda pid: False)
    saved, told = [], []
    monkeypatch.setattr(history, "append", lambda text, **kw: saved.append((text, kw)))
    monkeypatch.setattr(feedback, "notify", lambda title, body, urgent=False: told.append(body))
    vio = app.VoiceIO.__new__(app.VoiceIO)
    vio.recorder = SimpleNamespace(sample_rate=16000)
    vio.engine = MagicMock()
    vio.engine.transcribe.return_value = SimpleNamespace(text="the words that were cut off", raw="r")
    vio.cfg = SimpleNamespace(history=None)
    vio._spool = spool.Spool(tmp_path)
    vio._hotkey_lock, vio._untyped = threading.Lock(), {}
    vio._recover_orphans()
    assert saved[0][0] == "the words that were cut off"
    assert saved[0][1]["extra"] == {"recovered": True}
    assert "paste-last" in told[0]
    assert not orphan.exists()


def test_a_folder_others_can_open_is_not_used(tmp_path, monkeypatch):
    """The /tmp fallback: someone else may have made the folder first."""
    shared = tmp_path / "spool"
    shared.mkdir()
    shared.chmod(0o755)
    (shared / "recording-999999-3-16000.f32").write_bytes(np.zeros(32000, np.float32).tobytes())
    monkeypatch.setattr(spool, "_alive", lambda pid: False)
    assert spool.orphans(shared) == []                   # a planted file is not decoded
    s = spool.Spool(shared)
    s.begin(7, 16000, prebuffer=np.ones(160, np.float32))
    _wait(s)
    assert not s.path(7, 16000).exists()                 # and nothing is written there


def test_a_symlinked_folder_is_not_used(tmp_path):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    (tmp_path / "spool").symlink_to(real)
    s = spool.Spool(tmp_path / "spool")
    s.begin(7, 16000, prebuffer=np.ones(160, np.float32))
    _wait(s)
    assert list(real.iterdir()) == []


def test_a_new_folder_is_private(tmp_path):
    s = spool.Spool(tmp_path / "new" / "spool")
    s.begin(7, 16000, prebuffer=np.ones(160, np.float32))
    _wait(s)
    assert s.path(7, 16000).exists()
    assert oct((tmp_path / "new" / "spool").stat().st_mode & 0o777) == "0o700"


def test_a_cancelled_recording_is_gone_before_the_writer_gets_to_it(tmp_path):
    s, disk = spool.Spool(tmp_path), threading.Event()
    s.begin(7, 16000, prebuffer=np.ones(160, np.float32))
    _wait(s)
    s._queue.put(("flush", 0, SimpleNamespace(set=lambda: disk.wait(5))))
    s.begin(8, 16000, prebuffer=np.ones(160, np.float32))
    s.cancel(7)
    s.cancel(8)
    assert not s.path(7, 16000).exists()
    disk.set()
    s.write(8, np.ones(160, np.float32))
    _wait(s)
    assert list(tmp_path.iterdir()) == [] and not s._cancelled


def test_orphans_come_in_the_order_they_were_spoken(tmp_path, monkeypatch):
    monkeypatch.setattr(spool, "_alive", lambda pid: False)
    names = [("999999-10-16000", 2000), ("999999-9-16000-typed", 2000), ("999998-50-16000", 1000)]
    for name, at in names:
        path = tmp_path / f"recording-{name}.f32"
        path.write_bytes(np.zeros(16000, np.float32).tobytes())
        os.utime(path, (at, at))
    found = [p for p, _, _ in spool.orphans(tmp_path)]
    assert [p.name for p in found] == [f"recording-{n}.f32" for n, _ in reversed(names)]
    assert [spool.was_typed(p) for p in found] == [False, True, False]
