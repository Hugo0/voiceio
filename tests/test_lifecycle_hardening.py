"""Tests for hotkey/typer/server/decoder/persistence lifecycle hardening."""
from __future__ import annotations

import asyncio
import json
import stat
import sys
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from voiceio import app as app_mod
from voiceio import config, history, retention
from voiceio.config import HistoryConfig, ModelConfig
from voiceio.hotkeys import base as hotkey_base
from voiceio.hotkeys import evdev as evdev_mod
from voiceio.hotkeys import pynput_backend, socket_backend
from voiceio.typers import clipboard as clip_mod
from voiceio.typers.paste import backspace_command


# ── Single source of truth for DEBOUNCE_SECS ────────────────────────────


def test_debounce_secs_has_single_canonical_value():
    assert app_mod._DEBOUNCE_SECS == hotkey_base.DEBOUNCE_SECS
    assert evdev_mod.DEBOUNCE_SECS == hotkey_base.DEBOUNCE_SECS
    assert pynput_backend.DEBOUNCE_SECS == hotkey_base.DEBOUNCE_SECS
    assert socket_backend.DEBOUNCE_SECS == hotkey_base.DEBOUNCE_SECS


# ── Hotkey stop() resource & timer cleanup ──────────────────────────────


def test_evdev_stop_wakes_reader_thread_and_closes_device(monkeypatch):
    """stop() signals the self-pipe so reader threads exit select() cleanly
    and close their own InputDevice handles without cross-thread os.close()."""
    import os
    import types

    dev_r, dev_w = os.pipe()
    closed = []

    class FakeDevice:
        def __init__(self, path):
            self.fd = dev_r

        def capabilities(self, verbose=False):
            return {1: [30, 44]}  # EV_KEY with KEY_A and KEY_Z

        def read(self):
            return []

        def close(self):
            closed.append(self.fd)
            if self.fd >= 0:
                os.close(self.fd)
                self.fd = -1

    fake_ecodes = types.SimpleNamespace(
        EV_KEY=1, KEY_A=30, KEY_Z=44, KEY_V=47,
        KEY_LEFTMETA=125, KEY_RIGHTMETA=126,
        KEY_LEFTCTRL=29, KEY_RIGHTCTRL=97,
        KEY_LEFTALT=56, KEY_RIGHTALT=100,
        KEY_LEFTSHIFT=42, KEY_RIGHTSHIFT=54,
        KEY_SPACE=57, KEY_ESC=1, KEY_PAUSE=119, KEY_INSERT=110,
        KEY_SCROLLLOCK=70, KEY_SYSRQ=99,
        **{f"KEY_{chr(c).upper()}": 1000 + c for c in range(ord("a"), ord("z") + 1) if chr(c) not in ("a", "z", "v")},
        **{f"KEY_{i}": 2000 + i for i in range(10)},
        **{f"KEY_F{i}": 3000 + i for i in range(1, 13)},
    )
    fake_evdev = types.SimpleNamespace(InputDevice=FakeDevice, ecodes=fake_ecodes)
    monkeypatch.setitem(sys.modules, "evdev", fake_evdev)
    monkeypatch.setitem(sys.modules, "evdev.ecodes", fake_ecodes)

    hk = evdev_mod.EvdevHotkey()
    try:
        with patch.object(evdev_mod.Path, "glob", return_value=[evdev_mod.Path("/dev/input/event0")]):
            hk.start("ctrl+v", lambda: None)
        assert len(hk._threads) == 1
        assert hk._threads[0].is_alive()
        hk.stop()
        assert hk._threads == []
        assert len(closed) == 1
        assert hk._wake_r is None and hk._wake_w is None
    finally:
        os.close(dev_w)


def test_pynput_stop_cancels_pending_autorepeat_release_timer(monkeypatch):
    import types

    monkeypatch.setattr(pynput_backend, "_AUTOREPEAT_SECS", 0.15)
    captured = {}

    class FakeListener:
        def __init__(self, on_press, on_release):
            captured["press"], captured["release"] = on_press, on_release
            self.stopped = False

        def start(self):
            pass

        def wait(self):
            pass

        def is_alive(self):
            return False

        def stop(self):
            self.stopped = True

    class KeyCode:
        def __init__(self, char):
            self.char = char

        def __eq__(self, other):
            return isinstance(other, KeyCode) and other.char == self.char

        def __hash__(self):
            return hash(self.char)

        @classmethod
        def from_char(cls, char):
            return cls(char)

    names = ("ctrl ctrl_l ctrl_r alt alt_l alt_r shift shift_l shift_r cmd cmd_l cmd_r esc").split()
    keyboard = types.SimpleNamespace(
        Listener=FakeListener,
        KeyCode=KeyCode,
        Key=types.SimpleNamespace(**{n: KeyCode("<" + n + ">") for n in names}),
    )
    monkeypatch.setitem(sys.modules, "pynput", types.SimpleNamespace(keyboard=keyboard))
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)
    from voiceio.typers import macos_keys       # when this runs on a Mac
    monkeypatch.setattr(macos_keys, "key_code", KeyCode.from_char)

    events: list[str] = []
    hk = pynput_backend.PynputHotkey()
    hk.start("ctrl+v", lambda: events.append("press"), lambda: events.append("release"))
    v = keyboard.KeyCode.from_char("v")
    captured["press"](keyboard.Key.ctrl)
    captured["press"](v)
    captured["release"](v)  # arms 0.15s autorepeat timer
    hk.stop()
    time.sleep(0.2)
    assert events == ["press"]  # release never fired after stop()


# ── Shared Linux backspace command & ClipboardTyper ydotool v0/v1 ───────


def test_backspace_command_per_tool():
    assert backspace_command("xdotool", 2) == [
        "xdotool", "key", "--clearmodifiers", "--delay", "12", "BackSpace", "BackSpace",
    ]
    assert backspace_command("ydotool", 2, ydotool_v1=True) == [
        "ydotool", "key", "14:1", "14:0", "14:1", "14:0",
    ]
    assert backspace_command("ydotool", 2, ydotool_v1=False) == [
        "ydotool", "key", "--key-delay", "2", "Backspace", "Backspace",
    ]
    assert backspace_command("wtype", 2) == [
        "wtype", "-s", "20", "-k", "BackSpace", "-k", "BackSpace",
    ]
    with pytest.raises(ValueError):
        backspace_command("unknown", 1)
    with pytest.raises(ValueError):
        backspace_command("xdotool", 0)
    with pytest.raises(ValueError):
        backspace_command("wtype", -2)


def test_every_wtype_call_settles_before_its_first_key(monkeypatch):
    """A new wtype virtual keyboard's first key can arrive before its keymap
    and be dropped (the first letter of each typed chunk, the ctrl of a
    paste chord), so each call sleeps briefly before the first key."""
    from unittest.mock import patch

    from voiceio.typers import modifier_guard, paste, wtype as wtype_mod
    monkeypatch.setattr(modifier_guard, "wait_for_release", lambda: None)
    with patch("subprocess.run") as run:
        wtype_mod.WtypeTyper().type_text("-n hi")
    assert run.call_args.args[0] == ["wtype", "-s", "20", "-"]
    assert run.call_args.kwargs["input"] == b"-n hi"
    assert paste.backspace_command("wtype", 1)[1:3] == ["-s", "20"]
    assert paste.paste_command("wtype", ["ctrl"], "v")[1:3] == ["-s", "20"]


def test_clipboard_typer_delete_uses_ydotool_v0_syntax_when_v0(monkeypatch):
    from voiceio.typers import ydotool as ydotool_mod

    monkeypatch.setattr(clip_mod.sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(
        clip_mod.shutil, "which",
        lambda name: f"/usr/bin/{name}" if name in {"wl-copy", "ydotool"} else None,
    )
    monkeypatch.setattr(ydotool_mod, "_needs_daemon", lambda: False)
    monkeypatch.setattr(ydotool_mod, "_has_uinput_access", lambda: True)
    typer = clip_mod.ClipboardTyper()
    with patch.object(clip_mod.subprocess, "run") as run:
        typer._delete(3)
    assert run.call_args.args[0] == [
        "ydotool", "key", "--key-delay", "2", "Backspace", "Backspace", "Backspace",
    ]


# ── Faster-Whisper Transcriber lifecycle ────────────────────────────────


def test_transcriber_shutdown_closes_stderr_and_prevents_resurrection(tmp_path):
    import numpy as np
    import subprocess
    from voiceio.core.decoders.base import DecodeError
    from voiceio.core.decoders.faster_whisper import Transcriber

    mock_proc = MagicMock()
    mock_proc.stdout.readline.return_value = "READY\n"
    mock_proc.poll.return_value = None
    with patch("voiceio.core.decoders.faster_whisper.subprocess.Popen", return_value=mock_proc) as popen:
        t = Transcriber(ModelConfig(name="small"))
        f = t._stderr_file
        assert f is not None and not f.closed
        t.shutdown()
        assert f.closed
        assert t._stderr_file is None
        assert t._proc is None
        assert t._read_with_timeout(0.1) is None
        # Post-shutdown decode/recover must NOT respawn a worker subprocess
        with pytest.raises(DecodeError, match="closed"):
            t.decode(np.zeros(1600, dtype=np.float32))
        assert popen.call_count == 1

    # Hung worker (wait times out on QUIT and terminate) must escalate to kill + wait
    hung_proc = MagicMock()
    hung_proc.stdout.readline.return_value = "READY\n"
    hung_proc.poll.return_value = None
    hung_proc.wait.side_effect = [
        subprocess.TimeoutExpired("w", 2),
        subprocess.TimeoutExpired("w", 2),
        0,
    ]
    with patch("voiceio.core.decoders.faster_whisper.subprocess.Popen", return_value=hung_proc):
        t2 = Transcriber(ModelConfig(name="small"))
    t2.shutdown()
    hung_proc.terminate.assert_called_once()
    hung_proc.kill.assert_called_once()
    assert hung_proc.wait.call_count == 3


def test_whisper_worker_runs_no_file_of_the_working_directory(tmp_path, monkeypatch):
    """voiceio started in an unpacked download must not run its json.py."""
    pytest.importorskip("faster_whisper")
    from voiceio.core.decoders.base import DecodeError
    from voiceio.core.decoders.faster_whisper import Transcriber

    ran = tmp_path / "ran"
    (tmp_path / "json.py").write_text(f"open({str(ran)!r}, 'w').close()\nraise SystemExit(3)\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(DecodeError, match="failed to start"):   # there is no such model
        Transcriber(ModelConfig(name=str(tmp_path / "no-model"), device="cpu"), local_files_only=True)
    assert not ran.exists()


# ── Server boundary validation & concurrency ────────────────────────────


def test_server_tts_rejects_malformed_json_shapes():
    aiohttp = pytest.importorskip("aiohttp")
    assert aiohttp is not None
    from test_server import run_with_client

    async def go(client):
        cases = [
            await client.post("/tts", data=b"[]", headers={"Content-Type": "application/json"}),
            await client.post("/tts", data=b"null", headers={"Content-Type": "application/json"}),
            await client.post("/tts", json={"text": 123}),
            await client.post("/tts", json={"text": ["hi"]}),
            await client.post("/tts", json={"text": "hi", "voice": 42}),
            await client.post("/tts", json={"text": "hi", "speed": True}),
            await client.post("/tts", json={"text": "hi", "speed": 0}),
            await client.post("/tts", json={"text": "hi", "speed": 0.0}),
            await client.post("/tts", json={"text": "hi", "speed": "0"}),
            await client.post("/tts", json={"text": "hi", "speed": float("nan")}),
        ]
        return [r.status for r in cases]

    statuses = run_with_client(go)
    assert all(s == 400 for s in statuses), f"Expected all 400, got {statuses}"


def test_server_runtime_tts_probe_is_single_flight_and_atomic():
    from voiceio.server.runtime import ServerRuntime

    rt = ServerRuntime.__new__(ServerRuntime)
    rt._tts = None
    rt._tts_probed = False
    rt._tts_lock = threading.Lock()
    rt.cfg = MagicMock(
        tts_engine="auto", tts_voice="", tts_speed=1.0,
        tts_model="", tts_allow_network=False,
    )
    rt.model_cfg = MagicMock(language="en")

    entered = threading.Event()
    release = threading.Event()
    calls = []
    fake_engine = MagicMock()
    fake_engine.name = "espeak"

    def slow_select(*args, **kwargs):
        calls.append(1)
        entered.set()
        release.wait(5)
        return fake_engine

    results: list[object] = []

    def worker():
        results.append(rt.tts)

    with patch("voiceio.tts.select", side_effect=slow_select):
        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        assert entered.wait(2)
        t2.start()
        time.sleep(0.05)
        # Before selection finishes, _tts_probed must still be False
        assert rt._tts_probed is False
        release.set()
        t1.join(2)
        t2.join(2)

    assert len(calls) == 1
    assert results == [fake_engine, fake_engine]
    assert rt._tts_probed is True


def test_server_ws_disconnect_before_final_still_commits():
    pytest.importorskip("aiohttp")
    from voiceio.server import app as server_app
    from voiceio.server.config import ServerConfig
    from test_server import FakeEngine

    class DisconnectOnFinalWS:
        def __init__(self):
            self.closed = False
            self.close_called = False
            self._msgs = [MagicMock(type=server_app.WSMsgType.TEXT, data=json.dumps({"type": "stop"}))]

        async def send_json(self, payload):
            if payload.get("type") == "final":
                raise ConnectionResetError("client gone")

        async def receive(self, timeout=None):
            return self._msgs.pop(0)

        async def close(self):
            self.closed = True
            self.close_called = True

    engine = FakeEngine()
    cfg = ServerConfig()

    async def run():
        app = server_app.build_app(cfg, runtime=engine)
        ws = DisconnectOnFinalWS()
        await server_app._run_stream(ws, engine, cfg, app)
        app[server_app.EXECUTOR].shutdown(wait=True)
        return ws

    ws = asyncio.run(run())
    assert engine.committed == ["Hello world."]
    assert ws.close_called is True


def test_server_ws_disconnect_during_ready_still_cleans_up_session_and_ignores_non_dict_text():
    pytest.importorskip("aiohttp")
    from voiceio.server import app as server_app
    from voiceio.server.config import ServerConfig
    from test_server import FakeEngine

    class DisconnectOnReadyWS:
        def __init__(self):
            self.closed = False

        async def send_json(self, payload):
            raise BrokenPipeError("gone on ready")

        async def receive(self, timeout=None):
            raise AssertionError("should not receive after ready failed")

        async def close(self):
            self.closed = True

    engine = FakeEngine()
    cfg = ServerConfig()

    async def run_ready_drop():
        app = server_app.build_app(cfg, runtime=engine)
        await server_app._run_stream(DisconnectOnReadyWS(), engine, cfg, app)
        app[server_app.EXECUTOR].shutdown(wait=True)

    asyncio.run(run_ready_drop())
    assert len(engine.sessions) == 1
    assert engine.sessions[0].started is True
    assert engine.sessions[0].stopped_with is None  # stop() ran with empty audio

    class NonDictTextWS:
        def __init__(self):
            self.closed = False
            self._msgs = [
                MagicMock(type=server_app.WSMsgType.TEXT, data="[]"),
                MagicMock(type=server_app.WSMsgType.TEXT, data="null"),
                MagicMock(type=server_app.WSMsgType.TEXT, data=json.dumps({"type": "stop"})),
            ]
            self.sent = []

        async def send_json(self, payload):
            self.sent.append(payload)

        async def receive(self, timeout=None):
            return self._msgs.pop(0)

        async def close(self):
            self.closed = True

    engine2 = FakeEngine()

    async def run_non_dict():
        app = server_app.build_app(cfg, runtime=engine2)
        ws = NonDictTextWS()
        await server_app._run_stream(ws, engine2, cfg, app)
        app[server_app.EXECUTOR].shutdown(wait=True)
        return ws

    ws2 = asyncio.run(run_non_dict())
    assert any(m.get("type") == "final" for m in ws2.sent)


# ── Atomic 0600 persistence ─────────────────────────────────────────────


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions only")
def test_history_prune_and_jsonl_trim_are_atomic_and_0600(tmp_path, monkeypatch):
    p = tmp_path / "history.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for i in range(6):
            f.write(json.dumps({"ts": i, "text": f"line {i}"}) + "\n")
    p.chmod(0o644)

    removed = history.prune(HistoryConfig(max_entries=2), path=p)
    assert removed == 4
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert len(p.read_text().splitlines()) == 2
    # No leftover temp files
    assert [f.name for f in tmp_path.iterdir()] == ["history.jsonl"]

    # retention.append_jsonl trim
    j = tmp_path / "trace.jsonl"
    monkeypatch.setattr(retention, "_JSONL_MAX_BYTES", 50)
    for i in range(10):
        retention.append_jsonl(j, {"i": i, "pad": "x" * 20})
    assert stat.S_IMODE(j.stat().st_mode) == 0o600
    assert not list(tmp_path.glob("*.tmp"))


def test_secure_write_concurrent_writers_do_not_collide(tmp_path):
    target = tmp_path / "shared.txt"
    errors: list[Exception] = []

    def writer(idx: int):
        try:
            for k in range(15):
                config.secure_write(target, f"writer-{idx}-{k}\n")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert not errors
    assert target.read_text().startswith("writer-")
    assert not list(tmp_path.glob("*.tmp"))


def test_secure_write_cleans_temp_file_on_encoding_error(tmp_path):
    target = tmp_path / "bad.txt"
    with pytest.raises((TypeError, LookupError)):
        config.secure_write(target, "hi", encoding="no-such-encoding-xyz")
    assert not target.exists()
    assert not list(tmp_path.glob("*.tmp"))
