"""Shared test fixtures."""
from __future__ import annotations

import functools
import os
import sys
import tempfile
from pathlib import Path

# macOS caps AF_UNIX paths at 104 bytes and its default temp dir is deeper than
# that, so tests that bind a socket under tmp_path need a short temp root.
if sys.platform == "darwin":
    os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", "/tmp")

# Sandbox HOME and the XDG dirs *before* voiceio is imported: config paths are
# resolved at import time, and a test that forgets to patch one (or a daemon
# thread outliving its monkeypatch) must land here, never in the user's real
# history/traces. Caches stay real so model loads don't re-download.
_REAL_HOME = Path.home()
os.environ.setdefault("XDG_CACHE_HOME", str(_REAL_HOME / ".cache"))
os.environ.setdefault("HF_HOME", str(Path(os.environ["XDG_CACHE_HOME"]) / "huggingface"))
_SANDBOX = Path(tempfile.mkdtemp(prefix="voiceio-tests-"))
os.environ["HOME"] = str(_SANDBOX)
# Run under sudo, the CLI would refuse every user-scoped command.
for _var in ("SUDO_USER", "DOAS_USER"):
    os.environ.pop(_var, None)
# `voiceio learn` re-execs itself into an idle systemd scope; never from tests.
os.environ["VOICEIO_IDLE_SCOPE"] = "1"
for _var, _sub in (
    ("XDG_CONFIG_HOME", ".config"),
    ("XDG_STATE_HOME", ".local/state"),
    ("XDG_DATA_HOME", ".local/share"),
):
    os.environ[_var] = str(_SANDBOX / _sub)

import pytest  # noqa: E402

from voiceio import config  # noqa: E402
from voiceio.platform import Platform  # noqa: E402


def pytest_sessionstart(session):
    for path in (config.CONFIG_DIR, config.LOG_DIR):
        assert _SANDBOX in path.parents, f"test state escaped the sandbox: {path}"


@pytest.fixture(autouse=True)
def _spare_the_live_engine(monkeypatch):
    """Engine lookup sees only processes this test run started. The real one
    SIGTERMed the user's running IBus engine mid-dictation on every run."""
    from voiceio import ibus

    real = ibus.engine_pids

    def ours() -> list[int]:
        def parent(pid: int) -> int:
            try:
                stat = Path(f"/proc/{pid}/stat").read_text()
            except OSError:
                return -1
            return int(stat.rsplit(")", 1)[1].split()[1])
        return [p for p in real() if parent(p) == os.getpid()]

    monkeypatch.setattr(ibus, "engine_pids", ours)


@pytest.fixture(autouse=True)
def _quiet_desktop(monkeypatch):
    """No real notifications or sounds: tests drive the daemon's failure paths
    ("microphone unavailable"), which popped up on the developer's desktop."""
    from voiceio import feedback
    # Its answer changes the words of the microphone alert.
    monkeypatch.setattr("voiceio.macos_launcher.microphone_refused", lambda: False)
    monkeypatch.setattr(feedback, "_send_notification", lambda *a, **k: None)
    # Notifications with buttons go straight to notify-send: degrade them to
    # the plain path above (tests of notify_actions itself fake subprocess).
    monkeypatch.setattr(feedback, "_notify_send_has_actions", lambda: False)
    monkeypatch.setattr(feedback, "_play", lambda *a, **k: None)
    # No busctl/playerctl/wpctl/pactl: a test with pause_media or duck_volume
    # on must not pause the user's music or change their volume.
    from voiceio import quiet_audio

    def blocked(argv, **kwargs):
        raise OSError(f"tests must not run {argv[0]}")

    monkeypatch.setattr(quiet_audio, "_which", lambda name: None)
    monkeypatch.setattr(quiet_audio, "_run", blocked)


_DESKTOP_TOOLS = frozenset({
    "ydotool", "wtype", "xdotool", "xprop", "wl-copy", "wl-paste", "xclip", "xsel",
    "hyprctl", "swaymsg", "niri", "tmux",
    "busctl", "ioreg",   # voiceio.presence: whether the developer is at their desk
    "pmset",   # voiceio.power: on a laptop on battery, the idle audio policy would vary
    "launchctl",   # voiceio.service: would load agents into the developer's session
    # voiceio.macos_launcher: would build and register voiceio.app; open: doctor
    # --fix opens System Settings
    "xcode-select", "xcrun", "clang", "codesign", "lsregister", "open",
})


@pytest.fixture(autouse=True)
def _systemd_service(monkeypatch):
    """voiceio.service takes its systemd paths, as on CI, unless a test opts
    into macOS: the service tests describe systemd and would fail on a Mac."""
    from voiceio import service
    monkeypatch.setattr(service, "_IS_MAC", False)


@pytest.fixture(autouse=True)
def _no_real_desktop_tools(monkeypatch):
    """Nothing reaches the developer's desktop: no keystrokes, no clipboard
    writes, no compositor queries. A test that forgot to mock the IBus
    typer's no-focus fallback pasted into whatever window had focus. Tests
    that patch subprocess.run themselves replace this guard."""
    import subprocess

    real = subprocess.run

    def guarded(args, *a, **k):
        argv0 = args[0] if isinstance(args, (list, tuple)) else str(args).split()[0]
        if os.path.basename(str(argv0)) in _DESKTOP_TOOLS:
            raise FileNotFoundError(f"tests must not run {argv0}")
        return real(args, *a, **k)

    monkeypatch.setattr(subprocess, "run", guarded)
    from voiceio.typers import keymap, paste
    monkeypatch.setattr(paste, "_focus_cache", (float("-inf"), False))
    # The developer's keyboard layout (gsettings, kxkbrc, localectl) must
    # not decide whether ydotool types or pastes in a test.
    monkeypatch.setattr(keymap, "layout", lambda: None)
    # Nor may the developer's own typing during a run (test_x11_keys.py).
    from voiceio.hotkeys import x11_keys
    monkeypatch.setattr(x11_keys, "follow", lambda *a, **k: None)


@functools.lru_cache(maxsize=None)
def _sounddevice():
    """Once per run: without PortAudio, each try searches the system for it
    with a dozen subprocesses, which doubled the time of the whole suite."""
    try:
        from voiceio.portaudio_mac import load_sounddevice
        return load_sounddevice()
    except Exception:  # not installed, or PortAudioError: no sound server
        return None


@pytest.fixture(autouse=True)
def _no_real_audio(monkeypatch, tmp_path):
    """No real mic or speaker stream: opening one shows the mic as in use on
    the developer's desktop and wakes the sound card. Behaves like a machine
    without audio devices (CI); tests that need a stream fake it. Mains power,
    so the idle audio policy is deterministic on a laptop on battery."""
    monkeypatch.setattr("voiceio.power.POWER_SUPPLY", tmp_path / "no-power-supply")
    # A stream reopen re-initialises PortAudio: never the real one in tests,
    # and no test inherits another's re-init backoff.
    from voiceio import audio_devices
    monkeypatch.setattr(audio_devices, "_reinitialize", lambda: None)
    monkeypatch.setattr(audio_devices, "_last_refresh", float("-inf"))
    # A test that leaves its daemon recording leaves the thread that watches
    # the mic: it must not reopen streams during later tests.
    monkeypatch.setattr("voiceio.mic_watch.CHECK_SECS", 3600.0)
    # A daemon's run() registers its cleanup and marks its shutdown here.
    monkeypatch.setattr(audio_devices, "_before_restart", None)
    monkeypatch.setattr(audio_devices, "_shutting_down", False)
    sd = sys.modules.get("sounddevice") or _sounddevice()
    if sd is None:
        return

    def refuse(*a, **k):
        raise sd.PortAudioError("tests must not open real audio devices")

    monkeypatch.setattr(sd, "InputStream", refuse)
    monkeypatch.setattr(sd, "OutputStream", refuse)


_LOOPBACK = ("127.", "::1", "localhost", "0.0.0.0")


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """No test reaches the internet: a report test that forgot its mock would
    post to the public feedback board. Loopback (the server tests, a local
    Ollama probe) and Unix sockets still work."""
    import socket

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _check(addr):
        if isinstance(addr, tuple) and not str(addr[0]).startswith(_LOOPBACK):
            raise ConnectionRefusedError(f"tests must not reach the network: {addr[0]}")

    def connect(self, addr):
        _check(addr)
        return real_connect(self, addr)

    def connect_ex(self, addr):
        _check(addr)
        return real_connect_ex(self, addr)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)

    from voiceio import report

    def refuse(url, **kwargs):
        raise ConnectionRefusedError(f"tests must not post reports: {url[:60]}")

    monkeypatch.setattr(report, "_urlopen", refuse)


@pytest.fixture(autouse=True)
def _no_real_spool(monkeypatch, tmp_path):
    """A test's recording must never land in the real crash spool: the
    running daemon would recover it into the developer's history."""
    from voiceio import spool
    monkeypatch.setattr(spool, "spool_dir", lambda: tmp_path / "voiceio-spool")


@pytest.fixture(autouse=True)
def _no_shared_reports(monkeypatch, tmp_path):
    """Each test starts with no posted reports, so doctor never looks for replies."""
    from voiceio import replies
    monkeypatch.setattr(replies, "_path", lambda: tmp_path / "reports.json")


@pytest.fixture(autouse=True)
def _no_real_keyboards(monkeypatch):
    """The modifier guard reads the developer's real keyboards: holding Ctrl
    while tests run would slow every typer test by its timeout."""
    from voiceio.hotkeys.evdev import EvdevHotkey
    from voiceio.typers import modifier_guard
    monkeypatch.setattr(modifier_guard, "_open_keyboards", lambda: [])
    # A daemon on the socket looks for them on each watchdog check.
    monkeypatch.setattr(EvdevHotkey, "can_read", lambda self: False)


@pytest.fixture(autouse=True)
def _something_types_here(monkeypatch):
    """A test machine may have no desktop; setup would say so."""
    from voiceio.setup import system
    real = system.typing_problem
    monkeypatch.setattr(system, "typing_problem", lambda: "")
    return real


@pytest.fixture
def real_typing_problem(_something_types_here):
    return _something_types_here


@pytest.fixture(autouse=True)
def _no_real_session(monkeypatch):
    """Each start asks logind whether the session is locked."""
    from voiceio import presence
    monkeypatch.setattr(presence.SessionProbe, "shut_out", lambda self: None)
    monkeypatch.setattr(presence.MacSessionProbe, "shut_out", lambda self: None)


@pytest.fixture(autouse=True)
def _no_hotkeys_left_over(monkeypatch):
    """A hotkey another test never stopped: on macOS the watchdog would start
    its listener again, and its keys would count as the user's."""
    import collections

    from voiceio.hotkeys import activity, pynput_backend
    monkeypatch.setattr(pynput_backend.PynputHotkey, "_started", [])
    for name, fresh in (("_typed", float("-inf")), ("_chord", float("-inf")),
                        ("_clicks", collections.deque(maxlen=8)), ("_seen", collections.deque(maxlen=32))):
        monkeypatch.setattr(activity, name, fresh)


@pytest.fixture(autouse=True)
def _isolate_user_state(tmp_path, monkeypatch):
    """Keep tests out of the user's real state dir (recordings, history)."""
    # The old-log cleanup also rewrites the IBus engine's log in /tmp and
    # $XDG_RUNTIME_DIR: never the developer's real one.
    monkeypatch.setattr("voiceio.logscrub._runtime_dirs", lambda: [tmp_path / "run"])
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))  # voiceio.learn
    monkeypatch.setattr("voiceio.retention.RECORDINGS_DIR", tmp_path / "recordings")
    monkeypatch.setattr("voiceio.config.RECORDINGS_DIR", tmp_path / "recordings")
    monkeypatch.setattr("voiceio.config.HISTORY_PATH", tmp_path / "history.jsonl")
    monkeypatch.setattr("voiceio.history.HISTORY_PATH", tmp_path / "history.jsonl")
    # Corrections, vocabulary and config out of the user's real dirs.
    monkeypatch.setattr("voiceio.config.STATE_PATH", tmp_path / "voiceio.state")
    monkeypatch.setattr("voiceio.config.CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr("voiceio.config.CONFIG_PATH", tmp_path / "config" / "config.toml")
    monkeypatch.setattr("voiceio.config.CONSENT_PATH", tmp_path / "config" / "consent.json")
    monkeypatch.setattr("voiceio.config.CORRECTIONS_PATH", tmp_path / "config" / "corrections.json")
    monkeypatch.setattr("voiceio.config.FLAGGED_PATH", tmp_path / "config" / "flagged.txt")
    monkeypatch.setattr("voiceio.config.LOG_DIR", tmp_path / "state")
    monkeypatch.setattr(
        "voiceio.corrections.CORRECTIONS_PATH", tmp_path / "config" / "corrections.json",
    )
    monkeypatch.setattr("voiceio.corrections.FLAGGED_PATH", tmp_path / "config" / "flagged.txt")
    monkeypatch.setattr("voiceio.config.TRACES_PATH", tmp_path / "state" / "traces.jsonl")
    monkeypatch.setattr("voiceio.retention.TRACES_PATH", tmp_path / "state" / "traces.jsonl")
    monkeypatch.setattr(
        "voiceio.config.POSTCORRECT_PAIRS_PATH", tmp_path / "state" / "postcorrect_pairs.jsonl",
    )


@pytest.fixture
def fake_evdev(monkeypatch):
    """`import evdev` succeeds on machines where the Linux-only package isn't installed."""
    import sys
    from unittest.mock import MagicMock
    monkeypatch.setitem(sys.modules, "evdev", MagicMock())


@pytest.fixture
def linux_x11():
    return Platform(
        os="linux", display_server="x11", desktop="unknown",
        has_xdotool=True, has_xclip=True,
    )


@pytest.fixture
def linux_wayland_gnome():
    return Platform(
        os="linux", display_server="wayland", desktop="gnome",
        has_ydotool=True, has_wl_copy=True,
        has_input_group=True, has_uinput_access=True,
    )


@pytest.fixture
def linux_wayland_sway():
    return Platform(
        os="linux", display_server="wayland", desktop="sway",
        has_wtype=True, has_ydotool=True, has_wl_copy=True,
        has_input_group=True,
    )


@pytest.fixture
def macos():
    return Platform(os="darwin", display_server="quartz", desktop="macos")


@pytest.fixture
def windows():
    return Platform(os="windows", display_server="win32", desktop="windows")


def pytest_sessionfinish(session, exitstatus):
    import shutil
    shutil.rmtree(_SANDBOX, ignore_errors=True)


@pytest.fixture(autouse=True)
def _no_sherpa_features(monkeypatch):
    """The default decoder depends on optional runtimes (sherpa-onnx, cohere):
    pin both to "not installed" so results don't vary with the developer's venv.
    Tests of those paths patch `features` themselves."""
    from voiceio.core.decoders import cohere, sherpa
    monkeypatch.setattr(sherpa, "features", lambda: sherpa.SherpaFeatures())
    monkeypatch.setattr(cohere, "features", lambda: cohere.CohereFeatures())
