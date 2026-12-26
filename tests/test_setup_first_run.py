"""What a new user sees between the install and the first dictation."""
import subprocess
from types import SimpleNamespace

import pytest

from voiceio import config, health
from voiceio.backends import ProbeResult
from voiceio.setup import noninteractive, speech, steps
from test_setup import _LINUX_CHECKS, _patch_noninteractive, cfg_paths  # noqa: F401

KDE = SimpleNamespace(desktop="kde", display_server="wayland")


@pytest.fixture
def desktop(monkeypatch):
    def set_to(name):
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", name)
    return set_to


@pytest.fixture
def evdev(monkeypatch):
    """An evdev backend without access; `granted` after the rule ran."""
    seen = SimpleNamespace(granted=False, ran=[], works=True)

    def probe(self):
        return ProbeResult(ok=True) if seen.granted else ProbeResult(
            ok=False, reason="no", fix_cmd=["sudo", "sh", "-c", "install the rule"])
    monkeypatch.setattr("voiceio.hotkeys.evdev.EvdevHotkey.probe", probe)

    def run(argv, **kw):
        seen.ran.append(argv)
        seen.granted = seen.works
    monkeypatch.setattr("voiceio.platform.privileged_argv", lambda argv: argv)
    monkeypatch.setattr(subprocess, "run", run)
    return seen


def _state(**kw):
    checks = dict(_LINUX_CHECKS, evdev_access=False, pynput=False, display="wayland", ibus=False,
                  ibus_gi=False, **kw)
    return steps.SetupState(checks=checks, hotkey="ctrl+alt+v")


# ── the shortcut ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("name, answer, works, backend, ran", [
    ("KDE", "yes", True, "evdev", 1),
    ("Hyprland", "y", True, "evdev", 1),
    ("KDE", "y", False, "socket", 1),
    ("KDE", "n", True, "socket", 0),
    ("KDE", "", True, "socket", 0),
    ("KDE", "not now", True, "socket", 0),
    ("KDE", "no thank you", True, "socket", 0),
    ("ubuntu:GNOME", None, True, "socket", 0),     # not asked: setup makes the shortcut
])
def test_setup_offers_keyboard_access_where_the_shortcut_needs_it(
        monkeypatch, capsys, desktop, evdev, name, answer, works, backend, ran):
    desktop(name)
    evdev.works = works
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("asked") if answer is None else answer)
    state = _state()
    steps._select_output_backend(state)
    assert state.backend == backend and len(evdev.ran) == ran
    if answer is not None:
        out = capsys.readouterr().out     # shown before it is run, with the way back
        assert "install the rule" in out and "sudo rm /etc/udev/rules.d/60-voiceio-uaccess.rules" in out


def test_no_keyboard_access_is_not_written_down_as_a_choice():
    state = _state()
    state.backend = "socket"
    assert state.config_kwargs()["backend"] == "auto"
    state.backend = "evdev"
    assert state.config_kwargs()["backend"] == "evdev"


@pytest.mark.parametrize("answers, stored", [({}, "auto"), ({"backend": "socket"}, "socket")])
def test_noninteractive_setup_does_not_either(cfg_paths, monkeypatch, answers, stored):  # noqa: F811
    _patch_noninteractive(monkeypatch)
    monkeypatch.setattr(noninteractive, "_check_system", lambda: dict(
        _LINUX_CHECKS, evdev_access=False, pynput=False, display="wayland"))
    assert noninteractive.run_setup_noninteractive(answers) == 0
    assert config.load(cfg_paths).hotkey.backend == stored


def test_a_shortcut_nobody_set_up_is_not_tested(monkeypatch, desktop, capsys):
    desktop("KDE")
    monkeypatch.setattr(steps, "_test_hotkey", lambda *a: True)
    ready = []
    monkeypatch.setattr(steps, "_ask_yn", lambda q, default=True: bool(ready))
    state = _state(is_linux=True)
    state.backend = "socket"
    steps._setup_desktop_shortcut(state)
    out = capsys.readouterr().out
    assert "Add New → Command or Script" in out and "hyprland" not in out
    assert steps._verify_hotkey(state) is None
    ready.append(1)     # made in an earlier run
    assert steps._verify_hotkey(state) is True


@pytest.mark.parametrize("key, default, answer", [
    ("n", True, False), ("N", True, False), ("y", False, True), ("x", False, False),
    ("yes", False, True), ("no thank you", True, False), ("not now", True, False), ("n\x7fy", True, True),
    ("by no means", True, False), ("x", True, False)])
def test_yes_no_takes_the_letters(monkeypatch, key, default, answer):
    """A typed "n" was ignored, and Enter then said yes."""
    from voiceio.setup import ui

    def loop(menu):
        for k in key:
            menu.handle_key(k)
        return menu.selected
    monkeypatch.setattr(ui, "_menu_loop_unix", loop)
    monkeypatch.setattr(ui, "_menu_loop_win", loop)
    assert ui._ask_yn("Sure?", default) is answer


def test_a_config_that_says_socket_keeps_it(cfg_paths):  # noqa: F811
    config.secure_write(cfg_paths, '[hotkey]\nbackend = "socket"\n')
    state = steps.SetupState(cur=config.load(cfg_paths), checks=dict(_LINUX_CHECKS), backend="socket")
    assert state.config_kwargs()["backend"] == "socket"


@pytest.mark.parametrize("backend", ["socket", "auto"])
@pytest.mark.parametrize("word", [b"toggle", b"press"])
def test_testing_a_shortcut_gives_the_daemon_its_socket_back(monkeypatch, tmp_path, backend, word):
    """With "auto" in the config, too: the test cut the running daemon off."""
    import socket

    from voiceio.hotkeys.socket_backend import SocketHotkey
    monkeypatch.setattr("voiceio.hotkeys.chain.select", lambda *a, **k: SocketHotkey())

    from voiceio.setup import hotkey
    path = tmp_path / "v.sock"
    monkeypatch.setattr("voiceio.hotkeys.socket_backend.SOCKET_PATH", path)
    daemon = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    daemon.bind(str(path))
    daemon.settimeout(2)
    client = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)

    def press(*a, **kw):        # printed "Press … now": the test's own socket listens
        if "Press" in str(a):
            client.sendto(b"release", str(path))
            client.sendto(word, str(path))
    monkeypatch.setattr("builtins.print", press)
    assert hotkey._test_hotkey("ctrl+alt+v", backend) is True
    client.sendto(b"after", str(path))
    assert daemon.recv(64) == b"after"
    daemon.close()
    client.close()


@pytest.mark.parametrize("heard, before, after, sent", [
    (True, "idle", "recording", ["cancel"]), (True, "idle", "finalizing", ["cancel"]),
    (True, "idle", "idle", []), (True, None, None, []), (False, "idle", "idle", []),
    # The press ended a dictation of the user's, or left one alone.
    (True, "recording", "finalizing", []), (True, "recording", "recording", []),
    (True, "finalizing", "recording", []),
])
def test_testing_a_native_shortcut_leaves_no_recording_running(monkeypatch, heard, before, after, sent):
    """The running daemon hears the same keys."""
    from voiceio.setup import hotkey

    def daemon_is(state):
        if state is not None:
            config.STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            config.STATE_PATH.write_text(state)
    daemon_is(before)

    class Keys:
        name = "evdev"

        def start(self, combo, on_trigger):
            if heard:
                daemon_is(after)
                on_trigger()

        def stop(self):
            pass
    monkeypatch.setattr("voiceio.hotkeys.chain.select", lambda *a, **k: Keys())
    monkeypatch.setattr(hotkey, "_DAEMON_STARTS_SECS", 0.1)
    monkeypatch.setattr(hotkey, "_PRESS_SECS", 0.1)
    told = []
    monkeypatch.setattr("voiceio.control.send", told.append)
    assert hotkey._test_hotkey("ctrl+alt+v", "auto") is heard
    assert told == sent


def test_a_daemon_that_starts_during_the_test_keeps_its_socket(monkeypatch, tmp_path):
    import socket

    from voiceio.setup import hotkey
    path = tmp_path / "v.sock"
    monkeypatch.setattr("voiceio.hotkeys.socket_backend.SOCKET_PATH", path)
    monkeypatch.setattr(hotkey, "_toggle_command", lambda: "")
    old = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    old.bind(str(path))
    new = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    client = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    replace = type(path).replace

    def aside(self, target):
        replace(self, target)
        new.bind(str(path))
        new.settimeout(2)
    monkeypatch.setattr(type(path), "replace", aside)
    assert hotkey._test_hotkey("ctrl+alt+v", "socket") is False
    client.sendto(b"after", str(path))
    assert new.recv(64) == b"after" and list(tmp_path.iterdir()) == [path]
    for s in (old, new, client):
        s.close()


from voiceio.hotkeys.evdev import EvdevHotkey  # noqa: E402

_can_read = EvdevHotkey.can_read    # conftest replaces it for each test


def test_a_gamepad_anyone_may_read_is_no_keyboard(monkeypatch, tmp_path):
    pytest.importorskip("evdev")    # Linux only
    from voiceio.hotkeys import evdev as backend
    (tmp_path / "event0").touch()
    (tmp_path / "event1").touch()
    monkeypatch.setattr(backend, "_may_be_a_keyboard", lambda path: path.name == "event1")
    hk = backend.EvdevHotkey(input_dir=tmp_path)
    assert hk.probe().ok and _can_read(hk)
    real_open = open

    def denied(path, *a, **k):
        if str(path).endswith("event1"):
            raise PermissionError
        return real_open(path, *a, **k)
    monkeypatch.setattr("builtins.open", denied)
    monkeypatch.setattr(backend.os, "access", lambda p, mode: not str(p).endswith("event1"))
    monkeypatch.setattr("voiceio.platform.is_nixos", lambda: False)
    monkeypatch.setattr(backend, "_pynput_covers_hotkey", lambda: False)
    probe = hk.probe()
    assert not probe.ok and probe.fix_cmd and not _can_read(hk)


def test_on_a_mac_the_terminal_cannot_test_the_shortcut(monkeypatch):
    monkeypatch.setattr(steps, "_test_hotkey", lambda *a: pytest.fail("tested"))
    state = steps.SetupState(checks={"is_mac": True, "is_linux": False, "is_windows": False})
    assert steps._verify_hotkey(state) is True


# ── KDE's input method ───────────────────────────────────────────────────

def test_kde_without_ibus_is_said_in_setup_and_at_the_end(monkeypatch, desktop, evdev, capsys):
    desktop("KDE")
    monkeypatch.setattr("voiceio.platform.detect", lambda: KDE)
    monkeypatch.setattr("voiceio.ibus.install.ensure", lambda: True)
    monkeypatch.setattr("voiceio.typers.chain.resolve", lambda p: [])
    monkeypatch.setattr("builtins.input", lambda *a: "y")
    state = _state()
    state.checks.update(ibus=True, ibus_gi=True)
    steps._select_output_backend(state)
    out = capsys.readouterr().out
    assert "Virtual Keyboard" in out and "auto-selected" not in out
    steps._print_not_ready_panel(state)
    out = capsys.readouterr().out
    assert "Virtual Keyboard" in out and "You're ready" not in out


@pytest.mark.parametrize("other, asked", [("fcitx-bridge", False), ("ydotool", False), ("clipboard", True)])
def test_kde_that_can_type_another_way_is_left_alone(monkeypatch, other, asked):
    monkeypatch.setattr("voiceio.platform.detect", lambda: KDE)
    monkeypatch.setattr("voiceio.typers.chain.resolve", lambda p: [
        ("ibus", None, ProbeResult(ok=True)), (other, None, ProbeResult(ok=True))])
    monkeypatch.setattr("voiceio.health.kde_lacks_ibus", lambda p: True)
    assert bool(steps._kde_needs_ibus()) is asked
    assert steps._kde_types_with() == ("" if asked else other)


def test_fcitx5_alone_is_enough_to_type():
    steps._require_mic_and_typer(_state())      # doesn't exit


# ── the last screen ──────────────────────────────────────────────────────

@pytest.fixture
def wizard(monkeypatch):
    """run_wizard with every step stubbed; returns what it printed at the end."""
    def run(*, service=True, hotkey=True, app_missing="", permissions=(), microphone=False, selftest=None, autostart=True):
        state = _state(is_linux=True)
        state.autostart, state.app_missing = autostart, app_missing
        state.app_permissions, state.microphone_not_asked = list(permissions), microphone
        if not hotkey:
            state.problems.append("The shortcut ctrl+alt+v didn't answer.")
        for name in ("_refuse_ephemeral_env", "_preflight_deps", "_step_system_check", "_step_language",
                     "_step_model", "_step_hotkey", "_step_extras", "_step_finalize"):
            monkeypatch.setattr(steps, name, lambda *a, **k: None)
        monkeypatch.setattr(steps, "_welcome", lambda: state)
        monkeypatch.setattr(steps, "_start_service", lambda: service)
        monkeypatch.setattr("voiceio.selftest.after_setup", lambda **kw: SimpleNamespace(
            model_loaded=True, failed=selftest))
        steps.run_wizard()
    return run


def test_ready_only_when_everything_answered(wizard, capsys):
    wizard()
    assert "You're ready" in capsys.readouterr().out


@pytest.mark.parametrize("kw, said", [
    ({"service": False}, "didn't start"),
    ({"hotkey": False}, "didn't answer"),
    ({"selftest": SimpleNamespace(name="model")}, "speech model failed"),
])
def test_never_ready_when_something_failed(wizard, capsys, kw, said):
    wizard(**kw)
    out = capsys.readouterr().out
    assert said in out and "voiceio doctor --fix" in out
    assert "You're ready" not in out and "voiceio is running" not in out


def test_a_mac_without_permissions_is_told_what_to_click(wizard, capsys):
    wizard(app_missing="x", permissions=["Accessibility", "Input Monitoring"], microphone=True)
    out = capsys.readouterr().out
    assert "Accessibility and under Input Monitoring" in out and "voiceio service restart" in out
    assert "macOS asks for the microphone" in out and "You're ready" not in out


def test_a_mac_that_denied_the_microphone_is_sent_there(wizard, capsys):
    wizard(app_missing="x", permissions=["Microphone"])
    out = capsys.readouterr().out
    assert "under Microphone" in out and "Accessibility" not in out and "macOS asks" not in out


def test_a_mac_whose_app_was_not_built_is_told_why(wizard, capsys):
    wizard(app_missing="voiceio.app: no compiler.\n  Run 'voiceio service install'.")
    out = capsys.readouterr().out
    assert "no compiler" in out and "service install" in out and "You're ready" not in out


def test_without_a_service_the_start_command_is_named(wizard, capsys):
    wizard(hotkey=False, autostart=False)
    assert "voiceio run" in capsys.readouterr().out


# ── the questions ────────────────────────────────────────────────────────

def test_extras_are_one_question(monkeypatch):
    asked = []
    monkeypatch.setattr(steps, "_ask_choice", lambda options, default=0: asked.append(options) or default)
    for name in ("_step_tts", "_step_llm", "_step_advanced"):
        monkeypatch.setattr(steps, name, lambda s: pytest.fail("asked"))
    steps._step_extras(_state())
    assert len(asked) == 1


def test_running_setup_again_keeps_the_extras(cfg_paths, monkeypatch):  # noqa: F811
    config.secure_write(cfg_paths, "[tts]\nenabled = false\nspeed = 1.3\n[llm]\nenabled = true\nmodel = \"phi3\"\n"
                        "[feedback]\nsound_enabled = false\n[commands]\nenabled = false\n"
                        '[output]\nmethod = "clipboard"\nstreaming = false\nvoice_input_prefix = "[voice]\\n"\n')
    state = steps.SetupState(cur=config.load(cfg_paths), checks=dict(_LINUX_CHECKS))
    monkeypatch.setattr(steps, "_ask_choice", lambda options, default=0: 0)
    steps._step_extras(state)
    state.model_name, state.language, state.hotkey = "small", "en", "ctrl+alt+v"
    steps._write_config(**state.config_kwargs())
    now = config.load(cfg_paths)
    assert not now.tts.enabled and now.tts.speed == 1.3 and now.llm.enabled and now.llm.model == "phi3"
    assert not now.feedback.sound_enabled and not now.commands.enabled
    assert now.output.method == "clipboard" and not now.output.streaming
    assert now.output.voice_input_prefix == "[voice]\n"


def test_any_text_and_nested_table_survives_the_writer():
    import datetime
    import tomllib

    from voiceio.setup.configfile import _dump_toml
    cfg = {"my tools": {"on": True, "abc.def": 1, "when": datetime.date(2026, 12, 25)}, "output": {"a": "l1\nl2\t\"q\" \\ \x7f \x01 é"}, "mine": {"deep": {"a b": 1, "c": ["x\n"]}}}
    assert tomllib.loads(_dump_toml(cfg)) == cfg


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("available", [False, True])
def test_the_tray_setting_is_the_users(cfg_paths, monkeypatch, on, available):  # noqa: F811
    config.secure_write(cfg_paths, f"[tray]\nenabled = {str(on).lower()}\n")
    monkeypatch.setattr(steps, "_check_system", lambda: dict(_LINUX_CHECKS))
    for name in ("_print_capability_checks", "_ensure_cli_commands", "_require_mic_and_typer"):
        monkeypatch.setattr(steps, name, lambda *a: None)
    monkeypatch.setattr(steps, "_print_tray_check", lambda: available)
    state = steps.SetupState(cur=config.load(cfg_paths))
    steps._step_system_check(state)
    assert state.config_kwargs()["tray_enabled"] is on


# ── the download ─────────────────────────────────────────────────────────

def test_the_download_shows_how_far_it_is(monkeypatch):
    said = []
    monkeypatch.setattr("voiceio.core.decoders.check_runtime", lambda name: None)
    monkeypatch.setattr("voiceio.selftest.model_downloaded", lambda name: False)
    monkeypatch.setattr("voiceio.selftest._download",
                        lambda name, progress: progress(212 * 10**6, 660 * 10**6))
    monkeypatch.setattr(speech.Spinner, "set_message", lambda self, m: said.append(m))
    assert speech._fetch_model("parakeet-tdt-0.6b-v2")
    assert said == ["Downloading the speech model: 212 of 660 MB (32%)"]


def test_a_failed_download_says_what_to_do(monkeypatch, capsys):
    monkeypatch.setattr("voiceio.core.decoders.check_runtime", lambda name: None)
    monkeypatch.setattr("voiceio.selftest.model_downloaded", lambda name: False)

    def fail(name, progress):
        raise OSError("timed out")
    monkeypatch.setattr("voiceio.selftest._download", fail)
    assert not speech._fetch_model("parakeet-tdt-0.6b-v2")
    out = capsys.readouterr().out
    assert "internet connection" in out and "voiceio setup" in out and "timed out" in out


# ── doctor ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("before, after", [("socket", "auto"), ("evdev", "evdev")])
def test_doctor_unpins_the_socket_once_the_keyboard_can_be_read(cfg_paths, monkeypatch, before, after, capsys):  # noqa: F811
    from voiceio.cli import doctor
    monkeypatch.setattr("builtins.input", lambda *a: "")
    config.secure_write(cfg_paths, f'[hotkey]\nbackend = "{before}"\n')
    doctor._use_keyboard_access()
    assert config.load(cfg_paths).hotkey.backend == after
    assert "voiceio service restart" in capsys.readouterr().out


@pytest.mark.parametrize("text, answer", [
    ('[hotkey]\nbackend = "socket"\n', "n"),         # their own choice
    ('hotkey.backend = "socket"\n', "y"),            # a layout the writer can't edit
])
def test_doctor_leaves_the_config_alone_otherwise(cfg_paths, monkeypatch, capsys, text, answer):  # noqa: F811
    from voiceio.cli import doctor
    monkeypatch.setattr("builtins.input", lambda *a: answer)
    config.secure_write(cfg_paths, text)
    doctor._use_keyboard_access()
    assert cfg_paths.read_text() == text and "auto" in capsys.readouterr().out


@pytest.mark.parametrize("name, backend, ok, warned", [
    ("kde", "socket", True, True), ("kde", "auto", True, False), ("kde", "socket", False, False),
    ("sway", "socket", True, False),        # may well be meant
])
def test_doctor_names_a_pinned_socket_on_kde(cfg_paths, name, backend, ok, warned):  # noqa: F811
    config.secure_write(cfg_paths, f'[hotkey]\nbackend = "{backend}"\n')
    report = SimpleNamespace(platform=SimpleNamespace(desktop=name),
                             hotkey_backends=[SimpleNamespace(name="evdev", ok=ok)])
    assert bool(health._unused_keyboard_access(report)) is warned
