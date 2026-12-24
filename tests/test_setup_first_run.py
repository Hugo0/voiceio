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

    def run(argv, timeout):
        seen.ran.append(argv)
        seen.granted = seen.works
        return True
    monkeypatch.setattr("voiceio.cli.doctor.run_as_root", run)
    return seen


def _state(**kw):
    checks = dict(_LINUX_CHECKS, evdev_access=False, pynput=False, display="wayland", ibus=False,
                  ibus_gi=False, **kw)
    return steps.SetupState(checks=checks, hotkey="ctrl+alt+v")


# ── the shortcut ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("name, answer, works, backend, ran", [
    ("KDE", True, True, "evdev", 1),
    ("Hyprland", True, True, "evdev", 1),
    ("KDE", True, False, "socket", 1),
    ("KDE", False, True, "socket", 0),
    ("ubuntu:GNOME", None, True, "socket", 0),     # not asked: setup makes the shortcut
])
def test_setup_offers_keyboard_access_where_the_shortcut_needs_it(
        monkeypatch, capsys, desktop, evdev, name, answer, works, backend, ran):
    desktop(name)
    evdev.works = works
    monkeypatch.setattr(steps, "_ask_yn", lambda q, default=True: (
        pytest.fail("asked") if answer is None else answer))
    state = _state()
    steps._select_output_backend(state)
    assert state.backend == backend and len(evdev.ran) == ran
    if answer is not None:
        assert "install the rule" in capsys.readouterr().out     # shown before it is run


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
    monkeypatch.setattr(steps, "_test_hotkey", lambda *a: pytest.fail("tested"))
    state = _state(is_linux=True)
    state.backend = "socket"
    steps._setup_desktop_shortcut(state)
    out = capsys.readouterr().out
    assert "Add New → Command or Script" in out and "hyprland" not in out
    assert steps._verify_hotkey(state) is False


def test_on_a_mac_the_terminal_cannot_test_the_shortcut(monkeypatch):
    monkeypatch.setattr(steps, "_test_hotkey", lambda *a: pytest.fail("tested"))
    state = steps.SetupState(checks={"is_mac": True, "is_linux": False, "is_windows": False})
    assert steps._verify_hotkey(state) is True


# ── KDE's input method ───────────────────────────────────────────────────

def test_kde_without_ibus_is_said_in_setup_and_at_the_end(monkeypatch, desktop, evdev, capsys):
    desktop("KDE")
    monkeypatch.setattr("voiceio.platform.detect", lambda: KDE)
    monkeypatch.setattr("voiceio.ibus.install.ensure", lambda: True)
    monkeypatch.setattr(steps, "_ask_yn", lambda q, default=True: True)
    state = _state()
    state.checks.update(ibus=True, ibus_gi=True)
    steps._select_output_backend(state)
    out = capsys.readouterr().out
    assert "Virtual Keyboard" in out and "auto-selected" not in out
    steps._print_not_ready_panel(state)
    out = capsys.readouterr().out
    assert "Virtual Keyboard" in out and "You're ready" not in out


# ── the last screen ──────────────────────────────────────────────────────

@pytest.fixture
def wizard(monkeypatch):
    """run_wizard with every step stubbed; returns what it printed at the end."""
    def run(*, service=True, hotkey=True, app_missing="", selftest=None):
        state = _state(is_linux=True)
        state.autostart, state.app_missing = True, app_missing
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
    wizard(app_missing="Accessibility")
    out = capsys.readouterr().out
    assert "Input Monitoring" in out and "voiceio service restart" in out and "You're ready" not in out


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
                        "[feedback]\nsound_enabled = false\n[commands]\nenabled = false\n")
    state = steps.SetupState(cur=config.load(cfg_paths), checks=dict(_LINUX_CHECKS))
    monkeypatch.setattr(steps, "_ask_choice", lambda options, default=0: 0)
    steps._step_extras(state)
    state.model_name, state.language, state.hotkey = "small", "en", "ctrl+alt+v"
    steps._write_config(**state.config_kwargs())
    now = config.load(cfg_paths)
    assert not now.tts.enabled and now.tts.speed == 1.3 and now.llm.enabled and now.llm.model == "phi3"
    assert not now.feedback.sound_enabled and not now.commands.enabled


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
def test_doctor_unpins_the_socket_once_the_keyboard_can_be_read(cfg_paths, before, after, capsys):  # noqa: F811
    from voiceio.cli import doctor
    config.secure_write(cfg_paths, f'[hotkey]\nbackend = "{before}"\n')
    doctor._use_keyboard_access()
    assert config.load(cfg_paths).hotkey.backend == after
    assert "voiceio service restart" in capsys.readouterr().out


@pytest.mark.parametrize("name, backend, ok, warned", [
    ("kde", "socket", True, True), ("kde", "auto", True, False), ("kde", "socket", False, False),
    ("sway", "socket", True, False),        # may well be meant
])
def test_doctor_names_a_pinned_socket_on_kde(cfg_paths, name, backend, ok, warned):  # noqa: F811
    config.secure_write(cfg_paths, f'[hotkey]\nbackend = "{backend}"\n')
    report = SimpleNamespace(platform=SimpleNamespace(desktop=name),
                             hotkey_backends=[SimpleNamespace(name="evdev", ok=ok)])
    assert bool(health._unused_keyboard_access(report)) is warned


def test_run_as_root_does_not_ask(monkeypatch):
    from voiceio.cli import doctor
    ran = []
    monkeypatch.setattr("voiceio.platform.privileged_argv", lambda argv: argv)
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("asked"))
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: ran.append(argv))
    assert doctor.run_as_root(["sudo", "true"], 5) and ran == [["sudo", "true"]]
