"""Setup and doctor say what can't work on this desktop (reading 1 of 26
December 2026)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from voiceio import health, install_env, service
from voiceio.backends import ProbeResult
from voiceio.cli import doctor
from voiceio.setup import hotkey, noninteractive, steps, system, ui
from voiceio.typers import clipboard, ydotool

OK, NO = ProbeResult(ok=True), ProbeResult(ok=False, reason="not running", fix_hint="start it")
_CHECKS = {
    "is_windows": False, "is_mac": False, "is_linux": True, "display": "wayland", "audio": True,
    "audio_devices": [object()], "pynput": False, "xdotool": False, "xclip": False, "ydotool": False,
    "wtype": False, "ibus": False, "ibus_gi": False, "cuda": False, "evdev_access": True,
}


@pytest.fixture
def on(monkeypatch, real_typing_problem):
    """This desktop, and what its typing tools say."""
    def set_up(desktop: str, display: str = "wayland", im: str = "", **probes):
        p = SimpleNamespace(os="linux", display_server=display, desktop=desktop, input_method=im,
                            is_mac=False, is_windows=False, is_linux=True)
        monkeypatch.setattr("voiceio.platform.detect", lambda: p)
        monkeypatch.setattr("voiceio.platform._detect_desktop", lambda: desktop)
        monkeypatch.setattr("voiceio.platform._detect_input_method", lambda: im)
        monkeypatch.setattr("voiceio.typers.chain.resolve", lambda p, override=None, **k: [
            (n, None, r) for n, r in probes.items()])
        monkeypatch.setattr(system, "typing_problem", real_typing_problem)
        return p
    return set_up


# ── what types here ──────────────────────────────────────────────────────

@pytest.mark.parametrize("display, desktop, tools, enough", [
    ("wayland", "hyprland", {"xdotool"}, False), ("x11", "i3", {"wtype"}, False),
    ("wayland", "gnome", {"wtype"}, False), ("wayland", "hyprland", {"wtype"}, True),
    ("x11", "i3", {"xdotool"}, True), ("wayland", "gnome", {"ydotool"}, True),
    ("wayland", "gnome", {"ibus", "ibus_gi"}, True), ("x11", "i3", {"ibus", "ibus_gi"}, False),
])
def test_only_a_tool_the_daemon_would_use_counts(on, display, desktop, tools, enough):
    on(desktop, display, clipboard=NO)
    assert system.has_typing_tool({**_CHECKS, "display": display, **dict.fromkeys(tools, True)}) is enough


def test_ibus_without_its_daemon_is_said_before_the_end(on, monkeypatch, capsys):
    on("hyprland", ibus=NO, clipboard=NO)
    monkeypatch.setattr("voiceio.ibus.install.ensure", lambda: True)
    state = steps.SetupState(checks={**_CHECKS, "ibus": True, "ibus_gi": True})
    steps._select_output_backend(state)
    assert state.problems and "ibus: not running" in state.problems[0] and "start it" in state.problems[0]


def test_kde_without_the_setting_is_not_healthy(on, monkeypatch):
    monkeypatch.setattr(health, "kde_lacks_ibus", lambda p, rc=None: True)
    on("kde", ibus=OK, clipboard=NO)
    assert "KDE needs one setting" in system.typing_problem()
    on("kde", ibus=OK, ydotool=OK)
    assert system.typing_problem() == ""


def test_wtype_does_not_paste_where_it_cannot_press_keys(monkeypatch):
    monkeypatch.setattr(clipboard.sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(clipboard.shutil, "which", lambda n: f"/usr/bin/{n}" if n in ("wl-copy", "wtype") else None)
    for desktop, works in (("ubuntu:GNOME", False), ("KDE", False), ("Hyprland", True), ("sway", True)):
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", desktop)
        assert clipboard.ClipboardTyper().probe().ok is works, desktop


def test_ibus_is_optional_beside_fcitx5(on, monkeypatch):
    from voiceio import platform
    monkeypatch.setattr(platform.shutil, "which", lambda n: None)
    on("hyprland", im="fcitx", **{"fcitx-bridge": OK})
    assert platform._probe_ibus()
    on("hyprland", clipboard=OK)
    assert not platform._probe_ibus()
    on("gnome", ydotool=OK)         # IBus is what shows the words as you speak there
    assert not platform._probe_ibus()


# ── doctor judges what the config uses ───────────────────────────────────

@pytest.mark.parametrize("pinned, evdev, healthy, active", [
    ("", False, True, "pynput"), ("evdev", False, False, None), ("evdev", True, True, "evdev"),
])
def test_a_backend_the_config_rules_out_does_not_count(pinned, evdev, healthy, active):
    def backend(name, ok):
        return health.BackendStatus(name=name, ok=ok, reason="", fix_hint="", fix_cmd=[])
    report = health.HealthReport(platform=None, audio_ok=True, hotkey_pinned=pinned)
    report.hotkey_backends = [backend("pynput", True), backend("evdev", evdev)]
    report.typer_backends = [backend("xdotool", True)]
    assert report.all_ok is healthy and report.active_hotkey == active
    report.kde_blocks_typing = True
    assert not report.all_ok


def test_a_pinned_backend_outside_the_chain_is_probed():
    chain = SimpleNamespace(resolve=lambda p, override=None: [(override or "ibus", None, OK)])
    assert [n for n, _, _ in health._with_pinned(chain, None, "wtype")] == ["wtype", "ibus"]
    assert [n for n, _, _ in health._with_pinned(chain, None, "")] == ["ibus"]


# ── ydotoold ─────────────────────────────────────────────────────────────

def test_ydotoolds_repair_ends(monkeypatch, tmp_path):
    """`sudo ydotoold` never returned."""
    monkeypatch.setattr(ydotool, "_UNIT_DIRS", (("--user", (str(tmp_path / "u"),)), ("", (str(tmp_path / "s"),))))
    assert ydotool._daemon_command() == []
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "ydotool.service").touch()
    assert ydotool._daemon_command() == ["sudo", "systemctl", "enable", "--now", "ydotool.service"]
    (tmp_path / "u").mkdir()
    (tmp_path / "u" / "ydotool.service").touch()
    assert ydotool._daemon_command() == ["systemctl", "--user", "enable", "--now", "ydotool.service"]


# ── paths with spaces ────────────────────────────────────────────────────

@pytest.mark.parametrize("path", ["/usr/bin/voiceio", "/home/me/Voice Tools/bin/voiceio", '/a "b"/100%/$x/voiceio'])
def test_the_service_runs_from_any_folder(monkeypatch, tmp_path, path):
    unit = tmp_path / "voiceio.service"
    unit.write_text(service._service_unit(path))
    assert install_env._exec_start(unit) == path


def test_so_does_the_gnome_shortcut(monkeypatch, tmp_path):
    import shlex
    program = tmp_path / "Voice Tools" / "bin" / "voiceio"
    program.parent.mkdir(parents=True)
    program.touch()
    monkeypatch.setattr(hotkey.sys, "prefix", str(program.parent.parent))
    assert shlex.split(hotkey._toggle_command()) == [str(program), "toggle"]


# ── the microphone test ──────────────────────────────────────────────────

@pytest.mark.parametrize("answers, demos, chosen", [
    ([1], [False], 0),                  # go on with this one
    ([0, 0], [False, True], 0),         # try again: it works
    ([2, 0, 1], [False, False], 1),     # another one, and go on with that
])
def test_a_silent_microphone_does_not_send_you_through_every_model(monkeypatch, answers, demos, chosen):
    asked, shown = iter(answers), iter(demos)
    monkeypatch.setattr(ui, "_ask_choice", lambda *a, **k: next(asked))
    monkeypatch.setattr(ui, "_ask_yn", lambda *a, **k: True)
    assert ui._satisfaction_loop([("a",), ("b",), ("c",)], lambda i: next(shown)) == chosen


# ── the service ──────────────────────────────────────────────────────────

def test_a_refused_start_is_no_slow_start(monkeypatch, capsys):
    monkeypatch.setattr("voiceio.service.restart_service", lambda: False)
    monkeypatch.setattr(steps, "_wait_for_service_ready", lambda **k: pytest.fail("waited"))
    assert steps._start_service() is False
    assert "refused" in capsys.readouterr().out


@pytest.mark.parametrize("desktop, line", [
    ("Hyprland", "exec-once = voiceio service start"), ("sway", "exec voiceio service start"),
    ("i3", "exec voiceio service start"), ("LXDE", "voiceio service start"),
])
def test_a_desktop_that_starts_no_services_gets_the_line_to_add(monkeypatch, capsys, desktop, line):
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", desktop)
    monkeypatch.setattr(steps.shutil, "which", lambda n: f"/usr/bin/{n}")
    monkeypatch.setattr("voiceio.service.has_systemd", lambda: True)
    monkeypatch.setattr("voiceio.service.install_service", lambda: True)
    for at_login in (False, True):
        monkeypatch.setattr("voiceio.service.starts_at_login", lambda: at_login)
        state = steps.SetupState(checks=dict(_CHECKS))
        steps._install_autostart(state)
        steps._print_ready_panel("ctrl+alt+v", state.autostart, state.login_line)
        out = capsys.readouterr().out
        assert (line in out) is not at_login and ("automatically on login" in out) is at_login


def test_the_last_screen_names_commands_that_exist(monkeypatch, capsys):
    import re

    from voiceio import cli
    steps._print_ready_panel("ctrl+alt+v", True)
    text = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
    named = re.search(r"Other commands:(.*)", text)[1].split("·")
    assert len(named) == 3
    for command in named:
        words = command.split()
        assert words[0] == "voiceio"
        monkeypatch.setattr("sys.argv", [*words, "--help"])
        with pytest.raises(SystemExit) as done:
            cli.main()
        shown = capsys.readouterr().out
        assert done.value.code == 0 and all(w in shown for w in words[1:])


@pytest.mark.parametrize("enabled, can_type, code", [(True, "", 0), (False, "", 8), (True, "ibus: not running", 6)])
def test_scripted_setup_ends_with_what_is_true(cfg_paths, monkeypatch, capsys, enabled, can_type, code):  # noqa: F811
    from test_setup import _patch_noninteractive
    _patch_noninteractive(monkeypatch)
    monkeypatch.setattr(system, "typing_problem", lambda: can_type)
    monkeypatch.setattr("voiceio.service.has_systemd", lambda: True)
    monkeypatch.setattr("voiceio.service.install_service", lambda: enabled)
    monkeypatch.setattr("voiceio.service.restart_service", lambda: True)
    monkeypatch.setattr("voiceio.service.starts_at_login", lambda: False)
    assert noninteractive.run_setup_noninteractive({}) == code
    out = capsys.readouterr().out
    assert ("voiceio service start" in out) is (code == 0)


def test_doctor_writes_no_launcher_from_uvx(monkeypatch):
    import inspect
    source = inspect.getsource(doctor._cmd_doctor)
    assert source.index("running_ephemeral():\n            print(\"  Skipped the IBus") < source.index("install.ensure()")


@pytest.mark.parametrize("missing, cuda", [([], True), (["libcublas.so.12"], False), (None, False)])
def test_a_gpu_that_works_is_said_to(monkeypatch, missing, cuda):
    monkeypatch.setattr("voiceio.platform.missing_cuda_libs", lambda: missing)
    assert system._check_system()["cuda"] is cuda


from test_setup import cfg_paths  # noqa: E402, F401
