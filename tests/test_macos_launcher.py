"""voiceio.app: the launcher the macOS launchd agent runs voiceio from, so the
daemon has permissions of its own (voiceio/macos_launcher.py)."""
from __future__ import annotations

import json
import plistlib
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from voiceio import macos_launcher as ml
from voiceio import service
from voiceio.macos_launcher import LauncherStatus, Permission

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def app(monkeypatch, tmp_path):
    """voiceio.app under tmp, built from a copy of the launcher source."""
    source = tmp_path / "macos_launcher.c"
    source.write_bytes(ml.SOURCE.read_bytes())
    monkeypatch.setattr(ml, "SOURCE", source)
    monkeypatch.setattr(ml, "APP", tmp_path / "Applications" / "voiceio.app")
    return ml.APP


class _Toolchain:
    """xcode-select, xcrun clang, codesign and lsregister as they behave with
    the Command Line Tools installed. Records every command."""

    def __init__(self, tmp_path: Path, clang_rc: int = 0, tools: bool = True):
        self.devdir = tmp_path / "CommandLineTools"
        if tools:
            (self.devdir / "usr" / "bin").mkdir(parents=True)
            (self.devdir / "usr" / "bin" / "clang").write_text("")
        self.clang_rc = clang_rc
        self.calls: list[list[str]] = []

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        out, rc = "", 0
        if argv[0] == "xcode-select":
            out = f"{self.devdir}\n"
        elif argv[:2] == ["xcrun", "clang"]:
            rc = self.clang_rc
            if rc == 0:
                Path(argv[argv.index("-o") + 1]).write_bytes(b"\xcf\xfa\xed\xfe")
        elif Path(argv[0]).name not in ("codesign", "lsregister"):
            raise FileNotFoundError(argv[0])
        return subprocess.CompletedProcess(argv, rc, stdout=out, stderr="error: boom\n")

    def commands(self) -> list[str]:
        return [Path(c[0]).name if c[0] != "xcrun" else "clang" for c in self.calls]


def test_launcher_source_ships_as_package_data():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    globs = pyproject["tool"]["setuptools"]["package-data"]["voiceio.data"]
    assert ml.SOURCE.is_file() and any(ml.SOURCE.match(g) for g in globs)


def test_ensure_builds_signs_and_registers_the_app(app, monkeypatch, tmp_path):
    tools = _Toolchain(tmp_path)
    monkeypatch.setattr(ml.subprocess, "run", tools)

    exe = ml.ensure()
    assert exe == app / "Contents" / "MacOS" / "voiceio" and exe.is_file()
    assert tools.commands() == ["xcode-select", "clang", "codesign", "lsregister"]
    clang = tools.calls[1]
    assert clang[-1] == str(ml.SOURCE) and "-O2" in clang
    sign = tools.calls[2]
    assert sign[1:4] == ["--force", "--sign", "-"]     # ad hoc
    assert tools.calls[3][1:] == ["-f", str(app)]
    info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    assert info["CFBundleIdentifier"] == "org.voiceio.launcher"
    assert info["CFBundleExecutable"] == "voiceio"
    assert info["LSUIElement"] is True                  # no Dock icon
    assert info["NSMicrophoneUsageDescription"]
    assert not any(k.endswith("Version") and k != "CFBundleInfoDictionaryVersion"
                   for k in info)                       # no version that changes per release
    assert ml.is_current()
    # nothing left from the build next to the app
    assert [p.name for p in app.parent.iterdir()] == ["voiceio.app"]

    tools.calls.clear()
    assert ml.ensure() == exe and tools.calls == []     # current: no rebuild, grants kept


def test_a_changed_launcher_rebuilds_and_says_the_grants_reset(app, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ml.subprocess, "run", _Toolchain(tmp_path))
    ml.ensure()
    capsys.readouterr()
    ml.SOURCE.write_text(ml.SOURCE.read_text() + "\n/* changed */\n")
    assert not ml.is_current()

    assert ml.ensure() is not None and ml.is_current()
    assert "grant them again" in capsys.readouterr().err


def test_the_build_id_covers_the_source_and_the_info_plist(app, monkeypatch):
    before = ml.build_id()
    monkeypatch.setattr(ml, "_info", lambda build: {"CFBundleIdentifier": "x", "k": build})
    assert ml.build_id() != before


def test_without_the_command_line_tools_voiceio_stays_in_the_terminal(app, monkeypatch, tmp_path,
                                                                     capsys):
    plist = tmp_path / "org.voiceio.daemon.plist"
    monkeypatch.setattr(service, "_IS_MAC", True)
    monkeypatch.setattr(service, "LAUNCH_AGENT_PATH", plist)
    monkeypatch.setattr(service, "_find_voiceio_bin", lambda: "/opt/v/bin/voiceio")
    tools = _Toolchain(tmp_path, tools=False)
    monkeypatch.setattr(ml.subprocess, "run", tools)

    assert not service.install_service()
    assert not plist.exists() and not app.exists()
    assert tools.commands() == ["xcode-select"]         # never the clang shim's install dialog
    err = capsys.readouterr().err
    assert "xcode-select --install" in err and "voiceio run" in err


def test_xcode_select_without_a_developer_dir_means_no_compiler(monkeypatch):
    def unset(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 2, stdout="", stderr="unable to get active dir")
    monkeypatch.setattr(ml.subprocess, "run", unset)
    assert ml._compiler() is None


def test_a_failed_build_leaves_the_old_app_alone(app, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ml.subprocess, "run", _Toolchain(tmp_path))
    ml.ensure()
    old = (app / "Contents" / "Info.plist").read_bytes()
    ml.SOURCE.write_text("not C\n")
    monkeypatch.setattr(ml.subprocess, "run", _Toolchain(tmp_path / "t2", clang_rc=1))

    assert ml.ensure() is None
    assert "clang failed: error: boom" in capsys.readouterr().err
    assert (app / "Contents" / "Info.plist").read_bytes() == old
    assert [p.name for p in app.parent.iterdir()] == ["voiceio.app"]


# ── Permissions ──────────────────────────────────────────────────────────

def _answers(monkeypatch, stdout: str, stderr: str = "", rc: int = 0) -> list[list[str]]:
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, rc, stdout=stdout, stderr=stderr)
    monkeypatch.setattr(ml.subprocess, "run", run)
    return calls


@pytest.mark.parametrize("mic, granted", [(0, None), (1, False), (2, False), (3, True)])
def test_permissions_are_asked_through_the_app(app, monkeypatch, mic, granted):
    calls = _answers(monkeypatch, json.dumps(
        {"accessibility": True, "input_monitoring": False, "microphone": mic}) + "\n")
    assert ml.check_permissions() == [Permission("Accessibility", True),
                                      Permission("Input Monitoring", False),
                                      Permission("Microphone", granted)]
    # the app runs the check as its child, so macOS answers for the app
    argv = calls[0]
    assert argv[:3] == [str(ml.executable()), sys.executable, "-I"]
    assert "_print_preflight" in argv[-1]


def test_a_failed_permission_check_says_why(app, monkeypatch):
    _answers(monkeypatch, "", stderr="Traceback ...\nOSError: dlopen failed\n", rc=1)
    with pytest.raises(RuntimeError, match="dlopen failed"):
        ml.check_permissions()


def _agent(tmp_path, monkeypatch, program: list[str] | None) -> Path:
    plist = tmp_path / "org.voiceio.daemon.plist"
    monkeypatch.setattr(service, "LAUNCH_AGENT_PATH", plist)
    if program is not None:
        plist.write_bytes(plistlib.dumps({"ProgramArguments": program}))
    return plist


def test_status_needs_the_agent_and_a_current_app(app, monkeypatch, tmp_path):
    _agent(tmp_path, monkeypatch, None)
    assert ml.status() is None                          # no agent: the terminal's grants count

    _agent(tmp_path, monkeypatch, [str(ml.executable()), "/v/bin/voiceio", "run"])
    st = ml.status()
    assert st.rebuild and "missing or out of date" in st.problem and not st.ok

    monkeypatch.setattr(ml.subprocess, "run", _Toolchain(tmp_path))
    ml.ensure()
    _agent(tmp_path, monkeypatch, ["/v/bin/voiceio", "run"])   # written before voiceio.app
    st = ml.status()
    assert st.rebuild and "starts Python directly" in st.problem

    _agent(tmp_path, monkeypatch, [str(ml.executable()), "/v/bin/voiceio", "run"])
    perms = [Permission("Accessibility", True), Permission("Input Monitoring", True),
             Permission("Microphone", None)]
    monkeypatch.setattr(ml, "check_permissions", lambda: perms)
    st = ml.status()
    assert st.permissions == perms and st.ok            # the microphone is asked on first use


def test_missing_text_says_how_to_grant_each_permission(app):
    st = LauncherStatus(permissions=[Permission("Accessibility", False),
                                     Permission("Input Monitoring", True),
                                     Permission("Microphone", False)])
    text = ml.missing_text(st)
    assert "✗ Accessibility" in text and "Input Monitoring" not in text
    assert "open 'x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility'" in text
    assert f"click + and add {app}" in text
    assert "Privacy_Microphone" in text
    assert "older build" in text and "voiceio service restart" in text
    assert ml.missing_text(LauncherStatus(permissions=[Permission("Microphone", None)])) == ""
    assert ml.missing_text(None) == ""


def test_the_panes_are_the_privacy_settings_urls():
    assert ml.PANES == {
        "Accessibility":
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
        "Input Monitoring":
            "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
        "Microphone":
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
    }


# ── doctor ───────────────────────────────────────────────────────────────

def _report(macos_app):
    from voiceio import health
    from voiceio.platform import Platform
    rep = health.HealthReport(platform=Platform(os="darwin", display_server="quartz",
                                                desktop="macos"))
    rep.hotkey_backends = [health.BackendStatus("pynput", ok=True)]
    rep.typer_backends = [health.BackendStatus("pynput", ok=True)]
    rep.audio_ok = True
    rep.macos_app = macos_app
    return rep


def test_doctor_reports_each_permission_of_the_app(app):
    from voiceio.health import format_report
    rep = _report(LauncherStatus(permissions=[Permission("Accessibility", True),
                                              Permission("Input Monitoring", False),
                                              Permission("Microphone", None)]))
    out = format_report(rep)
    assert "macOS permissions (voiceio.app" in out
    assert "Input Monitoring" in out and "not granted" in out
    assert "Privacy_ListenEvent" in out and "Privacy_Accessibility" not in out
    assert "not asked yet" in out and "choose Allow" in out
    assert not rep.all_ok

    rep.macos_app = LauncherStatus(permissions=[Permission("Accessibility", True),
                                                Permission("Input Monitoring", True),
                                                Permission("Microphone", None)])
    assert rep.all_ok and "older build" not in format_report(rep)

    rep.macos_app = LauncherStatus(problem="voiceio.app is missing or out of date", rebuild=True)
    out = format_report(rep)
    assert "missing or out of date" in out and "voiceio service install" in out
    assert not rep.all_ok


def test_doctor_checks_the_app_only_on_macos(monkeypatch):
    from voiceio import health
    from voiceio.platform import Platform
    asked = []
    monkeypatch.setattr(ml, "status", lambda: asked.append(1))
    health.check_health(Platform(os="linux", display_server="x11", desktop="gnome"))
    assert asked == []


def test_doctor_fix_opens_the_pane_of_the_first_missing_permission(monkeypatch, capsys):
    from voiceio.cli import doctor
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **k: calls.append(argv))
    monkeypatch.setattr(service, "install_service", lambda: pytest.fail("rebuilt"))
    st = LauncherStatus(permissions=[Permission("Accessibility", True),
                                     Permission("Input Monitoring", False),
                                     Permission("Microphone", False)])
    assert not doctor._fix_macos_app(st)                # only the user can grant it
    assert calls == [[str(ml.executable()), sys.executable, "-I", "-c", ml._REQUEST],
                     ["open", ml.PANES["Input Monitoring"]]]
    assert "turn voiceio on" in capsys.readouterr().out


def test_doctor_fix_rebuilds_an_outdated_app(monkeypatch):
    from voiceio.cli import doctor
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("ran a command"))
    built = []
    monkeypatch.setattr(service, "install_service", lambda: built.append(1) or True)
    assert doctor._fix_macos_app(LauncherStatus(problem="x", rebuild=True))
    assert built == [1]


@pytest.mark.parametrize("st", [
    None, LauncherStatus(problem="not built", rebuild=True),
    LauncherStatus(permissions=[Permission("Accessibility", True), Permission("Input Monitoring", True),
                                Permission("Microphone", False)])])
def test_macos_is_not_made_to_ask_without_need(monkeypatch, st):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("ran a command"))
    ml.ask_permissions(st)


def test_a_mac_that_cannot_be_made_to_ask_is_no_error(monkeypatch):
    def slow(argv, **k):
        raise subprocess.TimeoutExpired(argv, 30)
    monkeypatch.setattr(subprocess, "run", slow)
    ml.ask_permissions(LauncherStatus(permissions=[Permission("Accessibility", False)]))


# ── voiceio service install / uninstall ──────────────────────────────────

def test_service_install_lists_what_the_app_still_needs(monkeypatch, tmp_path, capsys):
    import argparse

    from voiceio.cli import servicecmd
    monkeypatch.setattr(service, "_IS_MAC", True)
    monkeypatch.setattr(service, "install_service", lambda: True)
    monkeypatch.setattr(ml, "status", lambda: LauncherStatus(
        permissions=[Permission("Accessibility", False), Permission("Input Monitoring", True),
                     Permission("Microphone", None)]))
    asked = []
    monkeypatch.setattr(ml, "ask_permissions", asked.append)
    servicecmd._cmd_service(argparse.Namespace(action="install", now=False))
    out = capsys.readouterr().out
    assert len(asked) == 1
    assert "✗ Accessibility" in out and "Privacy_Accessibility" in out
    assert "voiceio service restart" in out and "Start now" not in out


def test_uninstall_removes_the_app_once_the_agent_is_gone(app, monkeypatch, tmp_path, capsys):
    from voiceio import config
    from voiceio.cli import uninstall
    monkeypatch.setattr(config, "PID_PATH", tmp_path / "voiceio.pid")
    monkeypatch.setattr(service, "LAUNCH_AGENT_PATH", tmp_path / "org.voiceio.daemon.plist")
    (app / "Contents" / "MacOS").mkdir(parents=True)
    monkeypatch.setattr("builtins.input", lambda prompt="": "y" if "Continue" in prompt else "n")
    uninstall._cmd_uninstall()
    assert not app.exists() and f"  - {app}\n" in capsys.readouterr().out
