import sys
from pathlib import Path

import pytest

from voiceio import service


def test_install_symlinks_relinks_and_drops_legacy(monkeypatch, tmp_path):
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    for name in service.SCRIPT_NAMES:
        (venv_bin / name).write_text("#!/bin/sh\n")
    old = tmp_path / "old"
    old.mkdir()
    local_bin = tmp_path / "local-bin"
    local_bin.mkdir()
    (local_bin / "voiceio").symlink_to(old / "voiceio")        # stale install
    (local_bin / "voiceio-doctor").symlink_to(old / "voiceio-doctor")
    monkeypatch.setattr(service, "LOCAL_BIN", local_bin)
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setattr(service, "_is_pipx_install", lambda: False)
    monkeypatch.setattr(service, "_local_bin_on_path", lambda: True)

    assert service.install_symlinks() == service.SCRIPT_NAMES
    assert Path(local_bin / "voiceio").resolve() == (venv_bin / "voiceio").resolve()
    assert not (local_bin / "voiceio-doctor").is_symlink()


_MINE = "alias ll='ls -l'\nexport EDITOR=vim"      # no newline at the end
_UV = '\n. "$HOME/.local/bin/env"\n'


@pytest.mark.parametrize("shell", ["/bin/bash", "/bin/zsh", "/usr/bin/fish", ""])
@pytest.mark.parametrize("files", [
    {},
    {".bashrc": _MINE, ".zshrc": _MINE},
    {".bashrc": _MINE, ".zshrc": _MINE, ".profile": _MINE + _UV},   # stock Ubuntu names it there
    {".bashrc": _MINE + _UV, ".zshrc": _MINE + _UV, ".profile": _MINE + _UV},   # after uv's installer
    {".profile": _MINE + _UV},
    {".profile": _MINE},
    {".zshrc": _MINE + _UV, ".bashrc": _MINE},
    {".zshrc": _MINE + "\n# ~/.local/bin was here\n", ".bashrc": _MINE + "\n  # .local/bin\n"},
])
def test_the_path_step_never_loses_a_line_of_the_users_shell_files(monkeypatch, tmp_path, shell, files):
    """Up to 1.35.0 the second call (setup makes two), or the first after uv's
    installer, replaced .bashrc or .zshrc by the one PATH line."""
    venv_bin, home = tmp_path / "venv" / "bin", tmp_path / "home"
    for folder in (venv_bin, home):
        folder.mkdir(parents=True)
    for name in service.SCRIPT_NAMES:
        (venv_bin / name).write_text("#!/bin/sh\n")
    for name, text in files.items():
        (home / name).write_bytes(text.encode() + b"# caf\xe9\n")   # Latin-1, not UTF-8
    monkeypatch.setattr(service, "LOCAL_BIN", home / ".local" / "bin")
    monkeypatch.setattr(service, "_PATH_HINT_ADDED", False)
    monkeypatch.setattr(service.Path, "home", lambda: home)
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setattr(service, "_is_pipx_install", lambda: False)
    monkeypatch.setenv("SHELL", shell)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    def replaced(*_a, **_k):
        raise AssertionError("a user's shell file may only be appended to")
    monkeypatch.setattr(service.Path, "write_text", replaced)
    monkeypatch.setattr(service.Path, "write_bytes", replaced)

    seen = []
    for _ in range(2):
        service.install_symlinks()
        seen.append({p.name: p.read_bytes() for p in home.iterdir() if p.is_file()})
    now = seen[0]
    assert seen[1] == now                       # the second call adds nothing
    for name, text in files.items():
        assert now[name].startswith(text.encode() + b"# caf\xe9\n")
    own = {"/bin/bash": ".bashrc", "/bin/zsh": ".zshrc"}.get(shell)
    read = [own] if own else list(files) or [".zshrc"]
    for name in read:                           # and the shell finds voiceio
        lines = [x for x in now[name].splitlines() if not x.lstrip().startswith(b"#")]
        assert sum(b".local/bin" in x for x in lines) == 1
    assert service.path_hint_needed()


def test_packaged_install_links_nothing_and_serves_its_own_bin(monkeypatch, tmp_path):
    prefix = tmp_path / "usr-lib-voiceio"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "voiceio").write_text("#!/bin/sh\n")
    (prefix / service.PACKAGED_MARKER).write_text("deb\n")
    local_bin = tmp_path / "local-bin"
    monkeypatch.setattr(service, "LOCAL_BIN", local_bin)
    monkeypatch.setattr(sys, "prefix", str(prefix))

    assert service.packaged_by() == "deb"
    assert service.package_remove_cmd() == "sudo apt remove voiceio"
    service.install_symlinks()
    assert not local_bin.exists()
    # The unit's ExecStart is the package's own path, stable across upgrades.
    assert service._find_voiceio_bin() == str((prefix / "bin" / "voiceio").resolve())


def test_rpm_install_names_dnf_remove(monkeypatch, tmp_path):
    prefix = tmp_path / "usr-lib-voiceio"
    prefix.mkdir()
    (prefix / service.PACKAGED_MARKER).write_text("rpm\n")
    monkeypatch.setattr(sys, "prefix", str(prefix))
    assert service.packaged_by() == "rpm"
    monkeypatch.setattr(service.shutil, "which", lambda n: "/usr/bin/dnf" if n == "dnf" else None)
    assert service.package_remove_cmd() == "sudo dnf remove voiceio"
    # openSUSE: the same .rpm, but zypper and no dnf.
    monkeypatch.setattr(service.shutil, "which", lambda n: "/usr/bin/zypper" if n == "zypper" else None)
    assert service.package_remove_cmd() == "sudo zypper remove voiceio"


def test_unpackaged_install_has_no_package(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    assert service.packaged_by() is None and service.package_remove_cmd() is None


def test_learn_timer_runs_maintain_at_idle_priority(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(service, "has_systemd", lambda: True)
    monkeypatch.setattr(service, "_systemctl", lambda *a: calls.append(a) or True)
    monkeypatch.setattr(service, "_find_voiceio_bin", lambda: "/opt/v/bin/voiceio")
    monkeypatch.setattr(service, "SERVICE_DIR", tmp_path)
    monkeypatch.setattr(service, "LEARN_SERVICE_PATH", tmp_path / service.LEARN_SERVICE_NAME)
    monkeypatch.setattr(service, "LEARN_TIMER_PATH", tmp_path / service.LEARN_TIMER_NAME)

    assert service.install_learn_timer()
    unit = service.LEARN_SERVICE_PATH.read_text()
    assert "ExecStart=/opt/v/bin/voiceio learn maintain --when-idle" in unit
    assert "CPUWeight=idle" in unit and "VOICEIO_IDLE_SCOPE=1" in unit
    # Defence in depth behind the presence watch: idle CPU class inside the
    # cgroup too, idle disk, a memory ceiling, first in line for the OOM killer.
    for line in ("CPUSchedulingPolicy=idle", "Nice=19", "IOSchedulingClass=idle", "IOWeight=1",
                 "MemoryHigh=25%", "OOMScoreAdjust=500"):
        assert f"\n{line}\n" in unit, line
    timer = service.LEARN_TIMER_PATH.read_text()
    assert "Persistent=true" in timer and "OnCalendar=Sun *-*-* 03:30" in timer
    assert ("enable", "--now", service.LEARN_TIMER_NAME) in calls

    service.uninstall_learn_timer()
    assert not service.LEARN_TIMER_PATH.exists() and not service.LEARN_SERVICE_PATH.exists()


def test_daemon_publishes_state_and_restart_waits_for_idle(monkeypatch):
    import threading

    from voiceio import config, pidlock
    from voiceio.app import VoiceIO, _State
    from voiceio.cli.servicecmd import wait_until_idle

    vio = VoiceIO.__new__(VoiceIO)
    vio._state = _State.RECORDING                      # not the lock holder:
    assert not config.STATE_PATH.exists()              # says nothing
    vio._publishes_state = True
    vio._state = _State.RECORDING
    assert config.STATE_PATH.read_text() == "recording"

    monkeypatch.setattr(pidlock, "daemon_alive", lambda path: False)
    assert wait_until_idle(timeout=5)                  # dead daemon: stale file, no wait
    monkeypatch.setattr(pidlock, "daemon_alive", lambda path: True)
    threading.Timer(0.06, lambda: setattr(vio, "_state", _State.IDLE)).start()
    assert wait_until_idle(timeout=5, poll=0.01)       # waited for the dictation
    vio._state = _State.FINALIZING                     # a hung finalize: short budget
    assert not wait_until_idle(timeout=60, poll=0.01, finalizing_timeout=0.06)


def test_restart_after_a_long_recording_still_waits_for_its_finalize(monkeypatch):
    """The finalize budget counts from when finalizing starts: a recording
    longer than it must not make the restart skip the finalize (11-02)."""
    import threading

    from voiceio import config, pidlock
    from voiceio.app import VoiceIO, _State
    from voiceio.cli.servicecmd import wait_until_idle

    vio = VoiceIO.__new__(VoiceIO)
    vio._publishes_state = True
    vio._state = _State.RECORDING
    monkeypatch.setattr(pidlock, "daemon_alive", lambda path: True)

    def enter_finalizing():
        vio._state = _State.FINALIZING
        threading.Timer(0.05, lambda: setattr(vio, "_state", _State.IDLE)).start()

    threading.Timer(1.1, enter_finalizing).start()
    assert wait_until_idle(timeout=5, poll=0.01, finalizing_timeout=1)
    assert config.STATE_PATH.read_text() == "idle"


def test_daemon_alive_probes_the_pid_lock(tmp_path):
    import fcntl

    from voiceio.pidlock import daemon_alive
    path = tmp_path / "voiceio.pid"
    assert not daemon_alive(path)
    with open(path, "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert daemon_alive(path)
    assert not daemon_alive(path)


def test_learn_timer_auto_promote_is_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "has_systemd", lambda: True)
    monkeypatch.setattr(service, "_systemctl", lambda *a: True)
    monkeypatch.setattr(service, "_find_voiceio_bin", lambda: "voiceio")
    monkeypatch.setattr(service, "LEARN_SERVICE_PATH", tmp_path / "s.service")
    monkeypatch.setattr(service, "LEARN_TIMER_PATH", tmp_path / "s.timer")
    service.install_learn_timer()
    assert not service.learn_timer_auto_promotes()
    service.install_learn_timer(auto_promote=True)
    assert "learn maintain --when-idle --auto-promote" in service.LEARN_SERVICE_PATH.read_text()
    assert service.learn_timer_auto_promotes()


def test_learn_schedule_comes_from_config(monkeypatch, tmp_path):
    import pytest

    from voiceio import config
    monkeypatch.setattr(service, "has_systemd", lambda: True)
    monkeypatch.setattr(service, "_systemctl", lambda *a: True)
    monkeypatch.setattr(service, "_find_voiceio_bin", lambda: "voiceio")
    monkeypatch.setattr(service, "LEARN_SERVICE_PATH", tmp_path / "s.service")
    monkeypatch.setattr(service, "LEARN_TIMER_PATH", tmp_path / "s.timer")
    service.install_learn_timer()
    assert "OnCalendar=Sun *-*-* 03:30" in service.LEARN_TIMER_PATH.read_text()   # weekly by default

    config.set_value("learn", "at", "2:05")
    config.set_value("learn", "every", "week")
    service.install_learn_timer()
    assert "OnCalendar=Sun *-*-* 02:05" in service.LEARN_TIMER_PATH.read_text()
    assert service.learn_schedule_summary() == "weekly on Sunday at 2:05"

    for at, every in (("25:00", "day"), ("3pm", "day"), ("03:30", "month")):
        with pytest.raises(ValueError):
            service.learn_calendar(at, every)


def test_reinstalling_the_service_refreshes_learning_units_that_are_on(monkeypatch, tmp_path):
    """An upgrade must not leave last version's learning unit running."""
    monkeypatch.setattr(service, "has_systemd", lambda: True)
    monkeypatch.setattr(service, "_systemctl", lambda *a: True)
    monkeypatch.setattr(service, "_find_voiceio_bin", lambda: "voiceio")
    monkeypatch.setattr(service, "LEARN_SERVICE_PATH", tmp_path / "s.service")
    monkeypatch.setattr(service, "LEARN_TIMER_PATH", tmp_path / "s.timer")
    assert not service.refresh_learn_timer()               # off: stays off
    assert not service.LEARN_SERVICE_PATH.exists()

    service.LEARN_TIMER_PATH.write_text("old")
    service.LEARN_SERVICE_PATH.write_text("ExecStart=voiceio learn maintain --auto-promote\n")
    assert service.refresh_learn_timer()
    unit = service.LEARN_SERVICE_PATH.read_text()
    assert "MemoryHigh=" in unit and "--when-idle --auto-promote" in unit

    calls = []
    monkeypatch.setattr(service, "SERVICE_DIR", tmp_path)
    monkeypatch.setattr(service, "SERVICE_PATH", tmp_path / service.SERVICE_NAME)
    monkeypatch.setattr(service, "install_symlinks", lambda: [])
    monkeypatch.setattr(service, "uninstall_correct_timer", lambda: None)
    monkeypatch.setattr(service, "refresh_learn_timer", lambda: calls.append("refresh"))
    monkeypatch.setattr(service.subprocess, "run", lambda *a, **k: None)
    assert service.install_service() and calls == ["refresh"]


def test_slow_daemon_reload_still_enables_the_service(tmp_path, monkeypatch):
    # Mint report: daemon-reload hit its 5s timeout and setup never ran enable.
    import subprocess
    from voiceio import service
    monkeypatch.setattr(service, "has_systemd", lambda: True)
    monkeypatch.setattr(service, "_find_voiceio_bin", lambda: "voiceio")
    monkeypatch.setattr(service, "SERVICE_DIR", tmp_path)
    monkeypatch.setattr(service, "SERVICE_PATH", tmp_path / service.SERVICE_NAME)
    for name in ("install_symlinks", "uninstall_correct_timer", "refresh_learn_timer"):
        monkeypatch.setattr(service, name, lambda: None)
    ran = []

    def run(cmd, **kw):
        ran.append(cmd[2])
        assert kw["timeout"] == service.SYSTEMCTL_TIMEOUT
        if cmd[2] == "daemon-reload":
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        return subprocess.CompletedProcess(cmd, 1 if cmd[2] == enable_fails else 0)
    monkeypatch.setattr(service.subprocess, "run", run)
    enable_fails = None
    assert service.install_service()
    assert ran == ["daemon-reload", "disable", "enable"]
    enable_fails = "enable"
    assert not service.install_service()


def test_a_daemon_that_wedges_at_every_start_stops_being_restarted():
    """audio_devices.restart_daemon exits nonzero; Restart=on-failure starts
    it again, at most 5 times in 5 minutes (StartLimit* belong in [Unit])."""
    unit = service._service_unit("/opt/v/bin/voiceio")
    head, body = unit.split("[Service]")
    assert "StartLimitIntervalSec=300\n" in head and "StartLimitBurst=5\n" in head
    assert "Restart=on-failure\n" in body and "StartLimit" not in body


def test_the_user_is_told_when_systemd_gives_up(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "_IS_MAC", False)
    monkeypatch.setattr(service, "has_systemd", lambda: True)
    monkeypatch.setattr(service, "_systemctl", lambda *a: True)
    monkeypatch.setattr(service.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(service, "_find_voiceio_bin", lambda: "/opt/v/bin/voiceio")
    for name in ("uninstall_correct_timer", "refresh_learn_timer", "install_symlinks"):
        monkeypatch.setattr(service, name, lambda: None)
    monkeypatch.setattr(service, "SERVICE_DIR", tmp_path)
    monkeypatch.setattr(service, "SERVICE_PATH", tmp_path / service.SERVICE_NAME)
    assert service.install_service()
    head = service.SERVICE_PATH.read_text().partition("[Service]")[0]
    assert f"\nOnFailure={service.FAILED_SERVICE_NAME}\n" in head
    told = tmp_path / service.FAILED_SERVICE_NAME
    assert "notify-send" in told.read_text() and "voiceio service restart" in told.read_text()
    service.uninstall_service()
    assert not told.exists() and not service.SERVICE_PATH.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="a shell script")
@pytest.mark.parametrize("failed", [True, False])
def test_a_failure_systemd_restarts_from_is_not_told(tmp_path, failed):
    """OnFailure starts the unit after every failure, not only the last."""
    import shlex
    import subprocess
    for name, rc in (("sleep", 0), ("systemctl", 0 if failed else 1), ("notify-send", 0)):
        tool = tmp_path / name
        tool.write_text(f'#!/bin/sh\necho "{name} $*" >> {tmp_path}/ran\nexit {rc}\n')
        tool.chmod(0o755)
    (line,) = (ln for ln in service._FAILED_UNIT.splitlines() if ln.startswith("ExecStart=-"))
    subprocess.run(shlex.split(line.removeprefix("ExecStart=-")), env={"PATH": str(tmp_path)})
    ran = (tmp_path / "ran").read_text().splitlines()
    assert ran[:2] == ["sleep 8", f"systemctl --user is-failed --quiet {service.SERVICE_NAME}"]
    assert ("voiceio service restart" in ran[-1]) is failed and len(ran) == 2 + failed


@pytest.mark.parametrize("told", [True, False])
def test_start_and_restart_clear_a_start_limit_hit(monkeypatch, told):
    """And only a session that told systemd nothing has its variables taken
    from this terminal: an old one has old ones."""
    import subprocess
    ran = []
    monkeypatch.setenv("DISPLAY", ":0")

    def run(cmd, **kw):
        if cmd[2] != "is-active":
            ran.append(cmd[2])
        return subprocess.CompletedProcess(cmd, 0 if told or cmd[2] != "is-active" else 3)
    monkeypatch.setattr(service.subprocess, "run", run)
    assert service.start_service() and service.restart_service()
    assert ran == ["reset-failed", *([] if told else ["import-environment"]), "start", "reset-failed", "restart"]


# ── macOS: launchd agent ─────────────────────────────────────────────────

LAUNCHER = "/Users/u/Applications/voiceio.app/Contents/MacOS/voiceio"


def _mac(monkeypatch, tmp_path):
    """macOS with the agent's plist in tmp and voiceio.app already built
    (with every permission); returns the plist path."""
    from voiceio import macos_launcher
    plist = tmp_path / "LaunchAgents" / f"{service.LAUNCH_AGENT_LABEL}.plist"
    monkeypatch.setattr(service, "_IS_MAC", True)
    monkeypatch.setattr(service, "LAUNCH_AGENT_PATH", plist)
    monkeypatch.setattr(service, "_find_voiceio_bin", lambda: "/opt/v/bin/voiceio")
    monkeypatch.setattr(service, "install_symlinks", lambda: [])
    monkeypatch.setattr(macos_launcher, "ensure", lambda: Path(LAUNCHER))
    monkeypatch.setattr(macos_launcher, "status", lambda: None)
    return plist


class _FakeLaunchd:
    """launchctl over one agent: bootstrap loads it (RunAtLoad starts it),
    bootout unloads it, print shows it. Records every launchctl command;
    any other command but `pgrep -P` is missing (and recorded in `other`).
    `procs`: the agent's process (print shows its pid) and its children."""

    def __init__(self, loaded=False, stopping_prints=0, procs=()):
        self.loaded, self.stopping_prints = loaded, stopping_prints
        self.procs = list(procs)
        self.calls, self.other = [], []

    def __call__(self, argv, **kwargs):
        import subprocess
        if argv[:2] == ["pgrep", "-P"] and self.procs and argv[2] == str(self.procs[0]):
            self.calls.append(argv)
            return subprocess.CompletedProcess(
                argv, 0, stdout="".join(f"{p}\n" for p in self.procs[1:]))
        if argv[0] != "launchctl":
            self.other.append(argv[0])
            raise FileNotFoundError(argv[0])
        self.calls.append(argv[1:])
        cmd, rc, out = argv[1], 0, ""
        if cmd == "bootstrap":
            rc = 5 if self.loaded else 0
            self.loaded = True
        elif cmd == "bootout":
            if self.stopping_prints:   # still stopping: unloads a little later
                rc = 36
            else:
                self.loaded = False
        elif cmd == "print":
            if self.stopping_prints:
                self.stopping_prints -= 1
                self.loaded = self.stopping_prints > 0
            if self.loaded:
                pid = f"\tpid = {self.procs[0]}\n" if self.procs else ""
                out = (f"gui/501/{service.LAUNCH_AGENT_LABEL} = {{\n\tactive count = 1\n"
                       f"\tstate = running\n{pid}\n\tendpoints = {{\n\t\tstate = active\n"
                       "\t}\n}\n")
            else:
                rc = 113
        elif cmd == "kickstart":
            rc = 0 if self.loaded else 113
        return subprocess.CompletedProcess(argv, rc, stdout=out if kwargs.get("text") else b"")


def test_launch_agent_runs_the_unit_command_and_restarts_after_a_crash(monkeypatch, tmp_path):
    import plistlib

    from voiceio import config
    plist = _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(service.subprocess, "run", lambda *a, **k: pytest.fail("ran a command"))

    assert service.install_service()
    agent = plistlib.loads(plist.read_bytes())
    assert agent["Label"] == service.LAUNCH_AGENT_LABEL
    # what the systemd unit runs, as a child of voiceio.app (its permissions)
    assert agent["ProgramArguments"] == [LAUNCHER, "/opt/v/bin/voiceio", "run"]
    assert "ExecStart=/opt/v/bin/voiceio run\n" in service._service_unit("/opt/v/bin/voiceio")
    assert agent["RunAtLoad"] is True
    # a signal restarts it; exit code 1 (no permission, bad config) must not loop
    assert agent["KeepAlive"] == {"Crashed": True}
    assert agent["ThrottleInterval"] == 3                          # RestartSec=3
    assert agent["ProcessType"] == "Interactive"                   # CPUWeight=400
    assert agent["EnvironmentVariables"] == {"PYTHONUNBUFFERED": "1"}
    log = config.LOG_DIR / "launchd.log"
    assert agent["StandardOutPath"] == agent["StandardErrorPath"] == str(log)
    assert config.LOG_DIR.is_dir()      # launchd won't create it
    assert service.is_installed() and service.service_file() == plist


def test_launch_agent_refuses_an_ephemeral_install(monkeypatch, tmp_path):
    plist = _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(service, "_refuse_ephemeral", lambda bin_path: True)
    assert not service.install_service()
    assert not plist.exists() and not service.is_installed()


def test_launch_agent_state_comes_from_launchctl_print(monkeypatch, tmp_path):
    import os
    _mac(monkeypatch, tmp_path)
    launchd = _FakeLaunchd()
    monkeypatch.setattr(service.subprocess, "run", launchd)

    assert service._launch_agent_state() is None and not service.is_running()
    launchd.loaded = True
    assert service._launch_agent_state() == "running" and service.is_running()
    assert launchd.calls[-1] == ["print", f"gui/{os.getuid()}/{service.LAUNCH_AGENT_LABEL}"]

    def not_running(argv, **kwargs):
        import subprocess
        return subprocess.CompletedProcess(argv, 0, stdout="x = {\n\tstate = not running\n}\n")
    monkeypatch.setattr(service.subprocess, "run", not_running)
    assert service._launch_agent_state() == "not running" and not service.is_running()


def test_launch_agent_start_stop_restart_uninstall(monkeypatch, tmp_path):
    import os
    plist = _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    launchd = _FakeLaunchd()
    monkeypatch.setattr(service.subprocess, "run", launchd)
    domain = f"gui/{os.getuid()}"
    target = f"{domain}/{service.LAUNCH_AGENT_LABEL}"
    assert service.install_service()

    assert service.start_service() and launchd.loaded
    assert launchd.calls == [["bootstrap", domain, str(plist)]]
    launchd.calls.clear()
    assert service.start_service()                  # already loaded: kickstart
    assert launchd.calls == [["bootstrap", domain, str(plist)], ["kickstart", target]]

    launchd.calls.clear()
    assert service.restart_service() and launchd.loaded
    # reloaded from the plist, so a rewritten one takes effect
    assert launchd.calls == [["print", target], ["bootout", target], ["print", target],
                             ["bootstrap", domain, str(plist)]]

    launchd.calls.clear()
    launchd.stopping_prints = 3       # bootout returns before the daemon is gone
    assert service.stop_service() and not launchd.loaded
    assert launchd.calls[:2] == [["print", target], ["bootout", target]]
    assert [c[0] for c in launchd.calls[2:]] == ["print"] * 2

    launchd.loaded = True
    assert service.uninstall_service()
    assert not launchd.loaded and not plist.exists() and not service.is_installed()


def _print_times_out(launchd):
    """launchctl as `launchd` does it, except `print` never answers."""
    import subprocess

    def run(argv, **kwargs):
        if argv[1] == "print":
            launchd.calls.append(argv[1:])
            raise subprocess.TimeoutExpired(argv, 3)
        return launchd(argv, **kwargs)
    return run


def test_stop_is_not_confirmed_while_the_status_query_fails(monkeypatch, tmp_path):
    _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    ticks = iter(range(0, 1000, 10))
    monkeypatch.setattr(service.time, "monotonic", lambda: next(ticks))
    launchd = _FakeLaunchd(loaded=True, stopping_prints=100)   # bootout fails, stays loaded
    monkeypatch.setattr(service.subprocess, "run", _print_times_out(launchd))

    assert service._launch_agent_state() == service._STATE_UNKNOWN
    assert not service.stop_service() and launchd.loaded


def test_stop_retries_a_failed_status_query_until_the_agent_is_gone(monkeypatch, tmp_path):
    import subprocess
    _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    launchd = _FakeLaunchd(loaded=True)
    timeouts = iter([True, True, False])

    def run(argv, **kwargs):
        if argv[1] == "print" and next(timeouts, False):
            raise subprocess.TimeoutExpired(argv, 3)
        return launchd(argv, **kwargs)
    monkeypatch.setattr(service.subprocess, "run", run)

    assert service.stop_service() and not launchd.loaded


def test_stop_succeeds_when_the_agent_is_already_absent(monkeypatch, tmp_path):
    _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    monkeypatch.setattr(service.subprocess, "run", _FakeLaunchd(loaded=False))
    assert service.stop_service()


def test_uninstall_keeps_the_plist_while_the_agent_stays_loaded(monkeypatch, tmp_path, capsys):
    import argparse
    from voiceio.cli import servicecmd
    plist = _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    ticks = iter(range(0, 1000, 10))
    monkeypatch.setattr(service.time, "monotonic", lambda: next(ticks))
    launchd = _FakeLaunchd(loaded=True, stopping_prints=100)
    monkeypatch.setattr(service.subprocess, "run", launchd)
    plist.parent.mkdir(parents=True)
    plist.write_bytes(b"")

    assert not service.uninstall_service()
    assert plist.exists() and launchd.loaded

    ticks = iter(range(0, 1000, 10))
    with pytest.raises(SystemExit) as e:
        servicecmd._cmd_service(argparse.Namespace(action="uninstall", now=True))
    assert e.value.code == 1 and plist.exists()
    assert "Service disabled and removed" not in capsys.readouterr().out


def test_uninstall_command_does_not_list_an_agent_that_stays_loaded(monkeypatch, tmp_path, capsys):
    from voiceio import config
    from voiceio.cli import uninstall
    plist = _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "PID_PATH", tmp_path / "voiceio.pid")
    plist.parent.mkdir(parents=True)
    plist.write_bytes(b"")
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    ticks = iter(range(0, 1000, 10))
    monkeypatch.setattr(service.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(service.subprocess, "run", _FakeLaunchd(loaded=True, stopping_prints=100))
    monkeypatch.setattr("builtins.input", lambda prompt="": "y" if "Continue" in prompt else "n")
    uninstall._cmd_uninstall()
    out = capsys.readouterr().out
    assert plist.exists() and "Could not unload" in out and f"  - {plist}\n" not in out


def test_restart_when_idle_restarts_the_launch_agent(monkeypatch, tmp_path):
    from voiceio.cli import servicecmd
    _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    monkeypatch.setattr(servicecmd, "wait_until_idle", lambda: True)
    launchd = _FakeLaunchd(loaded=True)
    monkeypatch.setattr(service.subprocess, "run", launchd)
    assert service.restart_when_idle()
    assert [c[0] for c in launchd.calls] == ["print", "bootout", "print", "bootstrap"]


def test_restart_waits_for_the_launcher_and_its_child_to_exit(monkeypatch, tmp_path):
    """12-03: launchd dropped the agent while voiceio.app's child still shut
    down (10 s); the restart bootstrapped at once, the new daemon found the PID
    lock held and quit, and no daemon was left."""
    _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    launchd = _FakeLaunchd(loaded=True, procs=[4242, 4243])   # launcher, voiceio
    monkeypatch.setattr(service.subprocess, "run", launchd)
    survives = {4242: 3, 4243: 2}       # polls each one outlives the agent

    def alive(pid: int) -> bool:
        survives[pid] -= 1
        launchd.calls.append(["alive", pid, survives[pid] >= 0])
        return survives[pid] >= 0
    monkeypatch.setattr(service, "_alive", alive)

    assert service.restart_service()
    names = [c[0] for c in launchd.calls]
    assert names[:3] == ["print", "pgrep", "bootout"]   # pids taken before the SIGTERM
    boot = names.index("bootstrap")
    polls = [c for c in launchd.calls[:boot] if c[0] == "alive"]
    assert polls[-2:] == [["alive", 4242, False], ["alive", 4243, False]]
    assert "alive" not in names[boot:]


def test_restart_fails_while_the_old_daemon_never_exits(monkeypatch, tmp_path):
    _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    ticks = iter(range(0, 1000, 5))
    monkeypatch.setattr(service.time, "monotonic", lambda: next(ticks))
    launchd = _FakeLaunchd(loaded=True, procs=[4242, 4243])
    monkeypatch.setattr(service.subprocess, "run", launchd)
    monkeypatch.setattr(service, "_alive", lambda pid: True)
    assert not service.restart_service()                 # "Failed to restart"
    assert "bootstrap" not in [c[0] for c in launchd.calls]


def test_a_stopping_daemon_is_not_waited_on_as_busy(monkeypatch):
    from voiceio import config, pidlock
    from voiceio.cli.servicecmd import wait_until_idle
    monkeypatch.setattr(pidlock, "daemon_alive", lambda path: True)
    config.STATE_PATH.write_text(config.STATE_STOPPING)
    assert wait_until_idle(timeout=60, poll=60)


def test_service_cli_reports_the_launch_agent(monkeypatch, tmp_path, capsys):
    import argparse
    from voiceio.cli import servicecmd
    plist = _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    launchd = _FakeLaunchd()
    monkeypatch.setattr(service.subprocess, "run", launchd)
    monkeypatch.setattr(servicecmd, "wait_until_started", lambda: launchd.loaded)

    def cli(action: str) -> str:
        try:
            servicecmd._cmd_service(argparse.Namespace(action=action, now=True))
        except SystemExit as e:
            assert e.code == 0, capsys.readouterr()
        return capsys.readouterr().out

    assert cli("install") == ("Service installed and enabled. It will start on next login.\n"
                              "Start now: voiceio service start\n")
    assert cli("start") == "Service started.\n"
    out = cli("status")
    assert "running:   yes" in out and f"file:      {plist}" in out
    assert cli("stop") == "Service stopped.\n" and not launchd.loaded
    assert cli("restart") == "Service restarted.\n" and launchd.loaded
    assert launchd.other == []


def test_uninstall_unloads_and_removes_the_launch_agent(monkeypatch, tmp_path, capsys):
    from voiceio import config
    from voiceio.cli import uninstall
    plist = _mac(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "PID_PATH", tmp_path / "voiceio.pid")  # kills no stray PID
    plist.parent.mkdir(parents=True)
    plist.write_bytes(b"")
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    launchd = _FakeLaunchd(loaded=True)
    monkeypatch.setattr(service.subprocess, "run", launchd)
    monkeypatch.setattr("builtins.input", lambda prompt="": "y" if "Continue" in prompt else "n")
    uninstall._cmd_uninstall()
    assert not launchd.loaded and not plist.exists()
    assert ["bootout", service._launch_agent_target()] in launchd.calls
    assert f"  - {plist}\n" in capsys.readouterr().out


def _mac_learning(monkeypatch, tmp_path):
    """_mac with the learning agent's plist in tmp too, and no waiting;
    returns (plist, the fake launchd, the job's launchctl target)."""
    import os
    _mac(monkeypatch, tmp_path)
    plist = tmp_path / "LaunchAgents" / f"{service.LEARN_AGENT_LABEL}.plist"
    monkeypatch.setattr(service, "LEARN_AGENT_PATH", plist)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    launchd = _FakeLaunchd()
    monkeypatch.setattr(service.subprocess, "run", launchd)
    return plist, launchd, f"gui/{os.getuid()}/{service.LEARN_AGENT_LABEL}"


def test_mac_learning_agent_runs_maintain_on_the_learn_calendar(monkeypatch, tmp_path):
    import os
    import plistlib

    from voiceio import config
    plist, launchd, target = _mac_learning(monkeypatch, tmp_path)
    config.set_value("learn", "at", "02:00")

    assert service.install_learn_timer()
    agent = plistlib.loads(plist.read_bytes())
    assert agent["Label"] == "org.voiceio.learn"
    # the unit's ExecStart, run directly: learning needs no voiceio.app permission
    assert agent["ProgramArguments"] == ["/opt/v/bin/voiceio", "learn", "maintain", "--when-idle"]
    assert agent["StartCalendarInterval"] == {"Hour": 2, "Minute": 0, "Weekday": 0}  # Sunday
    # Nice=19 and idle I/O as in the unit; no darwin-background throttle
    assert (agent["ProcessType"], agent["Nice"], agent["LowPriorityIO"]) == ("Interactive", 19, True)
    log = config.LOG_DIR / "learn.log"
    assert agent["StandardOutPath"] == agent["StandardErrorPath"] == str(log)
    assert config.LOG_DIR.is_dir()      # launchd won't create it
    assert "RunAtLoad" not in agent and "KeepAlive" not in agent
    assert launchd.calls[:2] == [["print", target], ["bootout", target]]
    assert launchd.calls[-1] == ["bootstrap", f"gui/{os.getuid()}", str(plist)]
    assert service.learn_timer_enabled() and service.learn_schedule_file() == plist
    assert service.learn_schedule_summary() == "weekly on Sunday at 02:00"

    # Rescheduled daily with auto-promote: reloaded, so launchd sees the new plist.
    config.set_value("learn", "every", "day")
    launchd.calls.clear()
    assert service.refresh_learn_timer()                 # keeps auto-promote off
    assert not service.learn_timer_auto_promotes()
    assert service.install_learn_timer(auto_promote=True)
    agent = plistlib.loads(plist.read_bytes())
    assert agent["StartCalendarInterval"] == {"Hour": 2, "Minute": 0}       # every day
    assert agent["ProgramArguments"][-1] == "--auto-promote"
    assert ["bootout", target] in launchd.calls and launchd.loaded
    assert service.learn_schedule_summary() == "daily at 02:00 (auto-promote)"


def test_mac_learning_status_stop_and_off(monkeypatch, tmp_path):
    plist, launchd, target = _mac_learning(monkeypatch, tmp_path)
    assert not service.learn_timer_enabled() and not service.learning_now()
    assert service.learn_schedule_summary() == "off"
    assert service.install_learn_timer()
    assert service.learning_now()            # the fake prints "state = running"
    launchd.calls.clear()
    assert service.stop_learning()
    assert launchd.calls == [["kill", "SIGTERM", target]]   # the run stops its own work
    # launchd keeps no start time: the run's own record answers (voiceio.learn.lastrun)
    assert service.learn_last_run() == (None, "")

    launchd.stopping_prints = 100        # bootout never confirmed: keep the plist
    ticks = iter(range(0, 1000, 10))
    monkeypatch.setattr(service.time, "monotonic", lambda: next(ticks))
    assert not service.uninstall_learn_timer() and plist.exists()
    launchd.stopping_prints = 0
    assert service.uninstall_learn_timer()
    assert not plist.exists() and not launchd.loaded and not service.learn_timer_enabled()


def test_mac_learn_schedule_and_stop_commands(monkeypatch, tmp_path, capsys):
    import argparse

    from voiceio import config
    from voiceio.cli import learn as cli
    from voiceio.health import _accuracy_tips, _learning_status
    plist, launchd, target = _mac_learning(monkeypatch, tmp_path)
    cfg = config.Config()
    cfg.data.retain_audio = True
    assert any("learn schedule on" in t for t in _accuracy_tips(_learning_status(cfg)))

    cli.cmd_schedule(argparse.Namespace(state="on", at="02:00", every="week", auto_promote=False))
    assert "on, weekly on Sunday at 02:00" in capsys.readouterr().out
    assert config.load().learn.at == "02:00" and plist.exists()
    assert cli._schedule_state() == "on, weekly on Sunday at 02:00"
    assert _learning_status(cfg)["Scheduled learning"] == "weekly on Sunday at 02:00"

    cli.cmd_stop(argparse.Namespace())
    assert "stopped" in capsys.readouterr().out and ["kill", "SIGTERM", target] in launchd.calls
    cli.cmd_schedule(argparse.Namespace(state="off", at=None, every=None, auto_promote=False))
    assert capsys.readouterr().out == "off\n" and not plist.exists()
    cli.cmd_stop(argparse.Namespace())
    assert "no learning run in progress" in capsys.readouterr().out


def test_mac_uninstall_removes_the_learning_agent(monkeypatch, tmp_path, capsys):
    from voiceio.cli import uninstall
    plist, launchd, target = _mac_learning(monkeypatch, tmp_path)
    assert service.install_learn_timer()
    monkeypatch.setattr("builtins.input", lambda prompt="": "y" if "Continue" in prompt else "n")
    uninstall._cmd_uninstall()
    assert not plist.exists() and ["bootout", target] in launchd.calls
    assert f"  - {plist}\n" in capsys.readouterr().out


def test_doctor_flags_a_learning_agent_whose_voiceio_is_gone(monkeypatch, tmp_path):
    from voiceio import install_env
    plist, launchd, target = _mac_learning(monkeypatch, tmp_path)
    monkeypatch.setattr(service, "_find_voiceio_bin", lambda: str(tmp_path / "gone" / "voiceio"))
    assert service.install_learn_timer()
    stale = install_env.stale_install_paths()
    assert (f"learning service {plist}", str(tmp_path / "gone" / "voiceio"),
            "no longer exists") in stale
