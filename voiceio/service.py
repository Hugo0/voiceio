"""Service installation and management.

Linux: systemd user service.
macOS: launchd agent in ~/Library/LaunchAgents.
Windows: Startup folder .bat shortcut.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

log = logging.getLogger(__name__)

_IS_WINDOWS = sys.platform == "win32"
_IS_MAC = sys.platform == "darwin"

LOCAL_BIN = Path.home() / ".local" / "bin"
# `voiceio-toggle` stays for 1.x: GNOME shortcuts created before 1.0 call it.
SCRIPT_NAMES = ["voiceio", "voiceio-toggle"]
# v0 entry points; their symlinks dangle (or run old code) after an upgrade.
_LEGACY_SCRIPT_NAMES = ["voiceio-doctor", "voiceio-setup", "voiceio-test"]
_PATH_HINT_ADDED = False  # track if we already printed the PATH hint

SERVICE_NAME = "voiceio.service"
SERVICE_DIR = Path.home() / ".config" / "systemd" / "user"
SERVICE_PATH = SERVICE_DIR / SERVICE_NAME

# Shows a notification once systemd gives up on SERVICE_NAME (its OnFailure=).
FAILED_SERVICE_NAME = "voiceio-failed.service"

# Nightly `voiceio learn maintain` (opt-in: `voiceio learn schedule on`)
LEARN_SERVICE_NAME = "voiceio-learn.service"
LEARN_TIMER_NAME = "voiceio-learn.timer"
LEARN_SERVICE_PATH = SERVICE_DIR / LEARN_SERVICE_NAME
LEARN_TIMER_PATH = SERVICE_DIR / LEARN_TIMER_NAME

# Pre-1.0 weekly cloud mining timer — only referenced to remove it
CORRECT_SERVICE_NAME = "voiceio-correct.service"
CORRECT_TIMER_NAME = "voiceio-correct.timer"
CORRECT_SERVICE_PATH = SERVICE_DIR / CORRECT_SERVICE_NAME
CORRECT_TIMER_PATH = SERVICE_DIR / CORRECT_TIMER_NAME

LAUNCH_AGENT_LABEL = "org.voiceio.daemon"
LAUNCH_AGENT_PATH = Path.home() / "Library" / "LaunchAgents" / f"{LAUNCH_AGENT_LABEL}.plist"
# Scheduled learning on macOS: the systemd timer and service as one agent.
LEARN_AGENT_LABEL = "org.voiceio.learn"
LEARN_AGENT_PATH = LAUNCH_AGENT_PATH.with_name(f"{LEARN_AGENT_LABEL}.plist")


def has_systemd() -> bool:
    """Check if systemd is available on this system."""
    return shutil.which("systemctl") is not None


def _find_voiceio_bin() -> str:
    """Find the voiceio binary path."""
    # Check venv first (Scripts/ on Windows, bin/ elsewhere)
    scripts_dir = "Scripts" if _IS_WINDOWS else "bin"
    venv_bin = Path(sys.prefix) / scripts_dir / "voiceio"
    if venv_bin.exists():
        return str(venv_bin.resolve())
    found = shutil.which("voiceio")
    if found:
        return str(Path(found).resolve())
    return "voiceio"


def _refuse_ephemeral(bin_path: str) -> bool:
    """True (and says why) when ``bin_path`` lives in uv's cache: a unit
    pointing there breaks the day uv prunes it."""
    from voiceio.install_env import ephemeral_message, in_uv_cache
    if not in_uv_cache(bin_path):
        return False
    print(ephemeral_message(), file=sys.stderr)
    return True


def _quoted(path: str) -> str:
    """The program `path` as the first word of a systemd command line, where
    systemd leaves a "$" alone."""
    path = path.replace("%", "%%")
    if not re.search(r"[\s\"'\\]", path):
        return path
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


_SESSION_VARS = ("DISPLAY", "WAYLAND_DISPLAY", "XDG_SESSION_TYPE", "XDG_CURRENT_DESKTOP", "XAUTHORITY",
                 "HYPRLAND_INSTANCE_SIGNATURE", "SWAYSOCK", "XMODIFIERS", "GTK_IM_MODULE", "QT_IM_MODULE")


def starts_at_login() -> bool:
    """Does this session start what is wanted by graphical-session.target?
    Hyprland or i3 started by hand don't."""
    return _systemctl("is-active", "graphical-session.target")


def _service_unit(bin_path: str) -> str:
    """Generate the systemd unit file content."""
    return f"""\
[Unit]
Description=VoiceIO - voice-to-text input
Documentation=https://github.com/Hugo0/voiceio
After=graphical-session.target
PartOf=graphical-session.target
# A daemon whose audio stack wedges at every start (it exits to be restarted)
# stops after 5 starts in 5 minutes instead of looping. `voiceio service
# start` / `restart` reset the count.
StartLimitIntervalSec=300
StartLimitBurst=5
OnFailure={FAILED_SERVICE_NAME}

[Service]
Type=simple
ExecStart={_quoted(bin_path)} run
# Dictation is interactive: someone is waiting on every decode. Not Nice=10 —
# nice only ranks processes inside one cgroup, so it never shielded the
# compositor (session.slice) and only made decodes lose to every terminal and
# browser in app.slice (25s for 8s of audio at load 26). A cgroup weight wins
# bursts against those siblings and is a no-op where cpu isn't delegated.
CPUWeight=400
Restart=on-failure
RestartSec=3
Environment=PYTHONUNBUFFERED=1
PassEnvironment=DISPLAY WAYLAND_DISPLAY XDG_SESSION_TYPE XDG_RUNTIME_DIR

[Install]
WantedBy=graphical-session.target
"""


# notify-send, not voiceio: what keeps voiceio from starting would stop this too.
# systemd starts this after every failure, also one it restarts voiceio from
# (RestartSec): only a service that is still down after that is worth a word.
_FAILED_UNIT = """\
[Unit]
Description=Tell the user that VoiceIO stopped

[Service]
Type=oneshot
ExecStart=-/bin/sh -c 'sleep 8; systemctl --user is-failed --quiet voiceio.service && \
    notify-send --app-name=VoiceIO -u critical "VoiceIO stopped" \
    "It failed to start several times, so the shortcut does nothing now. To try again: voiceio service restart. To see why: voiceio doctor"'
"""


def _failed_path() -> Path:
    return SERVICE_PATH.with_name(FAILED_SERVICE_NAME)


def _launch_agent(launcher: str, bin_path: str) -> dict:
    """The launchd agent: the same daemon as the unit, restarted on crashes only."""
    from voiceio.config import LOG_DIR
    # stdout/stderr: the console log, and tracebacks from before logging starts
    out = str(LOG_DIR / "launchd.log")
    return {
        "Label": LAUNCH_AGENT_LABEL,
        # voiceio.app runs voiceio as its child, so the daemon gets the
        # permissions granted to the app (voiceio.macos_launcher).
        "ProgramArguments": [launcher, bin_path, "run"],
        "RunAtLoad": True,
        # Restart only after a crash (a signal such as SIGSEGV or SIGABRT).
        # Not SuccessfulExit=false: that restarts every exit code 1, and a
        # missing permission or bad config exits 1 on every start (298
        # restarts in 30 minutes). A clean quit stays quit.
        "KeepAlive": {"Crashed": True},
        "ThrottleInterval": 3,
        # CPUWeight=400: someone waits on every decode. Without a type,
        # launchd throttles the agent's CPU and I/O.
        "ProcessType": "Interactive",
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1"},
        "StandardOutPath": out,
        "StandardErrorPath": out,
    }


LEARN_EVERY = {"day": "*-*-*", "week": "Sun *-*-*"}


def _learn_time(at: str, every: str) -> tuple[int, int]:
    """(hour, minute) of `[learn] at`; ValueError when `at` or `every` is invalid."""
    if every not in LEARN_EVERY:
        raise ValueError(f"every must be one of {', '.join(LEARN_EVERY)}, not {every!r}")
    m = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", at.strip())
    if not m:
        raise ValueError(f"at must be a time like 03:30, not {at!r}")
    return int(m[1]), int(m[2])


def learn_calendar(at: str, every: str) -> str:
    """systemd OnCalendar for `[learn] at` / `every`; ValueError when invalid."""
    hour, minute = _learn_time(at, every)
    return f"{LEARN_EVERY[every]} {hour:02d}:{minute:02d}"


def learn_calendar_interval(at: str, every: str) -> dict[str, int]:
    """launchd StartCalendarInterval for `[learn] at` / `every` (Weekday 0 is
    Sunday; a missing key is a wildcard); ValueError when invalid."""
    hour, minute = _learn_time(at, every)
    return {"Hour": hour, "Minute": minute, **({"Weekday": 0} if every == "week" else {})}


def _learn_units(bin_path: str, auto_promote: bool = False,
                 calendar: str = "*-*-* 03:30") -> tuple[str, str]:
    """(service, timer) for scheduled learning on this machine."""
    # --when-idle: work only while nobody is using the computer, and stop
    # within seconds when they're back (voiceio.learn.quiet).
    flags = " --when-idle" + (" --auto-promote" if auto_promote else "")
    service = f"""\
[Unit]
Description=VoiceIO - learn from today's dictation (label, retrain when enough is new)
Documentation=https://github.com/Hugo0/voiceio#make-it-yours

[Service]
Type=oneshot
ExecStart={_quoted(bin_path)} learn maintain{flags}
# The run itself waits until you're away and stops when you're back. These
# are the second line, for whatever else runs meanwhile: CPU only when no
# other cgroup wants it (CPUWeight=idle) and SCHED_IDLE inside its own, disk
# last, and a memory ceiling so it can't push the desktop into swap: past
# MemoryHigh the kernel reclaims from this unit, not from everything else,
# and should memory still run out, the OOM killer picks this first. The
# unit's own cgroup already does what `learn` would otherwise re-exec into a
# scope for. (The io settings are no-ops where the io controller isn't
# delegated or the disk has no I/O scheduler.)
CPUWeight=idle
CPUSchedulingPolicy=idle
Nice=19
IOWeight=1
IOSchedulingClass=idle
MemoryHigh=25%
OOMScoreAdjust=500
Environment=VOICEIO_IDLE_SCOPE=1 PYTHONUNBUFFERED=1
"""
    timer = f"""\
[Unit]
Description=VoiceIO - scheduled learning

[Timer]
OnCalendar={calendar}
RandomizedDelaySec=15min
# A laptop that was off at that time catches up when it next runs; that
# run, too, waits until you're away.
Persistent=true

[Install]
WantedBy=timers.target
"""
    return service, timer


def _learn_agent(bin_path: str, auto_promote: bool, interval: dict[str, int]) -> dict:
    """The launchd agent for scheduled learning: `_learn_units` in one plist.
    It runs voiceio directly, not through voiceio.app: learning reads files
    under ~/.local, the HID idle time and the Quartz session, and none of
    them needs a privacy permission."""
    from voiceio.config import LOG_DIR
    out = str(LOG_DIR / "learn.log")
    return {
        "Label": LEARN_AGENT_LABEL,
        "ProgramArguments": [bin_path, "learn", "maintain", "--when-idle",
                             *(["--auto-promote"] if auto_promote else [])],
        # launchd.plist(5): a time that passed while the Mac slept runs when
        # it wakes (several are coalesced into one); that run, too, waits
        # until you're away. One missed while it was off or logged out does not.
        "StartCalendarInterval": interval,
        # Not "Background": that is darwin-background (efficiency cores,
        # throttled I/O): under `taskpolicy -b` a matmul ran 27x slower on an
        # M4 Pro. Without a type, launchd starts it at priority 20 (utility),
        # below apps' 31. The run works only while you're away, so a throttle
        # buys nothing; nice and low-priority I/O are the second line, as in
        # the systemd unit.
        "ProcessType": "Interactive",
        "Nice": 19,
        "LowPriorityIO": True,
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1"},
        "StandardOutPath": out,
        "StandardErrorPath": out,
    }


# systemd --user can take well over 5s to answer on a busy or freshly booted
# session (a Mint report: daemon-reload timed out and setup never enabled the
# service).
SYSTEMCTL_TIMEOUT = 30


def _systemctl(*args: str) -> bool:
    try:
        return subprocess.run(["systemctl", "--user", *args], capture_output=True,
                              timeout=SYSTEMCTL_TIMEOUT).returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _launchctl(*args: str) -> bool:
    try:
        return subprocess.run(["launchctl", *args], capture_output=True,
                              timeout=SYSTEMCTL_TIMEOUT).returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _gui_domain() -> str:
    """The login session's launchd domain: ~/Library/LaunchAgents load there."""
    return f"gui/{os.getuid()}"


def _launch_agent_target(label: str = LAUNCH_AGENT_LABEL) -> str:
    return f"{_gui_domain()}/{label}"


# `launchctl print` did not answer: the agent may still be loaded.
_STATE_UNKNOWN = "unknown"


def _launch_agent_print(label: str) -> subprocess.CompletedProcess | None:
    """`launchctl print` of the agent; None when launchctl gave no answer."""
    try:
        return subprocess.run(["launchctl", "print", _launch_agent_target(label)],
                              capture_output=True, text=True, timeout=3)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _launch_agent_state(label: str = LAUNCH_AGENT_LABEL) -> str | None:
    """launchd's state of the agent ("running", "not running", ...); None
    when it isn't loaded, _STATE_UNKNOWN when launchctl gave no answer."""
    proc = _launch_agent_print(label)
    if proc is None:
        return _STATE_UNKNOWN
    if proc.returncode != 0:
        return None
    m = re.search(r"^\tstate = (.+)$", proc.stdout, re.MULTILINE)
    return m[1] if m else ""


def _launch_agent_pids(label: str) -> list[int]:
    """The agent's running process and its children: for the daemon,
    voiceio.app's launcher and voiceio itself."""
    proc = _launch_agent_print(label)
    m = proc and proc.returncode == 0 and re.search(r"^\tpid = (\d+)$", proc.stdout,
                                                    re.MULTILINE)
    if not m:
        return []
    try:
        children = subprocess.run(["pgrep", "-P", m[1]], capture_output=True, text=True,
                                  timeout=3).stdout.split()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        children = []
    return [int(m[1]), *map(int, children)]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def _bootout(label: str = LAUNCH_AGENT_LABEL) -> bool:
    """Unload the agent (launchd sends its process SIGTERM) and wait until it
    is gone: bootout can return while the process is still stopping, and a
    bootstrap fails until it has. An unanswered status query is not "gone":
    it is retried until the deadline. Gone includes its processes: launchd
    can drop the agent while voiceio.app's child still shuts down, and a
    daemon started then finds the PID lock held and quits (12-03)."""
    pids = _launch_agent_pids(label)
    _launchctl("bootout", _launch_agent_target(label))
    deadline = time.monotonic() + SYSTEMCTL_TIMEOUT
    while _launch_agent_state(label) is not None or any(map(_alive, pids)):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.2)
    return True


def can_schedule_learning() -> bool:
    """launchd on macOS, a systemd user manager on Linux."""
    return _IS_MAC or (not _IS_WINDOWS and has_systemd())


def _install_learn_agent(bin_path: str, auto_promote: bool, interval: dict[str, int]) -> bool:
    import plistlib

    from voiceio.config import LOG_DIR, private_dir
    private_dir(LOG_DIR)  # launchd opens the agent's log there but won't create it
    LEARN_AGENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEARN_AGENT_PATH.write_bytes(plistlib.dumps(_learn_agent(bin_path, auto_promote, interval)))
    # A loaded agent keeps the plist it was loaded with. Reloading it stops a
    # run in progress; that run's work resumes at the next one.
    return (_bootout(LEARN_AGENT_LABEL)
            and _launchctl("bootstrap", _gui_domain(), str(LEARN_AGENT_PATH)))


def install_learn_timer(auto_promote: bool = False) -> bool:
    """Run `voiceio learn maintain` on the `[learn]` schedule. True when the
    timer (macOS: the launchd agent) is enabled."""
    if not can_schedule_learning():
        return False
    from voiceio import config
    learn = config.load().learn
    bin_path = _find_voiceio_bin()
    if _refuse_ephemeral(bin_path):
        return False
    if _IS_MAC:
        return _install_learn_agent(bin_path, auto_promote,
                                    learn_calendar_interval(learn.at, learn.every))
    service, timer = _learn_units(bin_path, auto_promote,
                                  learn_calendar(learn.at, learn.every))
    SERVICE_DIR.mkdir(parents=True, exist_ok=True)
    LEARN_SERVICE_PATH.write_text(service)
    LEARN_TIMER_PATH.write_text(timer)
    _systemctl("daemon-reload")
    return _systemctl("enable", "--now", LEARN_TIMER_NAME)


def refresh_learn_timer() -> bool:
    """Rewrite the learning units for this version when they're on, keeping
    the auto-promote choice: an upgrade must not leave an old unit running.
    False when they are off (nothing to do)."""
    if not learn_timer_enabled():
        return False
    return install_learn_timer(auto_promote=learn_timer_auto_promotes())


def learn_schedule_file() -> Path:
    """The file that turns scheduled learning on: the timer, or the agent."""
    return LEARN_AGENT_PATH if _IS_MAC else LEARN_TIMER_PATH


def uninstall_learn_timer() -> bool:
    """Turn scheduled learning off, stopping a run in progress. False when
    the macOS agent stays loaded (its plist is kept, as for the daemon's)."""
    if _IS_MAC:
        if not _bootout(LEARN_AGENT_LABEL):
            return False
        LEARN_AGENT_PATH.unlink(missing_ok=True)
        return True
    _systemctl("disable", "--now", LEARN_TIMER_NAME)
    for p in (LEARN_TIMER_PATH, LEARN_SERVICE_PATH):
        p.unlink(missing_ok=True)
    _systemctl("daemon-reload")
    return True


def learn_timer_enabled() -> bool:
    if _IS_MAC:
        return LEARN_AGENT_PATH.exists() and _launch_agent_state(LEARN_AGENT_LABEL) is not None
    return LEARN_TIMER_PATH.exists() and _systemctl("is-enabled", "--quiet", LEARN_TIMER_NAME)


def learning_now() -> bool:
    if _IS_MAC:
        return _launch_agent_state(LEARN_AGENT_LABEL) == "running"
    return _systemctl("is-active", "--quiet", LEARN_SERVICE_NAME)


def stop_learning() -> bool:
    """Stop a scheduled learning run, training included: systemd stops the
    unit's whole cgroup; launchd signals the run, which stops its work
    (voiceio.learn.quiet). It runs again at the next scheduled time."""
    if _IS_MAC:
        return _launchctl("kill", "SIGTERM", _launch_agent_target(LEARN_AGENT_LABEL))
    return _systemctl("stop", LEARN_SERVICE_NAME)


def _show(unit: str, prop: str, *flags: str) -> str | None:
    """`systemctl --user show` of one property; None when systemctl failed."""
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "show", *flags, "-p", prop, "--value", unit],
            capture_output=True, text=True, timeout=SYSTEMCTL_TIMEOUT)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


_SHOWN_TIME = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?:\s+(\S+))?")


def parse_shown_time(text: str) -> float | None:
    """A timestamp as `systemctl show` prints it, as a Unix time: "@1763260212"
    (--timestamp=unix), or "Sun 2026-11-15 03:41:30 WET" (the default, which
    is local time unless it says UTC). None for "", "n/a" or anything else."""
    text = text.strip()
    if text.startswith("@"):
        try:
            return float(text[1:]) or None
        except ValueError:
            return None
    m = _SHOWN_TIME.search(text)
    if not m:
        return None
    import datetime as dt
    when = dt.datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S")
    if m[2] in ("UTC", "GMT"):
        when = when.replace(tzinfo=dt.timezone.utc)
    return when.timestamp()


def learn_last_run() -> tuple[float | None, str]:
    """(when the learning timer last fired, as a Unix time, or None; the
    learning service's last result, e.g. "success", or "" — always "" when
    the timer never fired: a unit that never ran reports Result=success).

    systemd before 259 ignores --timestamp=unix for LastTriggerUSec (it only
    applied it to *Timestamp properties) and prints the local-time form;
    before 250 it rejects the flag outright. Both forms are parsed, and the
    flag is dropped when systemctl refuses it.

    launchd keeps no time of a job's last start: on macOS this is always
    (None, ""), and the run's own record (voiceio.learn.lastrun) answers."""
    if _IS_MAC:
        return None, ""
    stamp = _show(LEARN_TIMER_NAME, "LastTriggerUSec", "--timestamp=unix")
    if not stamp:
        stamp = _show(LEARN_TIMER_NAME, "LastTriggerUSec") or ""
    when = parse_shown_time(stamp)
    if when is None:
        return None, ""
    result = _show(LEARN_SERVICE_NAME, "Result") or ""
    return when, result if result.replace("-", "").isalpha() else ""


def learn_schedule_summary() -> str:
    """'off', or e.g. 'daily at 03:30 (auto-promote)'."""
    if not learn_timer_enabled():
        return "off"
    from voiceio import config
    learn = config.load().learn
    when = ("weekly on Sunday" if learn.every == "week" else "daily") + f" at {learn.at}"
    return when + (" (auto-promote)" if learn_timer_auto_promotes() else "")


def learn_timer_auto_promotes() -> bool:
    try:
        return "--auto-promote" in (LEARN_AGENT_PATH if _IS_MAC else LEARN_SERVICE_PATH).read_text()
    except OSError:
        return False


def restart_when_idle() -> bool:
    """Restart the daemon once no dictation is in progress. False when it
    stayed busy (never cut a dictation off) or the restart failed."""
    from voiceio.cli.servicecmd import wait_until_idle
    return wait_until_idle() and restart_service()


def uninstall_correct_timer() -> None:
    """Remove the pre-1.0 weekly cloud-mining timer (`correct --auto --batch`).
    It is gone in 1.0: mining moved to the local, opt-in `voiceio learn`."""
    if _IS_WINDOWS:
        return
    try:
        subprocess.run(["systemctl", "--user", "disable", "--now", CORRECT_TIMER_NAME],
                       capture_output=True, timeout=SYSTEMCTL_TIMEOUT)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    for p in (CORRECT_TIMER_PATH, CORRECT_SERVICE_PATH):
        if p.exists():
            p.unlink()
            log.info("Removed %s", p)


def _windows_startup_dir() -> Path:
    """Return the Windows Startup folder path."""
    appdata = os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming"))
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def _windows_startup_bat() -> Path:
    return _windows_startup_dir() / "voiceio.bat"


def install_windows_startup() -> bool:
    """Create a .bat file in the Windows Startup folder."""
    bat_path = _windows_startup_bat()
    voiceio_bin = _find_voiceio_bin()
    if _refuse_ephemeral(voiceio_bin):
        return False
    bat_path.parent.mkdir(parents=True, exist_ok=True)
    bat_path.write_text(f'@echo off\nstart /B "" "{voiceio_bin}"\n')
    log.info("Windows startup script created: %s", bat_path)
    return True


def uninstall_windows_startup() -> bool:
    """Remove the voiceio .bat from the Windows Startup folder."""
    bat_path = _windows_startup_bat()
    try:
        bat_path.unlink()
        log.info("Removed Windows startup script: %s", bat_path)
        return True
    except FileNotFoundError:
        return False


def install_launch_agent() -> bool:
    """Build voiceio.app when needed and write the launchd agent that runs
    voiceio through it; launchd loads the agent at the next login."""
    bin_path = _find_voiceio_bin()
    if _refuse_ephemeral(bin_path):
        return False
    from voiceio import macos_launcher
    launcher = macos_launcher.ensure()
    if launcher is None:
        return False
    import plistlib

    from voiceio.config import LOG_DIR, private_dir
    private_dir(LOG_DIR)  # launchd opens the agent's log there but won't create it
    LAUNCH_AGENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LAUNCH_AGENT_PATH.write_bytes(plistlib.dumps(_launch_agent(str(launcher), bin_path)))
    log.info("Installed launchd agent to %s", LAUNCH_AGENT_PATH)
    install_symlinks()  # the CLI must run the same install as the service
    return True


def install_service() -> bool:
    """Install autostart (systemd on Linux, launchd on macOS, Startup folder
    on Windows).

    Returns True if installed successfully.
    """
    if _IS_WINDOWS:
        return install_windows_startup()
    if _IS_MAC:
        return install_launch_agent()

    if not has_systemd():
        log.warning("systemctl not found: cannot install service")
        return False

    bin_path = _find_voiceio_bin()
    if _refuse_ephemeral(bin_path):
        return False

    SERVICE_DIR.mkdir(parents=True, exist_ok=True)
    SERVICE_PATH.write_text(_service_unit(bin_path))
    _failed_path().write_text(_FAILED_UNIT)
    log.info("Installed systemd service to %s", SERVICE_PATH)

    # Each step on its own: a slow daemon-reload is worth a warning, not a
    # reason to skip enabling (enable reloads the unit it links anyway).
    if not _systemctl("daemon-reload"):
        log.warning("systemctl --user daemon-reload failed or timed out; enabling anyway")
    # disable before enable so a prior [Install] target (older versions
    # wired WantedBy=default.target, which never restarts the service on a
    # GNOME logout/login) is unlinked instead of left as a stale want.
    _systemctl("disable", SERVICE_NAME)
    if not _systemctl("enable", SERVICE_NAME):
        log.warning("Could not enable %s: run `systemctl --user enable %s`",
                    SERVICE_NAME, SERVICE_NAME)
        return False
    log.info("Enabled %s", SERVICE_NAME)
    uninstall_correct_timer()
    refresh_learn_timer()
    install_symlinks()  # the CLI must run the same install as the service
    return True


def uninstall_service() -> bool:
    """Disable and remove autostart. False when the macOS agent stays loaded."""
    if _IS_WINDOWS:
        return uninstall_windows_startup()
    if _IS_MAC:
        if not _bootout():
            return False   # keep the plist: removing it does not unload the agent
        LAUNCH_AGENT_PATH.unlink(missing_ok=True)
        return True

    try:
        subprocess.run(
            ["systemctl", "--user", "disable", SERVICE_NAME],
            capture_output=True, timeout=SYSTEMCTL_TIMEOUT,
        )
        subprocess.run(
            ["systemctl", "--user", "stop", SERVICE_NAME],
            capture_output=True, timeout=SYSTEMCTL_TIMEOUT,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    uninstall_correct_timer()

    if SERVICE_PATH.exists():
        SERVICE_PATH.unlink()
        log.info("Removed %s", SERVICE_PATH)
    _failed_path().unlink(missing_ok=True)

    try:
        subprocess.run(
            ["systemctl", "--user", "daemon-reload"],
            capture_output=True, timeout=SYSTEMCTL_TIMEOUT,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return True


def service_file() -> Path:
    """The file that starts voiceio at login."""
    if _IS_WINDOWS:
        return _windows_startup_bat()
    return LAUNCH_AGENT_PATH if _IS_MAC else SERVICE_PATH


def is_installed() -> bool:
    """Check if autostart is installed."""
    return service_file().exists()


def is_running() -> bool:
    """Check if the service is currently running."""
    if _IS_WINDOWS:
        # Check PID file — works for both pip installs (python.exe) and .exe builds
        from voiceio.config import PID_PATH
        try:
            pid = int(PID_PATH.read_text().strip())
            # On Windows, check if process with this PID exists
            result = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}"],
                capture_output=True, text=True, timeout=5,
            )
            return str(pid) in result.stdout
        except (FileNotFoundError, ValueError, subprocess.TimeoutExpired):
            return False
    if _IS_MAC:
        return _launch_agent_state() == "running"
    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-active", SERVICE_NAME],
            capture_output=True, text=True, timeout=3,
        )
        return result.stdout.strip() == "active"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def start_service() -> bool:
    """Start the voiceio service."""
    if _IS_MAC:
        # bootstrap loads the agent and RunAtLoad starts it; a loaded one
        # refuses a second bootstrap, so kickstart it instead.
        return (_launchctl("bootstrap", _gui_domain(), str(LAUNCH_AGENT_PATH))
                or _launchctl("kickstart", _launch_agent_target()))
    _systemctl("reset-failed", SERVICE_NAME)   # a start limit hit refuses a start
    if not starts_at_login():
        # A window manager that starts voiceio itself may not have told systemd.
        # Any other session has, and an old terminal would know it less well.
        _systemctl("import-environment", *(v for v in _SESSION_VARS if os.environ.get(v)))
    try:
        result = subprocess.run(
            ["systemctl", "--user", "start", SERVICE_NAME],
            capture_output=True, timeout=SYSTEMCTL_TIMEOUT,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def stop_service() -> bool:
    """Stop the voiceio service; it starts again at the next login."""
    if _IS_MAC:
        return _bootout()
    return _systemctl("stop", SERVICE_NAME)


def restart_service() -> bool:
    """Restart the voiceio service, or start it when it is stopped."""
    if _IS_MAC:
        # Not `kickstart -k`: a loaded agent keeps the plist it was loaded
        # with, and a restart must pick up a rewritten one.
        return _bootout() and start_service()
    _systemctl("reset-failed", SERVICE_NAME)   # a start limit hit refuses a restart
    return _systemctl("restart", SERVICE_NAME)


def _is_pipx_install() -> bool:
    """Check if voiceio is running from a pipx-managed venv."""
    return "pipx/venvs" in sys.prefix


# Written by packaging/build-bundle.sh into the bundled interpreter's prefix.
PACKAGED_MARKER = "voiceio-packaged"
_REMOVE_CMDS = {
    "deb": "sudo apt remove voiceio",
    "rpm": "sudo dnf remove voiceio",
    "aur": "sudo pacman -R voiceio",
}


def packaged_by() -> str | None:
    """The distro package that owns this install ("deb", "rpm", "aur"), else None.

    A packaged install lives in /usr/lib/voiceio, owned by root and the
    package manager: no ~/.local/bin symlinks, no pip installs into it.
    """
    try:
        return (Path(sys.prefix) / PACKAGED_MARKER).read_text().strip() or None
    except OSError:
        return None


def package_remove_cmd() -> str | None:
    """How to remove the distro package that owns this install. One .rpm
    serves Fedora (dnf) and openSUSE (zypper): name the one this machine has."""
    kind = packaged_by()
    if kind == "rpm" and shutil.which("zypper") and not shutil.which("dnf"):
        return "sudo zypper remove voiceio"
    return _REMOVE_CMDS.get(kind, f"remove the {kind} package") if kind else None


def _is_managed_install() -> bool:
    """pipx or a distro package already put `voiceio` on PATH."""
    return _is_pipx_install() or packaged_by() is not None


def _local_bin_on_path() -> bool:
    """Check if LOCAL_BIN is in the current PATH."""
    path_dirs = os.environ.get("PATH", "").split(os.pathsep)
    return str(LOCAL_BIN) in path_dirs or str(LOCAL_BIN.resolve()) in path_dirs


def install_symlinks() -> list[str]:
    """Create symlinks in ~/.local/bin/ pointing to venv scripts.

    Returns list of names successfully linked.
    For pipx installs, scripts are already in ~/.local/bin/ as real files,
    so we skip symlink creation. On Windows, pip/pipx handles PATH placement.
    """
    if _IS_WINDOWS:
        # On Windows, pip/pipx places scripts in Scripts/ which is on PATH
        found = [name for name in SCRIPT_NAMES if shutil.which(name)]
        log.debug("Windows: found %d scripts on PATH: %s", len(found), found)
        return found

    if _is_pipx_install():
        # pipx already placed scripts in ~/.local/bin/, nothing to do
        return [name for name in SCRIPT_NAMES if (LOCAL_BIN / name).exists()]
    if packaged_by():
        # The package installed them in /usr/bin.
        return [name for name in SCRIPT_NAMES if shutil.which(name)]

    from voiceio.install_env import running_ephemeral
    if running_ephemeral():
        # Links into uv's cache dangle once uv prunes it.
        log.warning("Not linking commands into ~/.local/bin from a uvx environment")
        return []

    venv_bin = Path(sys.prefix) / "bin"
    LOCAL_BIN.mkdir(parents=True, exist_ok=True)
    for name in _LEGACY_SCRIPT_NAMES:
        dest = LOCAL_BIN / name
        if dest.is_symlink():
            dest.unlink()
            log.info("Removed legacy %s", dest)
    linked = []
    for name in SCRIPT_NAMES:
        src = venv_bin / name
        dest = LOCAL_BIN / name
        if not src.exists():
            continue
        # Already correct
        if dest.is_symlink() and dest.resolve() == src.resolve():
            linked.append(name)
            continue
        # Remove stale symlink; skip regular files
        if dest.exists() or dest.is_symlink():
            if not dest.is_symlink():
                log.warning("Skipping %s: regular file exists at %s", name, dest)
                continue
            dest.unlink()
        dest.symlink_to(src.resolve())
        log.info("Linked %s → %s", dest, src.resolve())
        linked.append(name)

    # On macOS (or any system where ~/.local/bin isn't on PATH), add it to shell profile
    if linked and not _local_bin_on_path():
        _add_local_bin_to_path()

    return linked


def _add_local_bin_to_path() -> None:
    """Add ~/.local/bin to PATH in the user's shell files.

    They are the user's own, so this only ever appends, and only to a file that
    lacks the entry: setup comes here twice while PATH is still the old one, and
    uv's installer may have added it before.
    """
    global _PATH_HINT_ADDED
    # .profile is read by login shells only; interactive terminals (zsh above
    # all) may never read it, so the shell's own file comes first.
    shell = os.environ.get("SHELL", "")
    if "zsh" in shell:
        names = [".zshrc", ".profile"]
    elif "bash" in shell:
        names = [".bashrc", ".profile"]
    else:
        names = [".zshrc", ".bashrc", ".profile"]
    files = [Path.home() / name for name in names]
    wanted = [rc for rc in files if rc.exists()]
    if files[0] not in wanted and (not wanted or "zsh" in shell or "bash" in shell):
        wanted.append(files[0])

    for rc in wanted:
        text = rc.read_text(errors="replace") if rc.exists() else ""
        if re.search(r"^[^#\n]*\.local/bin", text, re.M):
            continue
        with rc.open("a", encoding="utf-8") as f:
            f.write('\nexport PATH="$HOME/.local/bin:$PATH"\n')
        log.info("Added ~/.local/bin to PATH in %s", rc)
    _PATH_HINT_ADDED = True


def symlinks_installed() -> bool:
    """Check if voiceio is accessible as a command."""
    # Check if it's anywhere on PATH
    if shutil.which("voiceio"):
        return True
    # Check if symlink exists (even if not on PATH yet, a new shell will pick it up)
    dest = LOCAL_BIN / "voiceio"
    return dest.exists()


def path_hint_needed() -> bool:
    """Return True if we modified shell profile and user needs to restart shell."""
    return _PATH_HINT_ADDED
