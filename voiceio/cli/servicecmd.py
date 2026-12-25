"""`voiceio service` — the systemd user unit or launchd agent."""
from __future__ import annotations

import argparse
import sys


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("service", help="Autostart service (systemd user unit or launchd agent)")
    p.add_argument("action", nargs="?", default="status",
                   choices=["install", "uninstall", "start", "stop", "restart",
                            "status", "logs"])
    p.add_argument("--now", action="store_true",
                   help="stop/restart: don't wait for a dictation in progress to finish")
    p.add_argument("-f", "--follow", action="store_true", help="logs: follow")
    p.add_argument("-n", "--lines", type=int, default=50, help="logs: line count")
    p.set_defaults(func=_cmd_service)


def _cmd_service(args: argparse.Namespace) -> None:
    """Manage the autostart service (systemd on Linux, launchd on macOS,
    Startup folder on Windows)."""
    from voiceio.service import (
        install_service, uninstall_service, is_installed, is_running,
        start_service, stop_service, restart_service, service_file,
    )
    import subprocess

    action = args.action

    if action == "status":
        installed = is_installed()
        running = is_running()
        print(f"Service installed: {'yes' if installed else 'no'}")
        if installed:
            print(f"Service running:   {'yes' if running else 'no'}")
            if sys.platform != "win32":
                print(f"Service file:      {service_file()}")
        else:
            print("Run 'voiceio service install' to set up autostart.")
        sys.exit(0 if installed else 1)

    elif action == "install":
        if install_service():
            print("Service installed and enabled. It will start on next login.")
            from voiceio import macos_launcher, service
            st = macos_launcher.status() if service._IS_MAC else None
            macos_launcher.ask_permissions(st)
            missing = macos_launcher.missing_text(st)
            if missing:
                print(f"\n{missing}")
            elif sys.platform != "win32":
                print("Start now: voiceio service start")
        else:
            print("Failed to install service.", file=sys.stderr)
            sys.exit(1)

    elif action == "uninstall":
        if uninstall_service():
            print("Service disabled and removed.")
        else:
            print("Failed to unload the service; it is still installed. Try again.", file=sys.stderr)
            sys.exit(1)

    elif action == "start":
        if not is_installed():
            print("Service not installed. Run 'voiceio service install' first.", file=sys.stderr)
            sys.exit(1)
        _refuse_beside_a_terminal()
        _forget_old_socket()
        if start_service():
            _report_started("started")
        else:
            print("Failed to start service.", file=sys.stderr)
            sys.exit(1)

    elif action in ("stop", "restart"):
        if not getattr(args, "now", False):
            wait_until_idle()
        if action == "restart":
            _refuse_beside_a_terminal()
        _forget_old_socket()
        if action == "stop" and stop_service():
            print("Service stopped.")
        elif action == "restart" and restart_service():
            _report_started("restarted")
        else:
            print(f"Failed to {action} the service.", file=sys.stderr)
            sys.exit(1)

    elif action == "logs":
        from voiceio.config import LOG_PATH
        if not LOG_PATH.exists():
            print("No log file yet. Start voiceio first.", file=sys.stderr)
            sys.exit(1)
        cmd = ["tail", "-n", str(args.lines)] + (["-F"] if args.follow else []) + [str(LOG_PATH)]
        try:
            subprocess.call(cmd)
        except KeyboardInterrupt:
            pass


def _refuse_beside_a_terminal() -> None:
    """The service quits at once while `voiceio run` runs in a terminal, whose
    socket would make it look started."""
    from voiceio import service
    from voiceio.config import PID_PATH
    from voiceio.pidlock import daemon_alive
    if service._IS_MAC and not service.is_running() and daemon_alive(PID_PATH):
        print("VoiceIO already runs in a terminal ('voiceio run'). Stop it there first.", file=sys.stderr)
        sys.exit(1)


def _forget_old_socket() -> None:
    """A socket left by a daemon that crashed would look like a started one."""
    from voiceio import service
    from voiceio.config import PID_PATH
    from voiceio.hotkeys.socket_backend import SOCKET_PATH
    from voiceio.pidlock import daemon_alive
    if service._IS_MAC and not daemon_alive(PID_PATH):      # `voiceio run` in a terminal counts too
        SOCKET_PATH.unlink(missing_ok=True)


def _report_started(what: str) -> None:
    """launchd says it started the service, not that it stayed up: without a
    permission it exits at once, and stays off. Look, and say what is missing."""
    from voiceio import macos_launcher, service
    if not service._IS_MAC:
        print(f"Service {what}.")
        return
    alive = wait_until_started()
    print(f"Service {what}." if alive else "The service stopped right after it started.")
    missing = macos_launcher.missing_text(macos_launcher.status())
    if missing:
        print(f"\n{missing}")
    elif not alive:
        from voiceio.config import LOG_DIR
        print(f"Why: see the last lines of {LOG_DIR / 'launchd.log'}, or run 'voiceio doctor'.")
    if not alive:
        sys.exit(1)


def wait_until_started(timeout: float = 30.0, poll: float = 0.5, grace: float = 2.0) -> bool:
    """Wait for the launchd agent's daemon to open its socket. False once
    launchd has shown it stopped for `grace` seconds; a daemon still loading
    its model at the timeout counts as started."""
    import time

    from voiceio import service
    from voiceio.hotkeys.socket_backend import SOCKET_PATH
    deadline = time.monotonic() + timeout
    last_up = time.monotonic()
    while time.monotonic() < deadline:
        if service._launch_agent_state() in ("running", service._STATE_UNKNOWN):
            last_up = time.monotonic()
            if SOCKET_PATH.exists():
                return True
        elif time.monotonic() - last_up >= grace:
            return False
        time.sleep(poll)
    return service._launch_agent_state() == "running"


def wait_until_idle(timeout: float = 300.0, poll: float = 0.25,
                    finalizing_timeout: float = 60.0) -> bool:
    """Wait for the daemon to finish any dictation in progress (stopping it
    mid-recording loses what was said). True once idle or not running; False
    when it stayed busy. A decode stuck finalizing gets a shorter wait: a
    restart is how that is recovered."""
    import time

    from voiceio.config import PID_PATH, STATE_PATH, STATE_STOPPING
    from voiceio.pidlock import daemon_alive
    start, told = time.monotonic(), False
    seen, since = None, start
    try:
        while True:
            if not daemon_alive(PID_PATH):
                return True      # crashed or stopped: its state file is stale
            try:
                state = STATE_PATH.read_text().strip()
            except OSError:
                return True      # pre-1.1 daemon: nothing to wait for
            if state in ("idle", "error", STATE_STOPPING):
                return True
            now = time.monotonic()
            if state != seen:
                seen, since = state, now
            # A finalize's budget starts when it does: after a long recording
            # the total wait already exceeds it.
            if (now - since > finalizing_timeout if state == "finalizing"
                    else now - start > timeout):
                print(f"Still {state}; going ahead. (--now skips the wait.)", file=sys.stderr)
                return False
            if not told:
                print(f"Waiting for the dictation in progress to finish ({state})…", flush=True)
                told = True
            time.sleep(poll)
    except KeyboardInterrupt:
        print("\nNot waiting.", file=sys.stderr)
        sys.exit(130)
