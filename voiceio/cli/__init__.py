"""CLI entry point with subcommands.

Imports nothing heavy here: `voiceio toggle` is answered before main() (see
_entry_point), and every module this one loads is time the user already speaks.
"""
from __future__ import annotations

import os
import sys

TYPE_CHECKING = False
if TYPE_CHECKING:
    import argparse


def main() -> None:
    """voiceio COMMAND [options] — see `voiceio --help`."""
    import argparse

    from voiceio import __version__
    from voiceio.cli import (
        configcmd, corrections, doctor, history, learn, models, polish, replies, servicecmd, style, uninstall,
        upgrade, vocab,
    )

    parser = argparse.ArgumentParser(
        prog="voiceio",
        description="Local voice dictation that learns your words.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p_run = sub.add_parser("run", help="Run the dictation daemon (what the service starts)")
    p_run.add_argument("-c", "--config", type=str, default=None, help="Path to config file")
    p_run.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    p_run.add_argument("--model", type=str, default=None, help="Model name or path")
    p_run.add_argument("--language", type=str, default=None, help="Language code or 'auto'")
    p_run.add_argument("--method", type=str, default=None,
                       help="Typer backend (auto, ibus, ydotool, wtype, clipboard, ...)")
    p_run.add_argument("--no-streaming", action="store_true", help="Type all text at the end")
    p_run.set_defaults(func=_cmd_run)

    p_toggle = sub.add_parser("toggle", help="Start/stop recording on the running daemon")
    edge = p_toggle.add_mutually_exclusive_group()
    edge.add_argument("--press", dest="edge", action="store_const", const="press",
                      help="key down, for compositors that also bind the release "
                           "(push-to-talk; see [hotkey] mode)")
    edge.add_argument("--release", dest="edge", action="store_const", const="release",
                      help="key up: ends a held push-to-talk recording")
    p_toggle.set_defaults(func=lambda a: _send(a.edge or "toggle"))
    sub.add_parser("speak", help="Read the selected text (without one: the copied text) aloud, or stop reading "
                   "(bind it to a shortcut; same as the TTS hotkey)"
                   ).set_defaults(func=lambda a: _send("speak"))
    sub.add_parser("cancel", help="Abandon the current dictation: nothing more is typed, nothing is kept"
                   ).set_defaults(func=lambda a: _send("cancel"))

    p_say = sub.add_parser(
        "say", help="Speak to the user: chime, notification, then the text read aloud",
        description="For agents and scripts: `voiceio say --from build-bot 'tests are green'`. "
                    "The daemon waits until you stop dictating (up to ten minutes); without one, "
                    "it speaks here, with a local voice.")
    p_say.add_argument("text", nargs="+", help="what to say")
    p_say.add_argument("--from", dest="sender", default="",
                       help="who is talking, said first and shown as the notification title")
    p_say.add_argument("--urgent", action="store_true",
                       help="the alert chime and an urgent notification")
    p_say.set_defaults(func=_cmd_say)

    p_setup = sub.add_parser("setup", help="Configure voiceio (interactive wizard)")
    p_setup.add_argument("--defaults", action="store_true",
                         help="Non-interactive: the recommended default for all that isn't set yet")
    p_setup.add_argument("--answers", type=str, default=None, metavar="JSON",
                         help="Non-interactive: JSON object of answers; the rest as with --defaults")
    p_setup.add_argument("--yes", "-y", action="store_true",
                         help="With --defaults or --answers: also install missing system packages")
    p_setup.set_defaults(func=_cmd_setup)

    doctor.register(sub)
    replies.register(sub)
    servicecmd.register(sub)
    models.register(sub)
    vocab.register(sub)
    corrections.register(sub)
    learn.register(sub)
    polish.register(sub)
    style.register(sub)
    history.register(sub)
    configcmd.register(sub)
    upgrade.register(sub)

    sub.add_parser("demo", help="Guided tour of the features").set_defaults(
        func=lambda a: __import__("voiceio.demo", fromlist=["run_demo"]).run_demo())
    uninstall.register(sub)

    args = parser.parse_args()
    if args.command in _USER_SCOPED:
        _refuse_sudo(sys.argv[1:])
    if args.command is None:
        # A pre-1.0 systemd unit runs bare `voiceio`; keep it working until
        # `voiceio service install` (or doctor --fix) rewrites it.
        if os.environ.get("INVOCATION_ID") and not sys.stdin.isatty():
            return _cmd_run(p_run.parse_args([]))
        parser.print_help()
        return
    args.func(args)


# Commands that write the user's config, data, IBus files or systemd user
# units, or run the daemon. The rest only talk to the daemon or read.
_USER_SCOPED = frozenset({
    "run", "setup", "doctor", "service", "uninstall", "demo", "learn", "models",
    "vocab", "corrections", "config", "polish", "style",
})


def _refuse_sudo(argv: list[str]) -> None:
    """Exit when run through sudo/doas; warn when logged in as root.

    Privileged steps (doctor --fix, setup) elevate by themselves, so sudo is
    never needed and would set up root's session instead of the user's.
    """
    from voiceio import platform as plat
    if user := plat.sudo_invoker():
        import shlex
        cmd = shlex.join(["voiceio", *argv])
        raise SystemExit(
            "Don't run voiceio with sudo: it would configure root's session instead of "
            f"yours. Run `{cmd}` as {user}; it asks for your password itself when it "
            "needs to install packages.")
    if plat._is_root():
        print("voiceio: running as root, so this uses root's own config and session.",
              file=sys.stderr)


def _cmd_run(args: argparse.Namespace) -> None:
    """Run the voiceio daemon (default command)."""
    import logging
    import signal
    from pathlib import Path

    from voiceio import config, memory
    memory.limit_pools()    # before NumPy and the decoder start threads
    cfg = config.load(path=Path(args.config) if args.config else None)
    if args.verbose:
        cfg.daemon.log_level = "DEBUG"
    if args.model or args.language:
        cfg.model.choose(args.model or "", args.language or "")
    if args.method:
        cfg.output.method = args.method
    if args.no_streaming:
        cfg.output.streaming = False

    # Console: show voiceio messages at configured level (visible in journalctl)
    console = logging.StreamHandler()
    from voiceio.safelog import SafeFormatter, install_thread_hook
    console.setFormatter(SafeFormatter(
        "%(asctime)s %(name)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
    ))
    console.setLevel(getattr(logging, cfg.daemon.log_level))

    # File: always log DEBUG to rotating file
    from voiceio.config import LOG_DIR, LOG_PATH, private_dir
    from logging.handlers import RotatingFileHandler
    private_dir(LOG_DIR)
    # Before the handler opens voiceio.log: the cleanup replaces the file.
    from voiceio import logscrub
    try:
        scrubbed = logscrub.scrub_once()
    except Exception:  # noqa: BLE001 — a cleanup must never stop the daemon
        scrubbed = None
    file_handler = RotatingFileHandler(
        str(LOG_PATH), maxBytes=2_000_000, backupCount=2,
    )
    file_handler.setFormatter(SafeFormatter(
        "%(asctime)s %(name)s %(levelname)s %(message)s",
    ))
    file_handler.setLevel(logging.DEBUG)

    logging.basicConfig(level=logging.DEBUG, handlers=[console, file_handler])
    logging.getLogger("voiceio").setLevel(getattr(logging, cfg.daemon.log_level))
    from voiceio.errorlog import RepeatedErrorNotifier
    logging.getLogger("voiceio").addHandler(RepeatedErrorNotifier())

    log = logging.getLogger("voiceio")
    install_thread_hook(log)
    from voiceio import __version__, platform as plat
    p = plat.detect()
    log.info("=== voiceio v%s startup ===", __version__)
    log.info("Python %s on %s", sys.version.split()[0], sys.platform)
    log.info("Detected: os=%s display=%s desktop=%s", p.os, p.display_server, p.desktop)
    from voiceio.config import CONFIG_PATH as _default_cfg
    log.info("Config: %s", args.config or _default_cfg)
    log.info("Logs: %s", LOG_PATH)
    if scrubbed is not None:
        log.info("Old log cleanup: %s", scrubbed.summary())

    from voiceio import service
    if service.CORRECT_TIMER_PATH.exists():  # pre-1.0 cloud-mining timer
        service.uninstall_correct_timer()
    config.remove_legacy_state()
    from voiceio.app import VoiceIO
    app = VoiceIO(cfg)
    if sys.platform != "win32":
        signal.signal(signal.SIGTERM, lambda *_: app.request_shutdown())
    app.run()


def _cmd_setup(args: argparse.Namespace) -> None:
    """Run setup: interactive wizard by default, or non-interactive for agents."""
    non_interactive = getattr(args, "defaults", False) or getattr(args, "answers", None) is not None
    if non_interactive:
        import json
        answers: dict = {}
        if getattr(args, "answers", None):
            try:
                answers = json.loads(args.answers)
            except json.JSONDecodeError as e:
                print(f"[voiceio-setup] step=validate status=error reason='invalid JSON: {e}'",
                      file=sys.stderr)
                sys.exit(2)
            if not isinstance(answers, dict):
                print("[voiceio-setup] step=validate status=error reason='--answers must be a JSON object'",
                      file=sys.stderr)
                sys.exit(2)
        from voiceio.setup import run_setup_noninteractive
        sys.exit(run_setup_noninteractive(answers, install_deps=getattr(args, "yes", False)))

    from voiceio.setup import run_wizard
    run_wizard()
    from voiceio.report import offer_after_setup
    offer_after_setup()
    from voiceio.hints import hint
    hint("test", "Run 'voiceio doctor --live' to try a quick recording")
    from voiceio.ui import print_repo_line
    print_repo_line()


def _cmd_say(args: argparse.Namespace) -> None:
    from voiceio import announce
    from voiceio.hotkeys.socket_backend import SOCKET_PATH, send_command
    msg = announce.Message(" ".join(" ".join(args.text).split())[:announce.MAX_TEXT],
                           " ".join(args.sender.split()), args.urgent)
    if not msg.text:
        raise SystemExit("nothing to say")
    if SOCKET_PATH.exists() and send_command(announce.encode(msg)):
        return
    if not announce.say_here(msg):
        print("no text-to-speech engine works here: sent the notification only "
              "(voiceio doctor shows why)", file=sys.stderr)


def _send(command: str) -> None:
    """Send a command to the running daemon."""
    from voiceio.hotkeys.socket_backend import send_command
    if not send_command(command):
        print("voiceio daemon is not running. Start it with: voiceio service start "
              "(or `voiceio run` in a terminal)", file=sys.stderr)
        sys.exit(1)


def _cmd_toggle() -> None:
    """The `voiceio-toggle` console script: GNOME shortcuts made before 1.0 call it.
    It is `voiceio toggle`, arguments included, so `--help` prints usage."""
    sys.argv[1:1] = ["toggle"]
    _entry_point()


def _entry_point() -> None:
    """Console-script entry: run the CLI, and leave a crash log behind if it
    dies before logging is configured."""
    from voiceio import control
    if control.send_command_line(sys.argv[1:]):
        return
    try:
        main()
    except (SystemExit, KeyboardInterrupt):
        raise
    except BaseException as e:
        import datetime
        import traceback
        from voiceio.safelog import format_exception
        safe_tb = format_exception(e)
        try:
            from voiceio.config import LOG_DIR, private_dir
            private_dir(LOG_DIR)
            with open(LOG_DIR / "crash.log", "a", encoding="utf-8") as f:
                f.write(f"\n===== {datetime.datetime.now().isoformat()} =====\n"
                        # Program and command only: `voiceio say` takes the text.
                        f"argv: {sys.argv[:2]}\n{safe_tb}")
            print(f"\n[voiceio crashed — traceback in {LOG_DIR / 'crash.log'}]\n"
                  "Report it: voiceio doctor --report", file=sys.stderr)
        except Exception:  # noqa: BLE001 — last resort
            pass
        # The person at the terminal sees the whole message; a service's
        # stderr is the journal.
        print(traceback.format_exc() if sys.stderr.isatty() else safe_tb, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    _entry_point()
