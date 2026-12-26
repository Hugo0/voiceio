"""`voiceio doctor` — check (and with --fix, repair) every backend."""
from __future__ import annotations

import argparse
import shlex
import sys


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("doctor", help="Check that everything works")
    p.add_argument("--fix", action="store_true", help="Try to fix what is broken")
    p.add_argument("--live", action="store_true",
                   help="Also record from the mic and transcribe it")
    p.add_argument("--selftest", action="store_true",
                   help="Headless first-dictation check, no mic or desktop needed: load the "
                        "model, transcribe a bundled clip, probe the typers")
    p.add_argument("--report", action="store_true",
                   help="Post a short report without names, addresses or paths to the public "
                        "feedback board (shows it and asks first: read it)")
    p.add_argument("--comment", type=str, default="",
                   help="With --report: one line about how it went")
    p.add_argument("--yes", "-y", action="store_true",
                   help="With --report: post without asking (for agents, after asking the user)")
    p.add_argument("--check-update", action="store_true",
                   help="Also ask PyPI whether a newer voiceio exists (off unless you pass this)")
    p.set_defaults(func=_cmd_doctor)


def _is_privileged_cmd(cmd: list[str]) -> bool:
    """True if a fix command runs sudo or pipes a remote install script."""
    joined = " ".join(cmd)
    return "sudo" in cmd or "sudo " in joined or "curl" in joined or "| sh" in joined


def _confirm_privileged(description: str, command_str: str) -> bool:
    """Show the exact privileged command and require an explicit y/N (default N).

    Used for every sudo / remote-script action in `doctor --fix` so nothing
    touches the system or runs as root without the user seeing and approving
    the exact command first.
    """
    print(f"\n  {description} needs to run:")
    print(f"    {command_str}")
    try:
        answer = input("  Run this now? [y/N] ").strip().lower()
    except EOFError:
        answer = ""
    return answer in ("y", "yes")


def _run_privileged(description: str, argv: list[str], timeout: float,
                    cmd_str: str | None = None) -> bool | None:
    """Ask first, then run a root command with sudo, doas or pkexec (see
    platform.privileged_argv), else print it for the user to run as root.

    Returns True when it ran, False when it failed or could not run, None
    when the user declined. Raises nothing.
    """
    import subprocess

    from voiceio import platform as plat
    cmd_str = cmd_str or shlex.join(argv)
    if not _confirm_privileged(description, cmd_str):
        return None
    run_argv = plat.privileged_argv(argv)
    if run_argv is None:
        print(plat.privilege_unavailable_message(argv))
        return False
    try:
        subprocess.run(run_argv, check=True, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        print(f"  Failed: {e} — run the command above manually.")
        return False
    print("  Done.")
    return True


def _cmd_doctor(args: argparse.Namespace) -> None:
    """Run diagnostic health check, offer to fix issues."""
    if getattr(args, "selftest", False):
        clash = [f for f, on in (("--fix", getattr(args, "fix", False)),
                                 ("--live", getattr(args, "live", False))) if on]
        if clash:
            # --selftest is the headless check; --fix and --live need the full
            # doctor (a desktop, a mic). Refuse rather than drop them silently.
            print(f"voiceio doctor: --selftest can't be combined with {' or '.join(clash)}; "
                  f"run them separately (voiceio doctor {' '.join(clash)}).", file=sys.stderr)
            sys.exit(2)
        _cmd_selftest(args)
        return
    if not sys.platform.startswith("linux"):
        print("Note: voiceio targets Linux; other platforms are best-effort.\n",
              file=sys.stderr)
    from voiceio.health import check_health, format_report, format_usage, usage_findings
    from voiceio import config as _config
    report = check_health()
    print(format_report(report))
    print(format_usage(usage_findings()))
    from voiceio import telemetry
    from voiceio.ui import print_repo_line
    if line := telemetry.status_line():
        print(line)
    from voiceio.replies import nudge
    if line := nudge():
        print(f"\n{line}")
    if getattr(args, "check_update", False):
        from voiceio.cli.upgrade import check_for_update
        print()
        check_for_update()
    if args.live:
        from voiceio.setup import run_test
        run_test()

    # Permission probe: nothing voiceio persists should be group/world-readable.
    perm_issues = _config.check_permissions()
    if perm_issues:
        print("\nInsecure file permissions (should be 0600 files / 0700 dirs):")
        for path, mode, expected in perm_issues:
            print(f"  {oct(mode)[2:]:>4} → {oct(expected)[2:]:>4}  {path}")

    # Units and launchers that run voiceio from uv's cache (uvx) or a path
    # that is gone: they work until uv prunes it, then autostart breaks.
    from voiceio import install_env
    stale_paths = install_env.stale_install_paths()
    if stale_paths:
        print(install_env.stale_paths_report(stale_paths))
    elif install_env.running_ephemeral():
        print("\nNote: " + install_env.ephemeral_message())

    # System-dependency preflight: the #1 install funnel killer.
    from voiceio import platform as plat
    missing_deps = plat.check_system_deps()
    dep_cmd = plat.system_deps_install_cmd(missing_deps) if missing_deps else ""
    if missing_deps:
        print("\nMissing system dependencies:")
        for key in missing_deps:
            print(f"  ✗ {plat.dep_label(key)}")
        print(f"\nInstall them all with:\n  {dep_cmd}")

    fixable = [b for b in report.hotkey_backends + report.typer_backends
               if not b.ok and b.fix_cmd]
    app = report.macos_app
    app_fixable = app is not None and (app.rebuild or bool(app.missing))

    if not args.fix:
        if fixable or missing_deps or app_fixable:
            names = ", ".join(b.name for b in fixable)
            if missing_deps:
                names = (names + ", " if names else "") + "system packages"
            if app_fixable:
                names = (names + ", " if names else "") + "voiceio.app"
            print(f"\nRun 'voiceio doctor --fix' to auto-fix: {names}")
        if perm_issues:
            print("Run 'voiceio doctor --fix' to tighten file permissions.")
        from voiceio.hints import hint
        hint("vocab_suggest", "Run 'voiceio vocab suggest' to find names it keeps mishearing")
        healthy = report.all_ok and not perm_issues and not missing_deps and not stale_paths
        if args.report or _offer_report(args, healthy and not report.warnings):
            _share_report(args, report, missing_deps, [p for p, _, _ in perm_issues])
        telemetry.offer()
        print_repo_line()
        sys.exit(0 if healthy else 1)

    # Auto-fix mode
    print("\nAttempting fixes...\n")
    import subprocess

    if missing_deps and dep_cmd:
        if dep_cmd.startswith("sudo "):
            if _run_privileged("Install system packages", dep_cmd.split(), 600,
                               cmd_str=dep_cmd) is None:
                print("  Skipped system packages (declined).")
        else:
            print(f"  Fixing system packages: {dep_cmd}")
            try:
                subprocess.run(dep_cmd.split(), check=True, timeout=600)
                print("  Done.")
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
                print(f"  Failed: {e} — run the command above manually.")

    fixed_any = False

    if perm_issues:
        changed = _config.harden_permissions()
        print(f"  Tightened permissions on {changed} path(s).")
        fixed_any = fixed_any or changed > 0

    for b in report.hotkey_backends + report.typer_backends:
        if not b.ok and b.fix_cmd:
            cmd_str = shlex.join(b.fix_cmd)
            if _is_privileged_cmd(b.fix_cmd):
                ran = _run_privileged(f"Fix {b.name}", b.fix_cmd, 120, cmd_str=cmd_str)
                if ran is None:
                    print(f"  Skipped {b.name} (declined).")
                fixed_any = fixed_any or bool(ran)
                continue
            print(f"  Fixing {b.name}: {cmd_str}")
            try:
                subprocess.run(b.fix_cmd, check=True, timeout=30)
                print("  Done.")
                fixed_any = True
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
                print(f"  Failed: {e}")

    from voiceio import logscrub
    if logscrub.pending():
        from voiceio import pidlock
        if pidlock.daemon_alive(_config.PID_PATH):
            print("  Old log cleanup: runs at the daemon's next start "
                  "(voiceio service restart); it can't while the daemon writes its log.")
        else:
            scrubbed = logscrub.scrub_once(daemon_running=False)
            if scrubbed is not None:
                print(f"  Old log cleanup: {scrubbed.summary()}.")

    if stale_paths and not install_env.running_ephemeral():
        fixed_any = _rewrite_stale_paths(stale_paths) or fixed_any

    if app_fixable:
        fixed_any = _fix_macos_app(app) or fixed_any

    # CLI symlinks
    if not report.cli_in_path:
        print("  Fixing CLI: creating symlinks in ~/.local/bin/")
        try:
            from voiceio.service import install_symlinks
            linked = install_symlinks()
            if linked:
                print(f"  Done, linked: {', '.join(linked)}")
                fixed_any = True
            else:
                print("  Failed: no scripts found to link")
        except Exception as e:
            print(f"  Failed: {e}")

    # IBus-specific fixes
    ibus_broken = [b for b in report.typer_backends
                   if b.name == "ibus" and not b.ok]
    # Only what voiceio itself installs; a missing ibus package or daemon
    # needs the system fix the probe's hint names.
    for b in ibus_broken:
        if install_env.running_ephemeral():
            print("  Skipped the IBus engine: it would point into uv's cache. " + install_env.persistent_install_hint())
            break
        if "component" in b.reason.lower() or "input sources" in b.reason.lower():
            print(f"  Fixing {b.name}: installing the IBus engine and input source")
            try:
                from voiceio.ibus import install
                fixed_any = install.ensure() or fixed_any
                print("  Done.")
            except Exception as e:
                print(f"  Failed: {e}")

    # LLM fixes
    from voiceio.config import load as _load_cfg
    _cfg = _load_cfg()
    if _cfg.llm.enabled:
        from voiceio.llm import OllamaStatus, diagnose_ollama, install_ollama, start_ollama, pull_model
        llm_status, _ = diagnose_ollama(_cfg.llm)
        if llm_status == OllamaStatus.NOT_INSTALLED:
            if sys.platform == "linux":
                if _confirm_privileged(
                    "Install Ollama (local LLM runtime)",
                    "curl -fsSL https://ollama.com/install.sh | sh",
                ):
                    print("  Installing Ollama...")
                    if install_ollama():
                        print("  Done.")
                        fixed_any = True
                    else:
                        print("  Failed. Visit https://ollama.com")
                else:
                    print("  Skipped Ollama install (declined). Manual: https://ollama.com/download")
            else:
                print("  LLM: Install Ollama from https://ollama.com")
        elif llm_status == OllamaStatus.NOT_RUNNING:
            print("  Fixing LLM: starting Ollama...")
            if start_ollama():
                print("  Done.")
                fixed_any = True
            else:
                print("  Failed. Try: ollama serve")
        elif llm_status == OllamaStatus.MODEL_NOT_FOUND:
            model = _cfg.llm.model or "phi3:mini"
            print(f"  Fixing LLM: pulling model '{model}'...")
            if pull_model(model):
                print("  Done.")
                fixed_any = True
            else:
                print(f"  Failed. Try: ollama pull {model}")

    if fixed_any:
        had_keys = _hears_keys(report)
        print("\nRe-checking...")
        report = check_health()
        print(format_report(report))
        if _hears_keys(report) and not had_keys:
            _use_keyboard_access()

    missing_deps = plat.check_system_deps()
    perm_issues = _config.check_permissions()
    stale_paths = install_env.stale_install_paths()
    healthy = (report.all_ok and not perm_issues and not missing_deps and not report.warnings
               and not stale_paths)
    if args.report or _offer_report(args, healthy):
        _share_report(args, report, missing_deps, [p for p, _, _ in perm_issues])
    telemetry.offer()
    print_repo_line()
    sys.exit(0 if report.all_ok and not stale_paths else 1)


def _hears_keys(report) -> bool:
    return any(b.name == "evdev" and b.ok for b in report.hotkey_backends)


def _use_keyboard_access() -> None:
    """Up to 1.33 setup wrote down "socket" where voiceio couldn't read the
    keyboard. Now that it can, that would keep the shortcut dead. Asked,
    because it can also be the user's own choice."""
    from voiceio import config
    cfg = config.load()
    if cfg.hotkey.backend == "socket":
        print('\nYour config says to wait for `voiceio toggle` only (hotkey.backend = "socket").')
        try:
            answer = input(f"  Let voiceio listen for {cfg.hotkey.key} itself? [Y/n] ").strip().lower()
        except EOFError:
            answer = "n"
        if answer not in ("", "y", "yes"):
            print("  Left as it is. To change it later: voiceio config set hotkey.backend auto")
            return
        try:
            config.set_value("hotkey", "backend", "auto")
        except (OSError, ValueError):   # TOMLDecodeError: a layout set_value can't edit
            print(f'  Could not change it. In {config.CONFIG_PATH}, set the hotkey backend to "auto".')
            return
    print("\nvoiceio can hear your shortcut now. Last step: voiceio service restart")


def _cmd_selftest(args: argparse.Namespace) -> None:
    """`doctor --selftest`: exit 0 only if the model loads and the bundled clip
    transcribes. With --report, file a report (shown and confirmed first)."""
    from voiceio import selftest
    print("voiceio selftest (no microphone or desktop needed)\n")
    result = selftest.run()
    print()
    if result.passed:
        print("Model and transcription work. Typing into apps needs your desktop: "
              "press your hotkey in a text field to try it.")
    elif result.failed is not None:
        print(f"Failed stage: {result.failed.name}")
    if getattr(args, "check_update", False):
        from voiceio.cli.upgrade import check_for_update
        print()
        check_for_update()
    selftest.offer_report(result, yes=args.yes, force=args.report, comment=args.comment)
    sys.exit(0 if result.passed else 1)


def _rewrite_stale_paths(stale: list[tuple[str, str, str]]) -> bool:
    """Rewrite each file stale_install_paths() flagged for the running install."""
    from voiceio import service
    whats = " ".join(what for what, _, _ in stale)
    fixed = False
    for label, needed, fix in (
        ("autostart service", "autostart service", service.install_service),
        ("learning service", "learning service", service.refresh_learn_timer),
        ("IBus launcher", "IBus launcher", None),
        ("command links", "command link", service.install_symlinks),
    ):
        if needed not in whats:
            continue
        print(f"  Fixing {label}: pointing it at {service._find_voiceio_bin()}")
        try:
            if fix is None:
                from voiceio.ibus import install
                ok = install.install_component()
            else:
                ok = bool(fix())
        except Exception as e:  # noqa: BLE001 — report, keep fixing the rest
            print(f"  Failed: {e}")
            continue
        print("  Done." if ok else "  Failed: run 'voiceio setup' again.")
        fixed = fixed or ok
    return fixed


def _fix_macos_app(app) -> bool:
    """Rebuild voiceio.app and its agent, or open the System Settings pane
    of the first permission it is missing: only the user can grant it."""
    import subprocess

    from voiceio import service
    if app.rebuild:
        print("  Fixing voiceio.app: building it and pointing the service at it")
        ok = service.install_service()
        print("  Done." if ok else "  Failed: run 'voiceio service install'.")
        return ok
    from voiceio.macos_launcher import ask_permissions
    ask_permissions(app)        # so voiceio is in the list that opens
    p = app.missing[0]
    print(f"  Opening System Settings → Privacy & Security → {p.name}: turn voiceio on, "
          "then run 'voiceio service restart'.")
    try:
        subprocess.run(["open", p.pane], timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"  Failed: {e} — run: open '{p.pane}'")
    return False


def _offer_report(args: argparse.Namespace, healthy: bool) -> bool:
    """After a failed check, in a terminal, ask once whether to share a
    report (default no). The report is still shown before it is posted."""
    from voiceio.report import _ask, _interactive
    if healthy or args.yes or not _interactive():
        return False
    answer = _ask("\nSomething isn't working. Post a report to the public feedback board? "
                  "You'll see it first. [y/N] ")
    return answer.strip().lower() in ("y", "yes")


def _share_report(args: argparse.Namespace, report, missing_deps: list[str],
                  perm_issues: list) -> None:
    from voiceio.errorlog import last_error
    from voiceio.report import _interactive, ask_details, build_report, share
    comment, works = args.comment or "", ""
    if not comment and not args.yes and _interactive():
        comment, works = ask_details()
    try:
        text = build_report(report, missing_deps=missing_deps, perm_issues=perm_issues,
                            comment=comment, works=works, last_error=last_error())
    except Exception as e:  # noqa: BLE001 — the report must not take doctor down
        print(f"\nCould not build the report ({type(e).__name__}); nothing was posted.")
        return
    share(text, yes=args.yes)
