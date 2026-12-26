"""Ydotool text injection backend for Wayland via uinput."""
from __future__ import annotations

import functools
import logging
import os
import shlex
import shutil
import subprocess

from voiceio.backends import ProbeResult
from voiceio.typers import keymap, paste
from voiceio.typers.base import KeystrokeTyper, run_helper

log = logging.getLogger(__name__)

# logind acts on the uaccess tag in 73-seat-late.rules: this must sort before
# it. Up to 1.34 it was a 99- file, whose tag came too late.
UINPUT_UDEV_RULE_PATH = "/etc/udev/rules.d/70-voiceio-uinput.rules"
OLD_UINPUT_UDEV_RULE_PATH = "/etc/udev/rules.d/99-voiceio-uinput.rules"
# Grant the logged-in user access to /dev/uinput without a world-writable
# device. `uaccess` hands the device to the active seat's user via
# systemd-logind; the input-group + MODE 0660 fallback covers non-systemd
# setups. This is the correct, persistent replacement for `chmod 0666`.
UINPUT_UDEV_RULE = 'KERNEL=="uinput", GROUP="input", MODE="0660", TAG+="uaccess"\n'


def uinput_udev_install_cmd() -> list[str]:
    """argv that installs the udev rule and reloads it, as root.

    One root ``sh -c`` so the whole privileged action is visible as one
    string in the consent prompt; platform.privileged_argv swaps the leading
    sudo for doas or pkexec when needed. `mkdir -p` because some distros
    (Gentoo) ship no /etc/udev/rules.d.
    """
    rules_dir = os.path.dirname(UINPUT_UDEV_RULE_PATH)
    script = (
        f"mkdir -p {shlex.quote(rules_dir)} "
        f"&& printf %s {shlex.quote(UINPUT_UDEV_RULE)} > {UINPUT_UDEV_RULE_PATH} "
        f"&& rm -f {OLD_UINPUT_UDEV_RULE_PATH} "
        f"&& modprobe uinput "
        f"&& udevadm control --reload-rules "
        f"&& udevadm trigger /dev/uinput"
    )
    return ["sudo", "sh", "-c", script]


def uinput_manual_instructions() -> str:
    """Human-readable manual alternative to the automated udev-rule install."""
    return (
        f"Create {UINPUT_UDEV_RULE_PATH} containing:\n"
        f"    {UINPUT_UDEV_RULE.strip()}\n"
        "then run: sudo udevadm control --reload-rules && sudo udevadm trigger /dev/uinput\n"
        "(log out/in if access still fails — group membership refreshes on new sessions)"
    )


@functools.lru_cache(maxsize=1)
def _get_ydotool_version() -> tuple[int, ...]:
    """ydotool's major version: (1,) for the 1.x client that talks to
    ydotoold, (0,) for 0.x or when unknown. Cached.

    Upstream 1.0.4 has no ``--version`` ("Unknown command", exit 1), so
    asking for it read every 1.x install as 0.x: deletes went out in 0.x
    syntax (sent as key 0, nothing deleted) and the probe skipped the
    ydotoold check. Its ``help`` needs no daemon and names YDOTOOL_SOCKET,
    which 0.x never had. ``--version`` is still read first, for builds
    that do answer it.
    """
    try:
        result = subprocess.run(
            ["ydotool", "--version"], capture_output=True, text=True, timeout=2,
        )
        if result.returncode == 0:
            # e.g. "ydotool 1.0.4"
            parts = result.stdout.strip().split()[-1].split(".")
            return tuple(int(p) for p in parts)
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        pass
    try:
        result = subprocess.run(
            ["ydotool", "help"], capture_output=True, text=True, timeout=2,
        )
        if "YDOTOOL_SOCKET" in (result.stdout or "") + (result.stderr or ""):
            return (1,)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return (0,)


def _needs_daemon() -> bool:
    """v1.x needs ydotoold, v0.x talks to /dev/uinput directly."""
    return _get_ydotool_version() >= (1,)


def ydotoold_running() -> bool:
    """Check if the ydotoold daemon is running."""
    try:
        result = subprocess.run(["pgrep", "-x", "ydotoold"], capture_output=True, timeout=2)
        return result.returncode == 0
    except FileNotFoundError:
        return True  # can't check, assume ok
    except subprocess.TimeoutExpired:
        return False


_UNIT_DIRS = (("--user", ("/usr/lib/systemd/user", "/etc/systemd/user")),
              ("", ("/usr/lib/systemd/system", "/lib/systemd/system", "/etc/systemd/system")))


def _daemon_command() -> list[str]:
    """What starts ydotoold now and at every login: the service its package
    brings. [] without one. (`sudo ydotoold` runs until it is stopped, so
    `doctor --fix` waited for it and then called it a failure.)"""
    for scope, folders in _UNIT_DIRS:
        for folder in folders:
            for unit in ("ydotool.service", "ydotoold.service"):
                if os.path.exists(os.path.join(folder, unit)):
                    return [*([] if scope else ["sudo"]), "systemctl", *([scope] if scope else []),
                            "enable", "--now", unit]
    return []


def usable() -> bool:
    """ydotool is installed and can reach its keyboard: ydotoold for 1.x,
    /dev/uinput for 0.x. An installed client alone types nothing."""
    if not shutil.which("ydotool"):
        return False
    return ydotoold_running() if _needs_daemon() else _has_uinput_access()


def _has_uinput_access() -> bool:
    """Check if current user can write to /dev/uinput."""
    try:
        return os.access("/dev/uinput", os.W_OK)
    except OSError:
        return False


class YdotoolTyper(KeystrokeTyper):
    """Type text via ydotool (Wayland, needs uinput access)."""

    name = "ydotool"

    def probe(self) -> ProbeResult:
        if not shutil.which("ydotool"):
            from voiceio.platform import pkg_install
            return ProbeResult(ok=False, reason="ydotool not installed",
                               fix_hint=pkg_install("ydotool"))

        if _needs_daemon():
            # v1.x: needs ydotoold running
            if not ydotoold_running():
                command = _daemon_command()
                return ProbeResult(
                    ok=False,
                    reason="ydotoold daemon not running",
                    fix_hint=" ".join(command) or "start ydotoold when you log in (it needs access "
                    "to /dev/uinput; see https://github.com/ReimuNotMoe/ydotool)",
                    fix_cmd=command,
                )
        else:
            # v0.x: needs /dev/uinput write access
            if not _has_uinput_access():
                from voiceio.platform import is_nixos
                if is_nixos():
                    # /etc/udev is generated from configuration.nix; writing
                    # a rule imperatively fails.
                    return ProbeResult(
                        ok=False,
                        reason="No write access to /dev/uinput",
                        fix_hint=(
                            "in configuration.nix: hardware.uinput.enable = true; "
                            'and add "uinput" to your user\'s extraGroups, then rebuild'
                        ),
                    )
                return ProbeResult(
                    ok=False,
                    reason="No write access to /dev/uinput",
                    fix_hint=(
                        f"install udev rule {UINPUT_UDEV_RULE_PATH} (persistent, "
                        "no world-writable device) — manual: "
                        + uinput_manual_instructions()
                    ),
                    fix_cmd=uinput_udev_install_cmd(),
                )
            # 0.x pastes everything (see _type), so it needs a copy tool;
            # looked up again each probe, so installing one is picked up.
            clipboard = self._clipboard_typer()
            clipboard.reset_tools()
            if not clipboard.probe().ok:
                from voiceio.platform import pkg_install
                return ProbeResult(
                    ok=False,
                    reason="ydotool 0.x needs wl-clipboard to paste (it would put "
                           "the text in its command line)",
                    fix_hint=pkg_install("wl-clipboard") + " — or upgrade to ydotool 1.x",
                )

        return ProbeResult(ok=True)

    def __init__(self, platform=None, **options) -> None:
        self._v1 = _get_ydotool_version() >= (1,)
        self._platform = platform
        self._options = options   # typer_options(): for the clipboard route
        self._clipboard = None

    def _type(self, text: str) -> None:
        if not self._v1:
            # 0.x takes the text only as arguments, and argv is readable by
            # every user in /proc and lands in a failed call's exception.
            # Paste it instead: the copy tool reads it from stdin, ydotool
            # presses only the paste chord.
            self._paste(text, "ydotool 0.x types only from argv")
            return
        if not keymap.ydotool_can_type(text):
            # ydotool presses keys by US-QWERTY position from an ASCII table:
            # "é" becomes garbage keycodes and "y" a "z" on a German layout.
            # Paste such text instead, with the same ydotool for the chord.
            self._paste(text, "ydotool cannot type this text on this keymap")
            return
        # 1.x: no --delay (an unknown option there, and its value got
        # typed: "10abc"); stdin, where escapes are off by default (argv
        # would turn a literal backslash-n into Return) and the text stays
        # out of argv.
        run_helper(["ydotool", "type", "--key-delay", "2", "--escape", "0",
                    "--file", "-"], "type", input=text.encode())

    def _clipboard_typer(self):
        if self._clipboard is None:
            from voiceio.typers.clipboard import ClipboardTyper
            self._clipboard = ClipboardTyper(self._platform, paste_tool="ydotool",
                                             **self._options)
        return self._clipboard

    def can_paste(self) -> bool:
        """Text this keyboard layout can't type (often all of it, on a layout
        other than US) is pasted: without a copy tool it goes nowhere."""
        return self._clipboard_typer().probe().ok

    def _paste(self, text: str, why: str) -> None:
        clipboard = self._clipboard_typer()
        if not self.can_paste():
            from voiceio.typers.base import HelperError
            raise HelperError("ydotool", "type (no clipboard tool to paste with)", 1)
        log.debug("%s, pasting it", why)
        clipboard._type(text)

    def _delete(self, n: int) -> None:
        run_helper(paste.backspace_command("ydotool", n, ydotool_v1=self._v1), "delete")
