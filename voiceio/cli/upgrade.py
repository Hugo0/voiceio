"""`voiceio upgrade` — detect how voiceio is installed and upgrade it."""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from voiceio.config import PYPI_NAME

RELEASES_URL = "https://github.com/Hugo0/voiceio/releases/latest"


@dataclass(frozen=True)
class InstallMethod:
    kind: str            # "pipx" | "uv-tool" | "deb" | "source" | "pip"
    command: tuple[str, ...] | None
    instructions: str


def detect_install(prefix: str | Path | None = None,
                   pkg_file: str | Path | None = None) -> InstallMethod:
    """Identify how this voiceio environment was installed."""
    pref = Path(prefix if prefix is not None else sys.prefix).expanduser()
    pref_str = str(pref)
    parts = pref.parts

    if "pipx" in parts:
        cmd = ("pipx", "upgrade", PYPI_NAME)
        return InstallMethod("pipx", cmd, shlex.join(cmd))

    if "uv" in parts and "tools" in parts:
        cmd = ("uv", "tool", "upgrade", PYPI_NAME)
        return InstallMethod("uv-tool", cmd, shlex.join(cmd))

    if pref_str.startswith(("/opt/voiceio", "/usr/lib/voiceio", "/usr/share/voiceio")):
        return InstallMethod(
            "deb",
            None,
            f"Download the latest voiceio_*.deb from {RELEASES_URL}\n"
            "then install it over this package:\n"
            "  sudo apt install ./voiceio_*.deb",
        )

    pkg = Path(pkg_file if pkg_file is not None else __file__).resolve()
    for parent in pkg.parents:
        if (parent / ".git").exists() and (parent / "pyproject.toml").is_file():
            return InstallMethod(
                "source",
                None,
                f"Installed from source ({parent}):\n"
                f"  git -C {shlex.quote(str(parent))} pull && uv sync",
            )

    cmd = (sys.executable, "-m", "pip", "install", "-U", PYPI_NAME)
    return InstallMethod("pip", cmd, shlex.join(cmd))


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("upgrade", help="Show (or run) the right upgrade command for this install")
    p.add_argument("--run", action="store_true",
                   help="Run the upgrade command automatically (for pipx / uv tool / pip)")
    p.set_defaults(func=cmd_upgrade)


def cmd_upgrade(args: argparse.Namespace) -> None:
    from voiceio import __version__, install_env
    if install_env.running_ephemeral():
        print(f"voiceio {__version__} is running from an ephemeral uvx cache.\n"
              + install_env.persistent_install_hint())
        return
    method = detect_install()
    print(f"voiceio {__version__} ({method.kind} install)")
    if not args.run:
        print(f"\nTo upgrade:\n  {method.instructions}")
        if method.command is not None:
            print("\nOr run: voiceio upgrade --run")
        return
    if method.command is None:
        print(f"\nCannot auto-run upgrade for a {method.kind} install:\n  {method.instructions}")
        return
    print(f"Running: {method.instructions}", flush=True)
    rc = subprocess.run(list(method.command)).returncode
    if rc != 0:
        raise SystemExit(rc)
    print("\nUpgrade complete. If the daemon is running: voiceio service restart")
