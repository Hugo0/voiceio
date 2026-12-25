"""`voiceio upgrade` — detect how voiceio is installed and upgrade it."""
from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from voiceio.config import PYPI_NAME, REPO_URL
from voiceio.install_env import PYTHON_RANGE

RELEASES_URL = f"{REPO_URL}/releases/latest"
PYPI_JSON_URL = f"https://pypi.org/pypi/{PYPI_NAME}/json"


# PEP 440 public versions (the forms PyPI accepts), normalised spellings
# included; a local part (+abc) is accepted and ignored. The `packaging`
# library is not a dependency of the base install, so this is its ordering
# in miniature: 1.0.dev1 < 1.0a1.dev1 < 1.0a1 < 1.0rc1 < 1.0 < 1.0.post1.
_PEP440 = re.compile(
    r"^v?(?:(?P<epoch>\d+)!)?(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre>a|b|c|rc|alpha|beta|pre|preview)[-_.]?(?P<pre_n>\d*))?"
    r"(?:-(?P<post_implicit>\d+)|[-_.]?(?:post|rev|r)[-_.]?(?P<post_n>\d*))?"
    r"(?:[-_.]?(?P<dev>dev)[-_.]?(?P<dev_n>\d*))?"
    r"(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?$",
    re.IGNORECASE,
)
_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}


def _version_key(version: str) -> tuple | None:
    """A sort key in PEP 440 order (`1.25.0` == `1.25.0.0`, `1.25.0.post1` is
    newer, `1.25.0rc1` older). None for a string that isn't a version: then
    we claim nothing about it."""
    m = _PEP440.match(version.strip())
    if m is None:
        return None
    release = [int(p) for p in m["release"].split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    is_post = m["post_implicit"] is not None or m["post_n"] is not None
    if m["pre"]:
        pre = (_PRE_RANK[m["pre"].lower()], int(m["pre_n"] or 0))
    elif m["dev"] and not is_post:
        pre = (-1, 0)        # 1.0.dev1 sorts before 1.0a1
    else:
        pre = (3, 0)         # a final release
    post = int(m["post_implicit"] or m["post_n"] or 0) if is_post else -1
    dev = int(m["dev_n"] or 0) if m["dev"] else float("inf")
    # The epoch (`1!1.0`) outranks everything else: 1!1.0 > 1.25.0.
    return (int(m["epoch"] or 0), tuple(release), pre, post, dev)


def latest_version(timeout: float = 5.0) -> str | None:
    """Ask PyPI for the newest released version. One HTTPS GET that sends
    nothing about this machine but the version in the User-Agent. Only called
    when the user asks (`voiceio upgrade --check`, `voiceio doctor
    --check-update`); never in the background. None when offline."""
    import json
    import urllib.request

    from voiceio import __version__
    req = urllib.request.Request(PYPI_JSON_URL,
                                 headers={"User-Agent": f"voiceio/{__version__}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 — fixed https URL
            data = json.load(resp)
        version = data["info"]["version"]
    except Exception:  # noqa: BLE001 — offline, proxy, odd JSON: no answer
        return None
    return version if isinstance(version, str) else None


def update_status(current: str, latest: str | None) -> str:
    """One line for the user: up to date, newer available, or unknown."""
    if latest is None:
        return "Could not reach PyPI to check for a newer version."
    cur, new = _version_key(current), _version_key(latest)
    if cur is None or new is None:
        return f"Could not compare versions: you have {current}, PyPI has {latest}."
    if new > cur:
        return f"voiceio {latest} is available (you have {current})."
    return f"voiceio {current} is up to date."


def check_for_update() -> bool:
    """Print the update status and the upgrade command. True if newer exists."""
    from voiceio import __version__
    latest = latest_version()
    print(update_status(__version__, latest))
    cur, new = _version_key(__version__), _version_key(latest or "")
    newer = cur is not None and new is not None and new > cur
    if newer:
        print(f"To upgrade:\n  {detect_install().instructions}")
    return newer


@dataclass(frozen=True)
class InstallMethod:
    kind: str            # "pipx" | "uv-tool" | "deb" | "rpm" | "aur" | "nix" | "source" | "pip"
    command: tuple[str, ...] | None
    instructions: str


def _is_voiceio_checkout(root: Path) -> bool:
    pyproject = root / "pyproject.toml"
    if not ((root / ".git").exists() and pyproject.is_file()):
        return False
    try:
        text = pyproject.read_text(encoding="utf-8")
    except OSError:
        return False
    return f'name = "{PYPI_NAME}"' in text or f"name = '{PYPI_NAME}'" in text


def _packaged_marker(prefix: Path) -> str | None:
    """The package kind build-bundle.sh wrote into a packaged prefix, if any."""
    from voiceio.service import PACKAGED_MARKER
    try:
        return (prefix / PACKAGED_MARKER).read_text().strip() or None
    except OSError:
        return None


def detect_install(prefix: str | Path | None = None,
                   pkg_file: str | Path | None = None,
                   *, pacman_root: Path = Path("/var/lib/pacman/local")) -> InstallMethod:
    """Identify how this voiceio environment was installed."""
    pref = Path(prefix if prefix is not None else sys.prefix).expanduser()
    pref_str = str(pref)
    parts = pref.parts

    if pref_str.startswith("/nix/store"):
        return InstallMethod(
            "nix",
            None,
            "Installed via Nix — update your flake input and rebuild:\n"
            "  nix flake update voiceio && sudo nixos-rebuild switch   # or: home-manager switch",
        )

    if "pipx" in parts:
        cmd = ("pipx", "upgrade", PYPI_NAME)
        return InstallMethod("pipx", cmd, shlex.join(cmd))

    if "uv" in parts and "tools" in parts:
        cmd = ("uv", "tool", "upgrade", PYPI_NAME)
        return InstallMethod("uv-tool", cmd, shlex.join(cmd))

    if _packaged_marker(pref) == "rpm":
        return InstallMethod(
            "rpm",
            None,
            f"Download the latest voiceio-*.x86_64.rpm from {RELEASES_URL}\n"
            "then install it over this package:\n"
            "  sudo dnf install ./voiceio-*.x86_64.rpm"
            "   # openSUSE: sudo zypper install --allow-unsigned-rpm ./voiceio-*.x86_64.rpm",
        )

    if pref_str.startswith(("/opt/voiceio", "/usr/lib/voiceio", "/usr/share/voiceio")):
        if pacman_root.is_dir() and any(pacman_root.glob("voiceio-*")):
            return InstallMethod(
                "aur",
                None,
                "Installed from the AUR — upgrade with your AUR helper (e.g. `yay -Syu voiceio`).",
            )
        return InstallMethod(
            "deb",
            None,
            f"Download the latest voiceio_*.deb from {RELEASES_URL}\n"
            "then install it over this package:\n"
            "  sudo apt install ./voiceio_*.deb",
        )

    pkg = Path(pkg_file if pkg_file is not None else __file__).resolve()
    for parent in pkg.parents:
        if _is_voiceio_checkout(parent):
            return InstallMethod(
                "source",
                None,
                f"Installed from source ({parent}):\n"
                f"  git -C {shlex.quote(str(parent))} pull && uv sync",
            )

    cmd = (sys.executable, "-P", "-m", "pip", "install", "-U", PYPI_NAME)
    return InstallMethod("pip", cmd, shlex.join(cmd))


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("upgrade", help="Show (or run) the right upgrade command for this install")
    p.add_argument("--run", action="store_true",
                   help="Run the upgrade command automatically (for pipx / uv tool / pip)")
    p.add_argument("--check", action="store_true",
                   help="Ask PyPI whether a newer version exists (one request, nothing else sent)")
    p.set_defaults(func=cmd_upgrade)


def cmd_upgrade(args: argparse.Namespace) -> None:
    from voiceio import __version__, install_env
    if install_env.running_ephemeral():
        print(f"voiceio {__version__} is running from an ephemeral uvx cache.\n"
              + install_env.persistent_install_hint())
        return
    if getattr(args, "check", False):
        check_for_update()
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
    after = installed_version()
    if after is None:
        print("\nThe upgrade command finished, but the installed version could not be read. "
              "Check with: voiceio --version")
        return
    old, new = _version_key(__version__), _version_key(after)
    if old is not None and new is not None and new <= old:
        print(f"\nvoiceio is still {after}: nothing newer was installed.")
        if method.kind == "uv-tool":
            print("If it was installed pinned to a release (install.sh --version), uv keeps that "
                  "pin.\nReplace the pin with:\n  " + UV_UNPIN)
        return
    print(f"\nUpgraded voiceio {__version__} -> {after}. "
          "If the daemon is running: voiceio service restart")


# `uv tool upgrade` keeps the requirement the tool was installed with
# (`python-voiceio[desktop,sherpa]==1.24.8`); installing again replaces it.
UV_UNPIN = f"uv tool install --python '{PYTHON_RANGE}' 'python-voiceio[desktop,sherpa]'"


def installed_version() -> str | None:
    """The voiceio version now installed in this environment, read by a fresh
    interpreter (this process still has the old one imported). -P: `-c` would
    put the working directory first on sys.path, and a checkout's egg-info
    there would answer instead of the installed package."""
    code = f"from importlib.metadata import version; print(version({PYPI_NAME!r}))"
    try:
        r = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True,
                           timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    out = r.stdout.strip()
    return out if r.returncode == 0 and out else None
