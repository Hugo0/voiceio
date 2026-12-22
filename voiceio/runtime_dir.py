"""Where the sockets, locks and state files of a running voiceio live.

$XDG_RUNTIME_DIR, or the same folder found by its usual path when a caller's
environment lacks the variable (an IBus-spawned engine, ssh, cron). Without
either (macOS, no systemd): voiceio's own state folder. Never /tmp: another
user there can bind the socket's name first and be sent the dictated text, or
send commands. Standard library only, and no voiceio imports: the IBus engine
runs under the distro's python3, which may be older than voiceio's. pathlib
only where a Path is asked for: `voiceio toggle` runs on every key press.
"""
from __future__ import annotations

import os
import stat
import sys

TYPE_CHECKING = False
if TYPE_CHECKING:
    from pathlib import Path


def is_private(d: Path | str) -> bool:
    """A real folder of this user that nobody else can enter."""
    try:
        st = os.lstat(d)
    except OSError:
        return False
    return (stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid()
            and not stat.S_IMODE(st.st_mode) & 0o077)


def _state_dir() -> str:
    # The same folder as config.LOG_DIR.
    home = os.path.expanduser("~")
    if sys.platform == "win32":
        return os.path.join(os.environ.get("LOCALAPPDATA", home), "voiceio", "logs")
    value = os.environ.get("XDG_STATE_HOME", "")
    base = value if os.path.isabs(value) else os.path.join(home, ".local", "state")
    return os.path.join(base, "voiceio")


def folder() -> str:
    value = os.environ.get("XDG_RUNTIME_DIR", "")
    if os.path.isabs(value):
        return value
    if sys.platform == "linux":
        usual = f"/run/user/{os.getuid()}"
        if is_private(usual):
            return usual
    return _state_dir()


def find() -> Path:
    """folder(), as a Path."""
    from pathlib import Path
    return Path(folder())


def ensure(d: Path) -> Path:
    """`d`, created 0700 (missing parents too) if it isn't there."""
    missing, p = [], d
    while not p.exists() and p.parent != p:
        missing.append(p)
        p = p.parent
    for p in reversed(missing):
        p.mkdir(mode=0o700, exist_ok=True)
    return d
