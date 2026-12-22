"""Where the sockets, locks and state files of a running voiceio live.

$XDG_RUNTIME_DIR, or the same folder found by its usual path when a caller's
environment lacks the variable (an IBus-spawned engine, ssh, cron). Without
either (macOS, no systemd): voiceio's own state folder. Never /tmp: another
user there can bind the socket's name first and be sent the dictated text, or
send commands. Standard library only, and no voiceio imports: the IBus engine
runs under the distro's python3, which may be older than voiceio's.
"""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path


def is_private(d: Path) -> bool:
    """A real folder of this user that nobody else can enter."""
    try:
        st = os.lstat(d)
    except OSError:
        return False
    return (stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid()
            and not stat.S_IMODE(st.st_mode) & 0o077)


def _state_dir() -> Path:
    # The same folder as config.LOG_DIR.
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "voiceio" / "logs"
    value = os.environ.get("XDG_STATE_HOME", "")
    base = Path(value) if os.path.isabs(value) else Path.home() / ".local" / "state"
    return base / "voiceio"


def find() -> Path:
    value = os.environ.get("XDG_RUNTIME_DIR", "")
    if os.path.isabs(value):
        return Path(value)
    if sys.platform == "linux":
        usual = Path(f"/run/user/{os.getuid()}")
        if is_private(usual):
            return usual
    return _state_dir()


def ensure(d: Path) -> Path:
    """`d`, created 0700 (missing parents too) if it isn't there."""
    missing, p = [], d
    while not p.exists() and p.parent != p:
        missing.append(p)
        p = p.parent
    for p in reversed(missing):
        p.mkdir(mode=0o700, exist_ok=True)
    return d
