"""Is the machine running on battery (Linux sysfs, macOS pmset; False
elsewhere), and how long has it slept?"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

POWER_SUPPLY = Path("/sys/class/power_supply")
_IS_MAC = sys.platform == "darwin"


def on_battery(root: Path | None = None) -> bool:
    """True when the machine has mains supplies and none is online (Linux
    sysfs, or `root` in its place), or when pmset says the Mac runs on its
    battery. Cheap enough to poll every few seconds."""
    if _IS_MAC and root is None:
        return pmset_on_battery(_pmset_batt())
    mains = []
    for supply in (root or POWER_SUPPLY).glob("*"):
        try:
            if (supply / "type").read_text().strip() == "Mains":
                mains.append((supply / "online").read_text().strip() == "1")
        except OSError:
            continue
    return bool(mains) and not any(mains)


def asleep_secs() -> float:
    """How long this machine has slept since it booted: a value that grew says
    that it was suspended in between. time.monotonic() stands still in a suspend
    on Linux and macOS; the clock it is compared with does not. 0 where there
    is no such clock (Windows, whose monotonic clock runs on)."""
    # macOS has no CLOCK_BOOTTIME, but its CLOCK_MONOTONIC counts sleep:
    # Python's time.monotonic() is another clock there (mach_absolute_time).
    clock = getattr(time, "CLOCK_MONOTONIC" if _IS_MAC else "CLOCK_BOOTTIME", None)
    return time.clock_gettime(clock) - time.monotonic() if clock is not None else 0.0


def _pmset_batt() -> str | None:
    try:
        done = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def pmset_on_battery(out: str | None) -> bool:
    """`pmset -g batt` starts "Now drawing from 'AC Power'" (or 'Battery
    Power', 'UPS Power'). Unreadable counts as mains, like a Linux machine
    that lists no supplies."""
    m = re.search(r"drawing from '([^']+)'", out or "")
    return m is not None and m[1] != "AC Power"
