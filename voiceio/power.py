"""Is the machine running on battery? (Linux sysfs, macOS pmset; False elsewhere.)"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

POWER_SUPPLY = Path("/sys/class/power_supply")
_IS_MAC = sys.platform == "darwin"


def on_battery(root: Path | None = None) -> bool:
    """True when the machine has mains supplies and none is online, or lists
    none and its own battery is discharging (some USB-C laptops); Linux
    sysfs, or `root` in its place. On a Mac, when pmset says so. Cheap enough
    to poll every few seconds."""
    if _IS_MAC and root is None:
        return pmset_on_battery(_pmset_batt())
    mains, discharging = [], False
    for supply in (root or POWER_SUPPLY).glob("*"):
        try:
            kind = (supply / "type").read_text().strip()
            if kind == "Mains":
                mains.append((supply / "online").read_text().strip() == "1")
            elif kind == "Battery" and not _of_a_device(supply):
                discharging |= (supply / "status").read_text().strip() == "Discharging"
        except OSError:
            continue
    return not any(mains) if mains else discharging


def _of_a_device(supply: Path) -> bool:
    """A mouse's or headset's battery, not the computer's."""
    try:
        return (supply / "scope").read_text().strip() == "Device"
    except OSError:
        return False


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
