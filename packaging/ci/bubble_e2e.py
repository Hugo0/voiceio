"""Show the real recording bubble on headless sway and check its promises.

Run by typing-e2e.sh with a compositor up and voiceio importable:

    packaging/ci/typing-e2e.sh bubble

Two terminals, one above the other, with the focus on the upper one; the
bubble appears over the lower one. It must be seen, leave the focus alone, let
a click through to the window below it, and be gone when idle.

Needs sway, foot, grim, and a python3 with PyGObject, pycairo and
gtk4-layer-shell. BUBBLE_E2E_SHOTS=<dir> keeps the screenshots (PNG).
Exit status 0 only if every check held.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from voiceio import bubble

WIDTH, HEIGHT = 1280, 800
WAIT_SECS = 20.0


def sway(*args: str):
    return json.loads(subprocess.run(["swaymsg", "-r", *args], check=True,
                                     capture_output=True, text=True).stdout)


def focused(node: dict | None = None) -> str:
    """app_id of the focused window."""
    node = node or sway("-t", "get_tree")
    if node.get("focused"):
        return node.get("app_id") or ""
    return next(filter(None, map(focused, node["nodes"])), "") if node["nodes"] else ""


def until(what: str, check):
    deadline = time.monotonic() + WAIT_SECS
    while not (got := check()):
        if time.monotonic() > deadline:
            sys.exit(f"FAIL  {what}")
        time.sleep(0.1)
    print(f"ok    {what}", flush=True)
    return got


def screen() -> bytes:
    """The screen's pixels, three bytes each."""
    shot = subprocess.run(["grim", "-t", "ppm", "-"], check=True, capture_output=True).stdout
    return shot[-WIDTH * HEIGHT * 3:]


def keep(name: str) -> None:
    if shots := os.environ.get("BUBBLE_E2E_SHOTS"):
        subprocess.run(["grim", str(Path(shots) / f"{name}.png")], check=True)


def changed(before: bytes, after: bytes) -> tuple[int, int, int, int] | None:
    """Left, top, right, bottom of what differs between two screens."""
    row = WIDTH * 3
    rows = [y for y in range(HEIGHT) if before[y * row:(y + 1) * row] != after[y * row:(y + 1) * row]]
    if not rows:
        return None
    columns = [x for y in rows for x in range(WIDTH)
               if before[y * row + x * 3:y * row + x * 3 + 3] != after[y * row + x * 3:y * row + x * 3 + 3]]
    return min(columns), rows[0], max(columns), rows[-1]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="      %(message)s")
    terminals = []
    try:
        for name in ("upper", "lower"):
            terminals.append(subprocess.Popen(["foot", "--app-id", name, "cat"], stderr=subprocess.DEVNULL))
            until(f"the {name} window opened", lambda name=name: focused() == name)
            sway("splitv")
        sway('[app_id="upper"] focus')
        time.sleep(0.5)
        empty = screen()

        bubble.start(show_text=True)
        if bubble._proc is None:
            sys.exit("FAIL  the bubble did not start")
        bubble.show("recording")
        box = until("the bubble is on the screen", lambda: changed(empty, screen()))
        bubble.set_text("these are the words I am saying right now")
        wide = until("the words make it wider",
                     lambda: (b := changed(empty, screen())) and b[2] - b[0] > box[2] - box[0] and b)
        keep("recording")
        left, top, right, bottom = wide
        print(f"      at {wide}", flush=True)
        if not (top > HEIGHT // 2 and bottom < HEIGHT and abs((left + right) // 2 - WIDTH // 2) < 20):
            sys.exit("FAIL  the bubble is not at the bottom, in the middle")
        if focused() != "upper":
            sys.exit(f"FAIL  the bubble moved the focus to {focused()!r}")
        print("ok    the focus stayed where it was", flush=True)

        sway("seat", "-", "cursor", "set", str((left + right) // 2), str((top + bottom) // 2))
        sway("seat", "-", "cursor", "press", "button1")
        sway("seat", "-", "cursor", "release", "button1")
        until("a click goes through to the window below", lambda: focused() == "lower")

        bubble.show("processing")
        time.sleep(0.5)
        keep("processing")
        bubble.show("idle")
        sway('[app_id="upper"] focus')
        # Only its own place: the pointer now rests there, drawn or not.
        until("it is gone when idle", lambda: not (b := changed(empty, screen()))
              or b[2] - b[0] < 40 and b[3] - b[1] < 40)
        proc = bubble._proc
        bubble.stop()
        if proc.returncode != 0:
            sys.exit(f"FAIL  the helper exited with {proc.returncode}")
        print("ok    it quits when told to", flush=True)
    finally:
        bubble.stop()
        for terminal in terminals:
            terminal.kill()


if __name__ == "__main__":
    main()
