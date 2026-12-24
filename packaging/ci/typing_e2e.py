"""Type into a real window with each typer backend and read back what arrived.

Run by typing-e2e.sh inside a headless display server (Xvfb, or headless
sway), with voiceio importable:

    python packaging/ci/typing_e2e.py x11      # xdotool, clipboard, auto
    python packaging/ci/typing_e2e.py wayland  # wtype, clipboard, auto

Each case opens a fresh target window (typing_target.py), selects the backend
the way the daemon does (typers.chain.select with the default config's
options), types through TyperManager.type_with_fallback (the call that types a
finished transcript), then corrects a word with delete_chars + type_text (what
streaming does), and requires the window to hold exactly the expected text.
The backend that actually typed is printed too: a runtime fallback to another
backend is reported, and fails the case unless it is listed as expected.

On Wayland it also presses keys on a real (uinput) keyboard while the evdev
hotkey listens, and requires that corrections stop after the user's own key
and only then. Needs write access to /dev/uinput and read access to the new
/dev/input node, so only with TYPING_E2E_KEYS=1.

Exit status 0 only if every case matched.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE / "typing_target.py"
# The target is standard library + tkinter: the system interpreter has
# python3-tk, a CI setup-python build may not.
TARGET_PY = os.environ.get("TYPING_TARGET_PYTHON", "/usr/bin/python3")

# ASCII letters, digits, shell-special punctuation, a leading dash (argv
# parsing), accented Latin, an em dash and CJK: nothing here is on a US
# keymap past the ASCII, so keystroke typers must remap keys for it.
TEXT = ("-n Hello, world! It's 3:45 p.m. (e.g. #1 & 50% off) "
        "\"quotes\" $HOME `tick` a/b\\c ~ café, niño, über — 中文")
# Streaming correction: type a wrong tail, take it back, type the right one.
TYPO, FIX = " wrold", " world"

WAIT_SECS = 20.0


class _FakeIBus:
    """TyperManager needs an IBus session only for the IBus typer."""

    def claim(self, rid):
        pass

    def release(self, rid):
        pass


def _start_target(leg: str, out: Path) -> subprocess.Popen:
    for p in (out, Path(f"{out}.ready")):
        p.unlink(missing_ok=True)
    if leg == "x11":
        argv = [TARGET_PY, str(TARGET), "tk", str(out)]
    else:
        # foot's app-id is "foot": voiceio.focus sees a terminal there and
        # pastes with terminal_paste_keys (ctrl+shift+v).
        argv = ["foot", "--app-id", "foot", "--", TARGET_PY, str(TARGET), "tty", str(out)]
    proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.monotonic() + WAIT_SECS
    while not Path(f"{out}.ready").exists():
        if proc.poll() is not None:
            raise RuntimeError(f"target exited {proc.returncode}: "
                               f"{proc.stderr.read().decode(errors='replace')[-2000:]}")
        if time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError("target window never got focus")
        time.sleep(0.05)
    time.sleep(0.3)   # let the compositor settle focus on the new surface
    return proc


def _stop_target(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _read_until(out: Path, want: str) -> str:
    """The target's text once it equals ``want``, or whatever it holds when
    it stopped changing for 2 s (or WAIT_SECS ran out)."""
    deadline = time.monotonic() + WAIT_SECS
    last, stable_since = None, time.monotonic()
    while time.monotonic() < deadline:
        got = out.read_text(encoding="utf-8") if out.exists() else ""
        if got == want:
            return got
        if got != last:
            last, stable_since = got, time.monotonic()
        elif time.monotonic() - stable_since > 2.0:
            return got
        time.sleep(0.05)
    return last or ""


def _diff(want: str, got: str) -> str:
    i = next((k for k, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
    return (f"first difference at char {i}: want {want[i:i + 12]!r}, got {got[i:i + 12]!r}"
            f" (want {len(want)} chars, got {len(got)})")


def _known_drop(backend: str, want: str, got: str) -> bool:
    """xdotool types a character missing from the keymap by binding it to a
    spare keycode and unbinding it right after; an app that reads the key
    event after the unbind sees no character. Measured at about 1 lost
    non-ASCII character in 400 (Tk on Xvfb; far more under CPU starvation),
    and a longer --delay did not stop it. Accept exactly that: ``got`` is
    ``want`` with some non-ASCII characters missing, nothing else changed.
    ASCII, on every keymap, must arrive exactly."""
    if backend != "xdotool":
        return False
    j = 0
    for c in want:
        if j < len(got) and got[j] == c:
            j += 1
        elif c.isascii():
            return False
    return j == len(got)


def _manager(platform, typer, options):
    from voiceio.typers.manager import TyperManager
    return TyperManager(
        platform, typer, ibus=_FakeIBus(), method="auto", auto_fallback=True,
        lock=threading.Lock(), is_idle=lambda: True, state=lambda: "idle",
        shutdown=threading.Event(), options=options,
    )


def run_case(leg: str, backend: str | None, expect: str, work: Path) -> bool:
    from voiceio import platform as plat
    from voiceio.config import Config
    from voiceio.typers import chain, paste, typer_options

    label = backend or "auto"
    options = typer_options(Config())
    platform = plat.redetect()
    typer = chain.select(platform, backend, **options)
    if typer.name != expect:
        print(f"FAIL {leg}/{label}: selected {typer.name}, expected {expect}")
        return False

    out = work / f"{leg}-{label}.txt"
    proc = _start_target(leg, out)
    try:
        paste._focus_cache = (float("-inf"), False)   # a new window has focus
        mgr = _manager(platform, typer, options)
        mgr.type_with_fallback(TEXT)
        got = _read_until(out, TEXT)
        typed_by = mgr.typer.name
        ok = typed_by == expect and (got == TEXT or _known_drop(typed_by, TEXT, got))
        detail = ""
        if got != TEXT:
            detail = f"; {_diff(TEXT, got)}"
            if ok:
                lost = "".join(c for c in TEXT if TEXT.count(c) != got.count(c))
                detail += f" (KNOWN: {typed_by} dropped non-keymap {lost!r})"
        if typed_by != expect:
            detail += f"; fell back {expect} -> {typed_by}"
        if ok:
            # ASCII only, exact: what is there now, plus the corrected word.
            base = got
            mgr.typer.type_text(TYPO)
            _read_until(out, base + TYPO)
            mgr.typer.delete_chars(len(TYPO))
            _read_until(out, base)
            mgr.typer.type_text(FIX)
            got = _read_until(out, base + FIX)
            if got != base + FIX:
                ok = False
                detail += f"; correction: {_diff(base + FIX, got)}"
    finally:
        _stop_target(proc)
    print(f"{'PASS' if ok else 'FAIL'} {leg}/{label} (typed by {typed_by}): "
          f"{len(TEXT)} chars{detail}")
    return ok


def run_key_cases(work: Path) -> list[bool]:
    """The keyboard is the kernel's own, the listener, typer, focus probe and
    control socket are voiceio's; only the drafts are made up. Headless sway
    does not read the keyboard, so what a key would type, wtype types."""
    from evdev import UInput
    from evdev import ecodes as e

    from voiceio import platform as plat
    from voiceio.config import Config
    from voiceio.display import TypedText
    from voiceio.hotkeys.evdev import EvdevHotkey
    from voiceio.hotkeys.socket_backend import SocketHotkey, send_command
    from voiceio.typers import chain, typer_options

    def press(keyboard, *codes):
        for value, order in ((1, codes), (0, codes[::-1])):
            for code in order:
                keyboard.write(e.EV_KEY, code, value)
                keyboard.syn()
        time.sleep(0.3)     # the listener's thread

    wrong, right = "the red fax jumps", "the red fox jumps over"
    toggled = threading.Event()
    keys = {e.EV_KEY: [*range(1, 128)]}
    results = []
    with (UInput(keys, name="Test Keyboard") as user,
          UInput(keys, name="ydotoold virtual device") as injector):
        time.sleep(1)       # udev sets the nodes' permissions
        evdev, sock = EvdevHotkey(), SocketHotkey()
        evdev.start("ctrl+alt+v", lambda: None)
        sock.start("ctrl+alt+v", toggled.set)
        try:
            for label, act, want in (
                ("no key", lambda typer: None, right),
                ("an injector's key", lambda typer: press(injector, e.KEY_X), right),
                ("a letter", lambda typer: (press(user, e.KEY_X), typer.type_text("x")),
                 "the red fax jumpsx over"),
                ("an arrow", lambda typer: press(user, e.KEY_LEFT), "the red fax jumps over"),
                ("Alt+D runs `voiceio toggle`",
                 lambda typer: (press(user, e.KEY_LEFTALT, e.KEY_D), send_command("toggle"),
                                toggled.wait(5)), right),
            ):
                out = work / "keys.txt"
                proc = _start_target("wayland", out)
                try:
                    typer = chain.select(plat.redetect(), "wtype", **typer_options(Config()))
                    display = TypedText(typer)
                    display.apply(wrong)
                    display.apply(wrong)
                    _read_until(out, wrong)
                    act(typer)
                    display.apply(right, final=True)
                    got = _read_until(out, want)
                finally:
                    _stop_target(proc)
                ok = got == want
                results.append(ok)
                print(f"{'PASS' if ok else 'FAIL'} wayland/keys, {label}: {got!r}"
                      + ("" if ok else f", want {want!r}"))
        finally:
            sock.stop()
            evdev.stop()
    return results


def run_x11_watcher_case(work: Path) -> list[bool]:
    """xdotool's own keys must not end corrections (the user's do:
    tests/test_x11_keys.py)."""
    from voiceio import platform as plat
    from voiceio.config import Config
    from voiceio.display import TypedText
    from voiceio.hotkeys import activity
    from voiceio.hotkeys.x11_keys import X11Keys
    from voiceio.typers import chain, typer_options

    wrong, right = "the red fax jumps", "the red fox jumps over"
    out = work / "keys.txt"
    proc = _start_target("x11", out)
    watcher = X11Keys(lambda: ["ctrl+alt+v"])
    try:
        watcher.start()
        assert watcher.ready.wait(5), "no XInput2"
        display = TypedText(chain.select(plat.redetect(), "xdotool", **typer_options(Config())))
        t0 = time.monotonic()
        display.apply(wrong)
        display.apply(wrong)
        _read_until(out, wrong)
        display.apply(right, final=True)
        got = _read_until(out, right)
        time.sleep(0.5)
        alive, typed = watcher._thread.is_alive(), activity.typed_since(t0)
    finally:
        watcher.stop()
        _stop_target(proc)
    ok = got == right and alive and typed is False
    print(f"{'PASS' if ok else 'FAIL'} x11/keys, only xdotool's: {got!r}, watching {alive}, typed {typed}")
    return [ok]


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("x11", "wayland"):
        print(__doc__, file=sys.stderr)
        return 2
    leg = sys.argv[1]
    if os.environ.get("TYPING_E2E_DEBUG"):
        import logging
        logging.basicConfig(level=logging.DEBUG, format="%(name)s: %(message)s")
    work = Path(os.environ.get("TYPING_E2E_DIR", "/tmp/voiceio-typing-e2e"))
    work.mkdir(parents=True, exist_ok=True)

    if leg == "x11":
        os.environ["XDG_SESSION_TYPE"] = "x11"
        os.environ.pop("WAYLAND_DISPLAY", None)
        cases = [("xdotool", "xdotool"), ("clipboard", "clipboard"), (None, "xdotool")]
        tools = ("xdotool", "xclip")
    else:
        os.environ["XDG_SESSION_TYPE"] = "wayland"
        os.environ["XDG_CURRENT_DESKTOP"] = "sway"
        os.environ.pop("DISPLAY", None)
        cases = [("wtype", "wtype"), ("clipboard", "clipboard"), (None, "wtype")]
        tools = ("wtype", "wl-copy", "foot", "swaymsg")
    # IBus and fcitx are not under test (no IM daemon here); keep them out of
    # the automatic chain even if the runner's env names one.
    for var in ("XMODIFIERS", "GTK_IM_MODULE", "QT_IM_MODULE"):
        os.environ.pop(var, None)
    missing = [t for t in tools if not shutil.which(t)]
    if missing:
        print(f"FAIL {leg}: missing tools: {', '.join(missing)}")
        return 1

    results = []
    for backend, expect in cases:
        try:
            results.append(run_case(leg, backend, expect, work))
        except Exception as e:  # noqa: BLE001 - report and run the next case
            print(f"FAIL {leg}/{backend or 'auto'}: {type(e).__name__}: {e}")
            results.append(False)
    if leg == "x11" or os.environ.get("TYPING_E2E_KEYS"):
        try:
            results += run_x11_watcher_case(work) if leg == "x11" else run_key_cases(work)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {leg}/keys: {type(e).__name__}: {e}")
            results.append(False)
    print(f"{leg}: {sum(results)}/{len(results)} cases passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
