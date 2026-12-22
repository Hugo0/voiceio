#!/usr/bin/env python3
"""A text field that writes what it receives to a file: the window the typing
end-to-end test (typing_e2e.py) types into.

    typing_target.py tk OUT     a Tk Text widget (X11); Ctrl+V pastes the
                                CLIPBOARD selection like any toolkit
    typing_target.py tty OUT    a raw-mode terminal sink: run it inside a
                                terminal emulator (foot on Wayland)

OUT is rewritten atomically with the full text after every change, and
OUT.ready appears once the field has focus. Standard library only (plus
tkinter for the tk mode): it runs under the system python3, not voiceio's.
"""
from __future__ import annotations

import os
import sys


def _write(path: str, text: str) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _ready(path: str) -> None:
    with open(f"{path}.ready", "w"):
        pass


def run_tk(out: str) -> None:
    import tkinter as tk

    root = tk.Tk()
    root.title("voiceio-typing-target")
    root.geometry("800x200+0+0")
    text = tk.Text(root, font=("DejaVu Sans", 14))
    text.pack(fill="both", expand=True)

    def changed(_event=None):
        # end-1c: Tk keeps a trailing newline that nobody typed.
        _write(out, text.get("1.0", "end-1c"))
        text.edit_modified(False)

    text.bind("<<Modified>>", changed)
    _write(out, "")

    def grab_focus():
        root.focus_force()
        text.focus_set()
        root.update()
        if root.focus_get() is text:
            _ready(out)
        else:
            root.after(100, grab_focus)

    root.after(200, grab_focus)
    root.mainloop()


def run_tty(out: str) -> None:
    import codecs
    import termios
    import tty

    fd = sys.stdin.fileno()
    tty.setraw(fd)   # every byte as it is typed: no line buffering, no echo
    attrs = termios.tcgetattr(fd)
    attrs[3] &= ~termios.ECHO
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    decoder = codecs.getincrementaldecoder("utf-8")()
    received = ""
    _write(out, "")
    _ready(out)
    while True:
        chunk = os.read(fd, 4096)
        if not chunk:
            break
        for ch in decoder.decode(chunk):
            if ch in ("\x7f", "\b"):   # BackSpace
                received = received[:-1]
            else:
                received += ch
        _write(out, received)


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("tk", "tty"):
        sys.exit(__doc__)
    {"tk": run_tk, "tty": run_tty}[sys.argv[1]](sys.argv[2])


if __name__ == "__main__":
    main()
