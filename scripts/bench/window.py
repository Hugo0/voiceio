#!/usr/bin/env python3
"""The window the `screen` suite dictates into: it notes when its text changed.

    window.py tk OUT     a text field on X11
    window.py tty OUT    the same for a terminal (run it inside foot)

OUT gets one JSON line per change, {"t": time.monotonic(), "keep": n, "add":
text}: the field now holds its first n characters and then `add`. The first
line says that the field has focus. When a file OUT.clear appears the field is
emptied and the file removed: a Tk field that holds one ever longer line
falls seconds behind the typing. Standard library only (tkinter for tk): it
runs under the system python3.
"""
from __future__ import annotations

import json
import os
import sys
import time


class Changes:
    def __init__(self, path: str) -> None:
        self._f = open(path, "a", encoding="utf-8", buffering=1)
        self._old = ""

    def cleared(self) -> bool:
        """Whether the suite asked for an empty field since the last call."""
        try:
            os.unlink(self._f.name + ".clear")
        except FileNotFoundError:
            return False
        return True

    def __call__(self, new: str) -> None:
        now = time.monotonic()
        keep = len(os.path.commonprefix([self._old, new]))
        self._f.write(json.dumps({"t": now, "keep": keep, "add": new[keep:]}) + "\n")
        self._old = new


def tk(out: str) -> None:
    import tkinter
    root = tkinter.Tk()
    root.geometry("800x400+0+0")
    field = tkinter.Text(root)
    field.pack(fill="both", expand=True)
    changes = Changes(out)

    def changed(_event=None) -> None:
        if field.edit_modified():
            field.edit_modified(False)
            changes(field.get("1.0", "end-1c"))

    def clear() -> None:
        if changes.cleared():
            field.delete("1.0", "end")
        root.after(50, clear)

    def focus() -> None:
        root.focus_force()
        field.focus_set()
        root.update()
        if root.focus_get() is field:
            changes("")
            field.bind("<<Modified>>", changed)
            clear()
        else:
            root.after(100, focus)

    root.after(200, focus)
    root.mainloop()


def tty(out: str) -> None:
    import codecs
    import select
    import tty as raw
    raw.setraw(sys.stdin.fileno())
    decode = codecs.getincrementaldecoder("utf-8")(errors="replace").decode
    changes, text = Changes(out), ""
    changes(text)
    while True:
        if changes.cleared():
            text = ""
            changes(text)
        if not select.select([0], [], [], 0.05)[0]:
            continue
        chunk = os.read(0, 4096)
        if not chunk:
            break
        for ch in decode(chunk):
            text = text[:-1] if ch in "\x7f\b" else text + ch
        changes(text)


if __name__ == "__main__":
    {"tk": tk, "tty": tty}[sys.argv[1]](sys.argv[2])
