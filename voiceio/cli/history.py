"""`voiceio history` — what you dictated."""
from __future__ import annotations

import argparse
import sys
import time


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("history", help="What you dictated", description=__doc__)
    p.add_argument("-n", "--limit", type=int, default=None,
                   help="entries to show (default 20, of a search all; 0 = all)")
    p.add_argument("-s", "--search", default=None, help="only entries containing this")
    p.add_argument("--clear", action="store_true", help="delete all history")
    p.add_argument("--path", action="store_true", help="print the history file path")
    p.set_defaults(func=cmd_history)
    sub.add_parser("paste-last", help="Type the last dictation again into the focused app, or all "
                   "that could not be typed"
                   ).set_defaults(func=cmd_paste_last)
    sub.add_parser("copy-last", help="Copy the last dictation to the clipboard"
                   ).set_defaults(func=cmd_copy_last)


def _last_or_exit() -> str:
    from voiceio import history
    text = history.last_text()
    if not text:
        print("No dictation in history yet.", file=sys.stderr)
        sys.exit(1)
    return text


def cmd_paste_last(args: argparse.Namespace) -> None:
    """Through the daemon, so the active typer (and its paste keys) is used."""
    from voiceio.cli import _send
    _send("paste-last")
    from voiceio import history
    if not history.last_text():
        print("The history is empty: voiceio types a text only if it still holds one "
              "that it could not type.")


def cmd_copy_last(args: argparse.Namespace) -> None:
    from voiceio import clipboard_read
    text = _last_or_exit()
    if not clipboard_read.copy_text(text):
        print("Could not copy: no clipboard tool found (wl-copy, xclip or xsel).",
              file=sys.stderr)
        sys.exit(1)
    print(f"Copied the last dictation ({len(text.split())} words).")


def cmd_history(args: argparse.Namespace) -> None:
    from voiceio import history
    from voiceio.config import HISTORY_PATH
    if args.path:
        print(HISTORY_PATH)
        return
    if args.clear:
        history.clear()
        print("History cleared.")
        return
    limit = args.limit if args.limit is not None else 0 if args.search else 20
    entries = history.search(args.search) if args.search else history.read(limit=limit)
    entries = entries[:limit] if limit else entries     # the newest
    if not entries:
        print(f"No matches for: {args.search}" if args.search
              else "No history yet. Start dictating to build history.")
        return
    for e in reversed(entries):  # oldest first
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e.get("ts", 0)))
        partial = " (not all of it was understood)" if e.get("partial") else ""
        print(f"  [{ts}]{partial} {e.get('text', '')}")
    print(f"\n{len(entries)} shown")
    if not args.search and limit and len(entries) == limit:
        print(f"More: voiceio history -n {limit * 2}")
