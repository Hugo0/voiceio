"""`voiceio style` — how text is written in the app you dictate into."""
from __future__ import annotations

import argparse
import time


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "style", help="Write text the way the focused app wants it: on, off, or what it sees now",
        description="Shows which app has focus, the style it gets and why. Nothing of it is kept.")
    p.add_argument("switch", nargs="?", choices=("on", "off"), help="Applies from the next dictation")
    p.add_argument("--in", dest="secs", type=float, default=0.0, metavar="SECONDS",
                   help="Look after this long: time to click into another app")
    p.set_defaults(func=cmd_style)


def cmd_style(args: argparse.Namespace) -> None:
    from voiceio import focus, style
    from voiceio.config import load, set_value
    if args.switch:
        set_value("style", "enabled", args.switch == "on")
    cfg = load()
    print(f"Style per app is {'on' if cfg.style.enabled else 'off (turn it on: voiceio style on)'}")
    if args.switch and not args.secs:
        return
    time.sleep(max(args.secs, 0.0))
    window = focus.focused_app()
    profile = style.profile_for(window, cfg.style)
    if window is not None:
        print(f"App:    {window.app_id or 'unknown'}\nTitle:  {window.title or '(none)'}")
    print(f"Style:  {profile.style}\nPolish: {profile.level or cfg.polish.level}\nWhy:    {profile.reason}")
    if window is None:
        print("        A terminal may still be recognised while you dictate, by its text field.")
