"""`voiceio polish` — how much a dictation is edited before it is typed."""
from __future__ import annotations

import argparse
import sys

STEPS = ("down", "up", "next")


def register(sub: argparse._SubParsersAction) -> None:
    from voiceio.config import POLISH_LEVELS
    p = sub.add_parser(
        "polish", help="Show or set how much dictated text is edited",
        description="Applies from the next dictation, no restart. Bind `voiceio polish next` to a "
                    "desktop shortcut to switch without a terminal.")
    p.add_argument("level", nargs="?", choices=(*POLISH_LEVELS, *STEPS), metavar="LEVEL",
                   help=f"{' | '.join(POLISH_LEVELS)}, or {' | '.join(STEPS)}")
    p.set_defaults(func=cmd_polish)


def _step(level: str, step: str) -> str:
    from voiceio.config import POLISH_LEVELS
    levels = list(POLISH_LEVELS)
    at = levels.index(level)
    if step == "next":
        return levels[(at + 1) % len(levels)]
    return levels[min(max(at + (1 if step == "up" else -1), 0), len(levels) - 1)]


def cmd_polish(args: argparse.Namespace) -> None:
    from voiceio.config import POLISH_LEVELS, load, set_value
    cfg = load()
    level = cfg.polish.level
    if args.level:
        level = _step(level, args.level) if args.level in STEPS else args.level
        set_value("polish", "level", level)
        if not sys.stdout.isatty():     # from a shortcut: no terminal to read
            from voiceio.feedback import notify
            notify(f"Polish: {level}", POLISH_LEVELS[level])
    if level in ("clean", "polish") and not (cfg.postcorrect.enabled or cfg.llm.enabled):
        print("No language model is set up ([llm] or [postcorrect]), so "
              + ("polish does what clean does." if level == "polish" else "clean uses its rules only (English)."))
    if cfg.style.enabled:
        print("Apps with a level of their own in [style] keep it; `voiceio style` shows which.")
    for name, what in POLISH_LEVELS.items():
        print(f"{'*' if name == level else ' '} {name:<7} {what}")
