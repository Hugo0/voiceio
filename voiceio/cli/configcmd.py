"""`voiceio config` — inspect and edit config.toml."""
from __future__ import annotations

import argparse
import os
import re
import subprocess

# Any way TOML can write it: quoted keys, 'literal' and """long""" strings, an
# inline table, a line commented out. A value that never closes goes to its end.
_SECRET = re.compile(
    r"""((?:^|[\s{,.\#])["']?[\w-]*(?:api_?key|token|secret|password)["']?[ \t]*=[ \t]*)"""
    r"""(?:\"{3}.*?\"{3,5}|'{3}.*?'{3,5}|"(?:\\.|[^"\\\n])*"|'[^'\n]*'|[^\n]+)""",
    re.MULTILINE | re.DOTALL | re.IGNORECASE)


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("config", help="Show or edit your configuration", description=__doc__)
    cs = p.add_subparsers(dest="config_cmd", metavar="ACTION")
    p.set_defaults(func=cmd_show)
    cs.add_parser("show", help="Print config.toml with secrets redacted").set_defaults(
        func=cmd_show)
    cs.add_parser("path", help="Print the config file path").set_defaults(func=cmd_path)
    cs.add_parser("edit", help="Open config.toml in $EDITOR").set_defaults(func=cmd_edit)
    g = cs.add_parser("get", help="Print one effective value (defaults applied): config get SECTION.KEY")
    g.add_argument("key")
    g.set_defaults(func=cmd_get)
    s = cs.add_parser("set", help="Set one value: config set SECTION.KEY VALUE")
    s.add_argument("key")
    s.add_argument("value")
    s.set_defaults(func=cmd_set)
    pr = cs.add_parser(
        "prompt",
        help="Show the LLM prompt you configured (the levels clean and polish bring their own), "
             "or print a built-in one (fix, clean, ramble)",
    )
    pr.add_argument("preset", nargs="?", choices=("fix", "clean", "ramble"), default=None,
                    help="Print a built-in preset prompt to stdout (great for redirecting to a prompt_file)")
    pr.set_defaults(func=cmd_prompt)


def redact(text: str) -> str:
    return _SECRET.sub(r'\1"•••"', text)


def cmd_show(args: argparse.Namespace) -> None:
    from voiceio.config import CONFIG_PATH
    if not CONFIG_PATH.exists():
        print(f"No config yet ({CONFIG_PATH}). Run: voiceio setup")
        return
    print(redact(CONFIG_PATH.read_text(encoding="utf-8")), end="")


def cmd_path(args: argparse.Namespace) -> None:
    from voiceio.config import CONFIG_PATH
    print(CONFIG_PATH)


def cmd_edit(args: argparse.Namespace) -> None:
    from voiceio.config import CONFIG_PATH, load
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "nano"
    subprocess.call([editor, str(CONFIG_PATH)])
    load(path=CONFIG_PATH)  # surfaces parse warnings right away


def cmd_get(args: argparse.Namespace) -> None:
    from voiceio.config import load
    section, _, key = args.key.rpartition(".")
    if key in ("api_key", "token"):
        raise SystemExit(f"{args.key} is a secret; read it from `voiceio config path`")
    try:
        value = getattr(getattr(load(), section), key)
    except AttributeError:
        raise SystemExit(f"no such setting: {args.key}") from None
    print(str(value).lower() if isinstance(value, bool) else value)


def cmd_set(args: argparse.Namespace) -> None:
    import tomllib

    from voiceio.config import load, set_value
    section, _, key = args.key.rpartition(".")
    if not section:
        raise SystemExit("use SECTION.KEY, e.g. voiceio config set output.streaming_freeze_secs 8")
    try:
        value = tomllib.loads(f"v = {args.value}")["v"]  # numbers, booleans, quoted strings
    except tomllib.TOMLDecodeError:
        value = args.value
    set_value(section, key, value)
    print(f"[{section}] {key} = {value!r}")
    from voiceio.config import LIVE_SECTIONS
    more_is_kept = section in ("data", "history") and value is True
    if section.split(".")[0] in LIVE_SECTIONS and not more_is_kept:
        print("Applies from the next dictation.")
    elif section not in ("learn", "telemetry"):     # each run reads those anew
        print("Applies after: voiceio service restart")
    if section == "model" and key in ("language", "name"):
        from voiceio.core.decoders.catalog import language_problem
        cfg = load()
        if problem := language_problem(cfg.model.name, cfg.model.language):
            print(f"note: {problem}")


def cmd_prompt(args: argparse.Namespace) -> None:
    from voiceio.config import load
    from voiceio.llm_prompts import PRESET_PROMPTS, PROMPT_LLM_FIX, PromptResolver

    if args.preset:
        print(PRESET_PROMPTS[args.preset])
        return

    cfg = load()
    pc = PromptResolver(
        mode=cfg.postcorrect.mode,
        prompt=cfg.postcorrect.prompt,
        prompt_file=cfg.postcorrect.prompt_file,
        default_mode="clean" if cfg.output.remove_disfluencies else "fix",
    ).resolve()
    lm = PromptResolver(
        mode=cfg.llm.mode,
        prompt=cfg.llm.prompt,
        prompt_file=cfg.llm.prompt_file,
        default_mode="fix",
        fix_prompt=PROMPT_LLM_FIX,
    ).resolve()

    print(f"[postcorrect] enabled={str(cfg.postcorrect.enabled).lower()}  mode={pc.mode}  source={pc.source}")
    print(pc.system)
    print()
    print(f"[llm]         enabled={str(cfg.llm.enabled).lower()}  mode={lm.mode}  source={lm.source}")
    print(lm.system)
