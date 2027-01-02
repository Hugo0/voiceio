"""Install/usage reports for the public feedback board on voiceio.dev.

A report is posted publicly, so it carries only what helps reproduce an
install problem: versions, desktop, which backends were picked and which
checks failed. Never hostnames, usernames, paths under $HOME, device names,
transcripts, vocabulary, corrections or config values beyond backend/model
names. Everything that goes out passes through ``scrub()``.
"""
from __future__ import annotations

import getpass
import json
import os
import platform as _py_platform
import re
import socket
import sys
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from voiceio.health import HealthReport

BOARD_URL = "https://voiceio.dev/#feedback"
POST_URL = "https://swarmmemo.com/w/voiceio/feedback"
TIMEOUT_SECS = 8.0
MAX_COMMENT = 1000
# Insecure paths named in a report; more are counted.
MAX_PERM_PATHS = 5
WORKS = ("yes", "no", "not tried")
MAX_DETAIL = 90

# A terminal escape: CSI sequences (arrow keys) or ESC plus one key (Alt+key).
_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|.)?", re.S)
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IPV6 = re.compile(r"\b(?:[0-9a-f]{1,4}:){3,7}[0-9a-f]{1,4}\b", re.I)
_MAC = re.compile(r"\b(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HOME_LIKE = re.compile(r"(?:/home|/Users|/var/home)/[^/\s'\"]+")
# /dev/input/by-id/usb-Vendor_Model_SERIAL-event-kbd names carry serials.
_DEVICE_ID = re.compile(r"/dev/(?:input|disk|serial)/by-(?:id|path|uuid)/\S+")
_LONG_HEX = re.compile(r"\b[0-9a-f]{12,}\b", re.I)


def _distro_words() -> set[str]:
    """This distro's own names. Fedora calls every new machine "fedora": as a
    host name that says nothing about its owner, and hiding it hid the distro."""
    try:
        rel = _py_platform.freedesktop_os_release()
    except OSError:
        return set()
    return {w.lower() for w in (rel.get("ID", ""), *rel.get("NAME", "").split())}


def _identities() -> list[tuple[str, str]]:
    """(string, placeholder) for the user and machine names, longest first."""
    out: dict[str, str] = {}
    public = _distro_words()
    for get, tag in ((socket.gethostname, "<host>"), (_py_platform.node, "<host>"),
                     (getpass.getuser, "<user>"),
                     (lambda: os.environ.get("USER", ""), "<user>"),
                     (lambda: os.environ.get("LOGNAME", ""), "<user>")):
        try:
            v = get()
        except Exception:  # noqa: BLE001
            continue
        for s in (v, v.split(".")[0]) if v else ():
            if len(s) >= 2 and s.lower() not in public:
                out[s] = tag
    return sorted(out.items(), key=lambda kv: len(kv[0]), reverse=True)


def _homes() -> list[str]:
    homes = {str(Path.home()), os.path.expanduser("~")}
    try:
        import pwd
        homes.add(pwd.getpwuid(os.getuid()).pw_dir)
    except Exception:  # noqa: BLE001 — not on every platform
        pass
    return sorted((h for h in homes if h and h != "/"), key=len, reverse=True)


def scrub(text: str) -> str:
    """Remove anything that identifies the machine or its user."""
    for home in _homes():
        text = text.replace(home, "~")
    text = _HOME_LIKE.sub("~", text)
    text = _DEVICE_ID.sub("<device>", text)
    text = _EMAIL.sub("<email>", text)
    text = _MAC.sub("<mac>", text)
    text = _IPV6.sub("<ip>", text)
    text = _IPV4.sub(lambda m: m.group(0) if _is_version(m.group(0)) else "<ip>", text)
    text = _LONG_HEX.sub("<id>", text)
    for ident, tag in _identities():
        text = re.sub(rf"(?<!\w){re.escape(ident)}(?!\w)", tag, text, flags=re.I)
    return text


def _is_version(dotted: str) -> bool:
    """1.10.0.1-style strings are versions, not addresses: keep small parts."""
    return all(int(p) < 100 for p in dotted.split("."))


def _distro() -> str:
    if sys.platform.startswith("linux"):
        try:
            rel = _py_platform.freedesktop_os_release()
        except OSError:
            return "Linux (unknown distro)"
        name = rel.get("NAME") or rel.get("ID") or "Linux"
        version = rel.get("VERSION_ID") or rel.get("BUILD_ID") or ""
        return f"{name} {version}".strip()
    if sys.platform == "darwin":
        return f"macOS {_py_platform.mac_ver()[0]}".strip()
    return f"{_py_platform.system()} {_py_platform.release()}".strip()


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_DETAIL else text[: MAX_DETAIL - 1] + "…"


_ABS_PATH = re.compile(r"(?<![\w:/~])(?:/[\w.+@-]+){2,}/?")


def _scrub_paths(text: str) -> str:
    """For text built from local state (the selftest line): the usual scrub,
    then any absolute path still left (a model outside $HOME) says only that
    it is one."""
    return _ABS_PATH.sub("<local path>", scrub(text))


_MODEL_PREFIXES = ("cohere", "sherpa", "whispercpp", "faster-whisper")


def _model_label(name: str) -> str:
    """The model's catalog name; anything local or custom says only what kind
    it is. A runtime prefix (`cohere:~me/run`, `sherpa:/mnt/x`) is kept, the
    path after it never is."""
    prefix = ""
    head, sep, rest = name.partition(":")
    if sep and head in _MODEL_PREFIXES:
        prefix, name = f"{head}:", rest
    try:
        from voiceio.core.decoders.catalog import info
        if info(name) is not None:
            return prefix + name
    except Exception:  # noqa: BLE001 — the label must not break the report
        pass
    looks_local = name.startswith(("/", "~", ".")) or os.sep in name
    if looks_local:
        try:
            from voiceio.learn.store import learn_dir
            if learn_dir() / "models" in Path(name).expanduser().parents:
                return prefix + "fine-tuned (local)"
        except Exception:  # noqa: BLE001 — ~unknown-user etc.
            pass
        if prefix or name.startswith(("/", "~", ".")) or Path(name).exists():
            return prefix + "custom (local path)"
    if "/" in name:
        return prefix + "custom (model repo)"
    return prefix + name


def build_report(
    health: HealthReport,
    *,
    missing_deps: list[str] | None = None,
    perm_issues: Sequence[Path] = (),
    comment: str = "",
    works: str = "",
    last_error: str = "",
    selftest: str = "",
    cfg=None,
) -> str:
    """The exact public text: short, plain, and scrubbed."""
    from voiceio import __version__
    if cfg is None:
        from voiceio import config
        cfg = config.load()

    p = health.platform
    hotkey = next((b for b in health.hotkey_backends if b.ok), None)
    typer = next((b for b in health.typer_backends if b.ok), None)
    audio = "ok" if health.audio_ok else "FAILED"

    failed: list[str] = []
    warned: list[str] = []
    if hotkey is None:
        failed += [f"hotkey {b.name}: {_short(b.reason)}" for b in health.hotkey_backends] \
            or ["hotkey: no backend"]
    if typer is None:
        failed += [f"typer {b.name}: {_short(b.reason)}" for b in health.typer_backends] \
            or ["typer: no backend"]
    if not health.audio_ok:
        failed.append(f"audio: {_short(health.audio_reason)}")
    if missing_deps:
        from voiceio import platform as plat
        failed.append("missing system deps: " + ", ".join(plat.dep_label(k) for k in missing_deps))
    if health.ibus_checks is not None:
        ib = health.ibus_checks
        for label, ok in (("component", ib.component_installed), ("daemon", ib.daemon_running),
                          ("engine ping", ib.socket_reachable or not ib.voiceio_running),
                          ("env persisted", ib.env_persisted)):
            if not ok:
                warned.append(f"ibus {label}")
        if p.is_gnome and ib.gnome_source_configured is False:
            warned.append("ibus gnome input source")
    if not health.cli_in_path:
        warned.append("cli not in PATH")
    if not health.tray_ok:
        warned.append(f"tray: {_short(health.tray_reason)}" if health.tray_reason else "tray")
    if perm_issues:
        named = ", ".join(str(p) for p in perm_issues[:MAX_PERM_PATHS])
        more = len(perm_issues) - MAX_PERM_PATHS
        warned.append(f"insecure permissions on {named}" + (f" and {more} more" if more > 0 else ""))
    unavailable = [b.name for chosen, chain in ((hotkey, health.hotkey_backends),
                                                (typer, health.typer_backends))
                   if chosen is not None for b in chain if not b.ok]
    warned += [_short(health.public_wording.get(w, w)) for w in health.warnings]

    lines = [
        f"voiceio {__version__} report",
        f"system: {_distro()} · {p.desktop} · {p.display_server} · "
        f"python {_py_platform.python_version()}",
        f"backends: hotkey {hotkey.name if hotkey else 'none'} · "
        f"typer {typer.name if typer else 'none'} · audio {audio} "
        f"(vad {cfg.audio.vad_backend})"
        + (" · voiceio was not running when this report was made"
           if health.ibus_checks is not None and not health.ibus_checks.voiceio_running else ""),
        f"model: {_model_label(cfg.model.name)}",
    ]
    if health.whisper_device:
        lines.append(f"device: {health.whisper_device}")
    if unavailable:
        lines.append("fallbacks unavailable: " + ", ".join(unavailable))
    lines.append("failed: " + "; ".join(failed) if failed else "failed: none")
    if warned:
        lines.append("warnings: " + "; ".join(warned))
    if selftest:
        lines.append(f"selftest: {_clip(_clean_answer(_scrub_paths(selftest)), 200)}")
    if last_error:
        lines.append(f"last error: {_short(last_error)}")
    comment = "".join(c if c.isprintable() else " " for c in _ESCAPE.sub("", comment))
    if works in WORKS:
        lines.append(f"works: {works}")
    comment = _clip(" ".join(comment.split()), MAX_COMMENT)
    if comment:
        lines.append(f"comment: {comment}")
    return scrub("\n".join(lines))


def _test_artifact(text: str) -> str:
    """Why `text` must not go public: it comes from a test run, not a real
    install. Checked here, not only in voiceio's own conftest, because
    another project's tests can import voiceio and reach this with mocks."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return "running under pytest"
    if "MagicMock" in text or "<Mock " in text:
        return "the report contains mock objects"
    return ""


def post(text: str, *, timeout: float = TIMEOUT_SECS) -> tuple[bool, str]:
    """Post to the board. (True, receipt id) or (False, why). Never raises."""
    if why := _test_artifact(text):
        return False, f"not posted: {why}"
    # Somebody's checker calls this function of each new release with odd values.
    if not re.match(r"voiceio \S+ report\n", text):
        return False, "not posted: this is not a report"
    query = urllib.parse.urlencode({
        "format": "json", "text": text, "request_id": f"voiceio-{uuid.uuid4().hex}",
    })
    try:
        with _urlopen(f"{POST_URL}?{query}", timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as e:  # noqa: BLE001 — a feedback post must never break the CLI
        return False, type(e).__name__ + (f": {e}" if str(e) else "")
    if not isinstance(body, dict):
        return False, "unexpected response"
    receipt = body.get("receipt")
    if body.get("ok") is True and isinstance(receipt, dict) and receipt.get("id"):
        return True, str(receipt["id"])
    return False, str(body.get("error") or "unexpected response")[:200]


def _urlopen(url: str, *, timeout: float, json_body: bytes | None = None):
    """GET `url`, or POST `json_body` as JSON. Every request voiceio makes to
    voiceio.dev goes through here, so the tests' network block covers it."""
    headers = {"User-Agent": "voiceio-report"}
    if json_body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=json_body, headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def _clip(text: str, limit: int) -> str:
    """At most `limit` characters, cut at a word with an ellipsis so a cut
    comment doesn't read as the user's own last word."""
    if len(text) <= limit:
        return text
    cut = text[:limit - 1]
    word = cut.rsplit(" ", 1)[0]
    return (word if len(word) >= len(cut) - 40 else cut) + "…"


def ask_details() -> tuple[str, str]:
    """Three questions for a report filed from a terminal: what the user was
    trying to do, what happened, and whether dictation types into apps.
    Enter skips any of them. The goal comes first because a report that says
    only "it doesn't work" can't be answered without it."""
    goal = _ask("\n  What were you trying to do? (e.g. dictate into Slack, set up a "
                "new laptop; Enter to skip): ").strip()
    what = _ask("  What happened? One or two sentences for the public board "
                "(Enter to skip): ").strip()
    if goal:
        comment = f"trying to: {goal}" + (f" · what happened: {what}" if what else "")
    else:
        comment = what
    answer = _ask("  Does dictation type text into your apps? [y/n/not tried, Enter to skip]: ")
    answer = answer.strip().lower()
    works = {"y": "yes", "yes": "yes", "n": "no", "no": "no",
             "not tried": "not tried", "t": "not tried", "nt": "not tried"}.get(answer, "")
    return comment, works


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


# Key sequences a terminal sends for arrows, Home/End, PgUp/PgDn and their
# Shift/Ctrl variants: with ESC (`\x1b[1;2B`) or with the ESC already eaten
# by line editing (`[1;2B`, `[A`, `[5~`). A 1.24.9 report arrived with only
# "[1;2B" as its comment. ESC-prefixed sequences always go. Without the ESC,
# balanced bracketed text ("[C++]", "[A-Z]", "[3D audio]", "[Ctrl+Alt+V]")
# is ordinary writing and stays; outside it, numeric parameters (`[1;2B`,
# `[5~`) and a lone `[A`-`[D`/`[F`/`[H` not followed by a letter or digit go.
_ESC_SEQ = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1bO[A-Za-z]")
_BARE_SEQ = re.compile(r"\[[0-9]+(?:;[0-9]+)*[A-DFH~]|\[[A-DFH](?![A-Za-z0-9])")
# Innermost first; a held inner pair is a \x00N\x01 token, so the pair
# around it ("[C++ [lib]]") is held as well.
_BRACKETED = re.compile(r"\[(?:[^\[\]\x00-\x1f\x7f]|\x00\d+\x01)*\]")
_HELD = re.compile(r"\x00(\d+)\x01")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _clean_answer(text: str) -> str:
    """Drop terminal key sequences and control characters from typed text."""
    text = _ESC_SEQ.sub("", text)
    kept: list[str] = []

    def hold(m: re.Match) -> str:
        kept.append(m.group(0))
        return f"\x00{len(kept) - 1}\x01"
    text = text.replace("\x00", "").replace("\x01", "")
    while (held := _BRACKETED.sub(hold, text)) != text:
        text = held
    text = _BARE_SEQ.sub("", text)
    while (restored := _HELD.sub(lambda m: kept[int(m.group(1))], text)) != text:
        text = restored
    return " ".join(_CONTROL.sub("", text).split())


def _ask(prompt: str) -> str:
    try:
        import readline  # noqa: F401  line editing, so arrow keys don't type escapes
    except ImportError:
        pass
    try:
        return _clean_answer(input(prompt))
    except (EOFError, KeyboardInterrupt):
        print()
        return ""


def share(text: str, *, yes: bool = False) -> bool:
    """Show the exact report, confirm, post. True only if it was posted."""
    print("\nThis report will be posted PUBLICLY to the voiceio feedback board:\n")
    print("\n".join("  " + ln for ln in text.splitlines()))
    print()
    if not yes:
        if not _interactive():
            print("Not posted: no terminal to confirm on. Re-run with --yes to post it.")
            return False
        if _ask("Post it? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Not posted.")
            return False
    ok, detail = post(text)
    if ok:
        from voiceio import replies
        replies.remember(detail)
        print(f"Posted, thanks. Your report: {replies.post_url(detail)}\n"
              "The maintainer usually answers there within a day. Run 'voiceio replies' "
              "to read answers here;\n'voiceio doctor' tells you when one arrives.")
        return True
    print(f"Could not confirm the post ({scrub(detail)}). Check {BOARD_URL} "
          f"and paste it there if it's missing.")
    return False


def gather(comment: str = "") -> tuple[HealthReport, str]:
    """Run the doctor checks and build the report from them."""
    from voiceio import config
    from voiceio import platform as plat
    from voiceio.errorlog import last_error
    from voiceio.health import check_health
    health = check_health()
    return health, build_report(
        health,
        missing_deps=plat.check_system_deps(),
        perm_issues=[p for p, _, _ in config.check_permissions()],
        comment=comment,
        last_error=last_error(),
    )


def offer_after_setup() -> None:
    """End of the setup wizard: one optional line for the board. Enter skips;
    nothing here can fail setup."""
    try:
        if not _interactive():
            return
        comment = _ask("\n  How did setup go? One line for the public feedback board "
                       "(Enter to skip): ").strip()
        if not comment:
            return
        _, text = gather(comment)
        share(text)
    except Exception as e:  # noqa: BLE001
        print(f"  (Skipped the feedback report: {type(e).__name__})")
