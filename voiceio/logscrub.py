"""One-time removal of log lines older versions wrote with dictated text in them.

Up to 1.25.4 a failed typing helper was logged with its exception, and a
CalledProcessError prints the whole argv: ``ydotool type ... -- <text>`` on
ydotool 0.x, and any helper call that took the text as an argument. Before
1.0 some debug and info lines carried the transcript itself, and the IBus
engine logged the first 80 characters of every message it got.

``scrub_once()`` runs at daemon start and from ``voiceio doctor --fix``. It
removes the lines matching those known formats from voiceio's own log files,
records how many in ``log-scrub.json`` and reports only that count, never a
line. Up to 1.26.0 crash.log also kept the whole command line of a crashed
command (``voiceio say <text>``): those entries stay, trace included, with
the arguments after the command cut. A marker scheme number guards it: bump ``SCHEME`` when a pattern is
added, and every install scans again once.
"""
from __future__ import annotations

import ast
import dataclasses
import json
import logging
import os
import re
import stat
import tempfile
import time
from pathlib import Path

log = logging.getLogger(__name__)

SCHEME = 2   # 2: crash.log arguments
MARKER_NAME = "log-scrub.json"

# describe_transcript()'s output: the safe form of the same log lines today.
_SAFE = r"(?:\d+ words|\(silence\))"

# Log line messages (the text after the logger name and level) that carried
# dictated text, in the formats of the versions that wrote them. Each line
# matched here is removed together with the lines that continue it: a '%s'
# of a transcript with a newline went on below without a log header.
MESSAGE_PATTERNS: tuple[str, ...] = (
    r"Final text: ",                                  # app.py, %r of the final text
    r"Typed text: ",                                  # app.py, %r
    r"Transcribed: ",                                 # transcriber, the transcript
    r"LLM processed in [\d.]+s: ",                    # llm.py, before -> after
    r"PostCorrector fixed: ",                         # the changed words
    r"(?:Streaming session stopped, typed|Preedit commit|Preedit update|Initial"
    r"|Replaced short text|Appended|Transcript|Typed): (?!" + _SAFE + r"$)",
    r"Final correction: delete \d+, type (?!" + _SAFE + r"$)",
    r"Streaming done \([\d.]+s\): (?!" + _SAFE + r"$)",
    r"Transcribed [\d.]+s audio in [\d.]+s \([\d.]+x realtime\): (?!" + _SAFE + r"$)",
    r"streaming [\d.]+s audio → (?!" + _SAFE + r"(?: \(cut short: [^)]*\))?$)",   # server
    r"[\d.]+s audio → \d+ms: (?!" + _SAFE + r"$)",                                 # server
    # IBus engine: the message itself ("commit:<text>"); today only its kind.
    r"Received: [^\s:()]+:",
    r"(?:Unknown command|Error dispatching command|Engine not ready, buffering command)"
    r": [^\s:]*:",
)

# Helpers that took (or could take) the text as an argument.
_TOOLS = r"(?:xdotool|wtype|ydotool|dotool|wl-copy|xclip|xsel|pbcopy)"
# Anywhere in a line: a subprocess exception's repr of such a helper's argv,
# in a log message or in a traceback's last line. Only this line is removed
# (an argv repr never spans lines: repr escapes newlines).
ANYWHERE_PATTERNS: tuple[str, ...] = (
    r"Command '[\[(]\s*['\"](?:[^'\"]*/)?" + _TOOLS + r"['\"]",   # list/tuple argv
    r"Command '(?:\S*/)?" + _TOOLS + r"\s",                       # a shell string
)

# crash.log's "argv: [...]" line (cli._entry_point). Written by nothing else.
_CRASH_ARGV = re.compile(r"^argv: (\[.*\])$")
_ARGV_CUT = "argv: {} (arguments removed)"

_LEVEL = r"(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)"
# A log record's first line, in the three formats voiceio writes:
#   daemon file   "2026-10-01 12:00:00,123 voiceio.app INFO <msg>"
#   console       "12:00:00 voiceio.app INFO <msg>"   (journal, launchd.log)
#   IBus engine   "2026-10-01 12:00:00,123 INFO voiceio.ibus.engine: <msg>"
_RECORD = re.compile(
    r"^(?:\d{4}-\d\d-\d\d )?\d\d:\d\d:\d\d(?:,\d+)? "
    r"(?:\S+ " + _LEVEL + r"|" + _LEVEL + r" \S+:) (?P<msg>.*)$")
# Any line that starts a new entry (a record, or crash.log's "===== ts =====").
_ENTRY = re.compile(r"^(?:(?:\d{4}-\d\d-\d\d )?\d\d:\d\d:\d\d|=====)")
_MESSAGE = re.compile("|".join(f"(?:{p})" for p in MESSAGE_PATTERNS))
_ANYWHERE = re.compile("|".join(f"(?:{p})" for p in ANYWHERE_PATTERNS))

# voiceio's own logs in its state dir, rotated copies included.
_STATE_LOGS = ("voiceio.log", "voiceio.log.*", "crash.log", "stacks.log", "worker.log",
               "ibus-engine-stderr.log", "launchd.log", "learn.log")
_RUNTIME_LOGS = ("voiceio-ibus-engine.log", "voiceio-ibus-engine.log.*")


@dataclasses.dataclass
class Result:
    lines: int = 0      # lines removed, or cut (crash.log arguments)
    files: int = 0      # files that had any
    scanned: int = 0    # files read
    failed: int = 0     # files that could not be read or rewritten

    def summary(self) -> str:
        return (f"removed or cut {self.lines} log line(s) that could contain dictated text "
                f"from {self.files} file(s)")


def _cut_argv(line: str) -> str:
    """crash.log's argv line with only the program and command left; the same
    line if it has nothing more."""
    m = _CRASH_ARGV.match(line)
    if m is None:
        return line
    try:
        argv = ast.literal_eval(m.group(1))
    except (ValueError, SyntaxError):
        return _ARGV_CUT.format("[]")
    return line if len(argv) <= 2 else _ARGV_CUT.format(argv[:2])


def scrub_lines(lines: list[str]) -> tuple[list[str], int]:
    """(lines kept, number removed or cut). ``lines`` without their newlines."""
    kept: list[str] = []
    removed = 0
    dropping = False      # inside the continuation of a removed record
    for line in lines:
        if dropping and not _ENTRY.match(line):
            removed += 1
            continue
        dropping = False
        record = _RECORD.match(line)
        if record and _MESSAGE.match(record.group("msg")):
            removed += 1
            dropping = True
            continue
        if _ANYWHERE.search(line):
            removed += 1
            continue
        cut = _cut_argv(line)
        removed += cut != line
        kept.append(cut)
    return kept, removed


def _runtime_dirs() -> list[Path]:
    """Where the IBus engine writes voiceio-ibus-engine.log (ibus/engine.py)."""
    from voiceio import runtime_dir
    return [runtime_dir.find(), Path("/tmp")]   # /tmp: up to 1.26.1, without the variable


def log_files() -> list[Path]:
    """voiceio's own log files that exist: regular files the user owns (not
    symlinks), in the state dir, the pre-XDG default state dir, and the
    runtime dirs the IBus engine logs to."""
    from voiceio import config
    dirs = [config.LOG_DIR, Path.home() / ".local" / "state" / "voiceio"]
    runtime = _runtime_dirs()
    found: dict[tuple[int, int], Path] = {}
    for directory, patterns in [*((d, _STATE_LOGS) for d in dirs),
                                *((d, _RUNTIME_LOGS) for d in runtime)]:
        for pattern in patterns:
            try:
                paths = sorted(directory.glob(pattern))
            except OSError:
                continue
            for path in paths:
                if path.name.endswith(".tmp"):
                    continue
                try:
                    st = os.lstat(path)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode) or (hasattr(os, "getuid")
                                                    and st.st_uid != os.getuid()):
                    continue
                found.setdefault((st.st_dev, st.st_ino), path)
    return list(found.values())


def scrub_file(path: Path) -> int:
    """Remove the text-bearing lines from one file; the number removed. The
    file is rewritten only if any were, atomically (a temp file in the same
    dir renamed over it), and left at 0600. Raises OSError."""
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="surrogateescape")
    lines = text.split("\n")
    trailing = lines[-1] == ""
    if trailing:
        lines.pop()
    kept, removed = scrub_lines(lines)
    if not removed:
        return 0
    out = "\n".join(kept) + ("\n" if trailing and kept else "")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with open(fd, "wb", closefd=True) as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(out.encode("utf-8", errors="surrogateescape"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return removed


def scrub(paths: list[Path] | None = None) -> Result:
    result = Result()
    for path in log_files() if paths is None else paths:
        try:
            n = scrub_file(path)
        except OSError:
            result.failed += 1
            continue
        result.scanned += 1
        if n:
            result.lines += n
            result.files += 1
    return result


def marker_path() -> Path:
    from voiceio import config
    return config.LOG_DIR / MARKER_NAME


def last_result() -> dict | None:
    """The marker of the last cleanup: scheme, lines, files, at. None if none ran."""
    try:
        data = json.loads(marker_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def pending() -> bool:
    """Whether this scheme's cleanup has not run yet."""
    data = last_result()
    scheme = data.get("scheme") if data else None
    return not isinstance(scheme, int) or scheme < SCHEME


def scrub_once(*, daemon_running: bool | None = None) -> Result | None:
    """Run the cleanup if this scheme's has not run; None if it already had.

    Skipped (and left pending) while a daemon is running: its log handler
    holds voiceio.log open and would go on writing to the replaced file.
    """
    if not pending():
        return None
    if daemon_running is None:
        from voiceio import config, pidlock
        daemon_running = pidlock.daemon_alive(config.PID_PATH)
    if daemon_running:
        return None
    result = scrub()
    from voiceio import config
    try:
        config.secure_write(marker_path(), json.dumps({
            "scheme": SCHEME, "lines": result.lines, "files": result.files,
            "failed": result.failed, "at": time.strftime("%Y-%m-%d %H:%M"),
        }) + "\n")
    except OSError:
        log.debug("Could not write the log cleanup marker", exc_info=True)
    return result


def doctor_finding() -> tuple[bool, str, str] | None:
    """`voiceio doctor`'s usage line: the last cleanup's count, or that it is due."""
    data = last_result()
    if data is None or pending():
        if not log_files():
            return None
        return (False, "logs: old log lines not yet checked for dictated text",
                "voiceio doctor --fix (with the daemon stopped), or restart the daemon")
    lines, files = data.get("lines", 0), data.get("files", 0)
    when = f" ({data['at']})" if data.get("at") else ""
    return (True, f"logs: cleanup removed or cut {lines} line(s) that could contain dictated "
                  f"text from {files} file(s){when}", "")
