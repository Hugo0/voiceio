"""Which model dictates: the switch to a fine-tune, and the way back.

`promote`, `rollback` and an unattended `maintain` can meet, and a run can be
stopped at any line. So: one lock around every switch, the history written
before the config, and a note on disk while an unattended switch hasn't yet
proven that dictation starts with it (`recover` reads it at the next run).
"""
from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Iterator
from pathlib import Path

from voiceio import config
from voiceio.learn import store


class Busy(Exception):
    """Another process holds the lock."""


@contextlib.contextmanager
def locked(name: str, *, wait: float = 0) -> Iterator[None]:
    """Hold `<learn>/<name>.lock`; the kernel drops it with the process."""
    try:
        import fcntl
    except ImportError:     # Windows: learning isn't scheduled there
        yield
        return
    folder = config.private_dir(store.learn_dir())
    deadline = time.monotonic() + wait
    with open(folder / f"{name}.lock", "a") as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise Busy(name) from None
                time.sleep(0.2)
        yield


# ── models as paths ──────────────────────────────────────────────────────

def folder_of(model: str) -> Path | None:
    """The folder a `[model] name` points at, or None for a catalog name."""
    raw = model.removeprefix("sherpa:").removeprefix("cohere:")
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() or path.exists() else None


def same(a: str, b: str) -> bool:
    """Two spellings of one model (a trailing slash, a symlink)."""
    fa, fb = folder_of(a), folder_of(b)
    if fa is None or fb is None:
        return a == b
    with contextlib.suppress(OSError):
        return fa.samefile(fb)
    return fa == fb


def usable(model: str) -> bool:
    """False for a local model whose files are gone or empty."""
    path = folder_of(model)
    if path is None:
        return True
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return any(p.stat().st_size for p in files)


def active() -> str:
    return config.load().model.name


# ── history ──────────────────────────────────────────────────────────────

def _history_path() -> Path:
    return store.learn_dir() / "models" / "promotions.jsonl"


def history() -> list[dict]:
    """The switches, oldest first, without a line that a full disk or a power
    loss cut off. A file that can't be read raises: it must not be rewritten."""
    try:
        lines = _history_path().read_bytes().splitlines()
    except FileNotFoundError:
        return []
    rows = []
    for line in lines:
        with contextlib.suppress(ValueError):
            row = json.loads(line)
            if isinstance(row, dict) and row.get("from") and row.get("to"):
                rows.append(row)
    return rows


def _write_history(rows: list[dict]) -> None:
    config.secure_write(_history_path(), "".join(json.dumps(r) + "\n" for r in rows))


# In a folder a scheduled run made: only those may its clean-up delete.
SCHEDULED = "scheduled"


def keep(model: str) -> None:
    """A model someone chose is never cleaned up again."""
    path = folder_of(model)
    if path is not None:
        (path.parent / SCHEDULED).unlink(missing_ok=True)


def paused_path() -> Path:
    """There after a rollback: --auto-promote then asks, until you promote again."""
    return store.learn_dir() / "auto-promote-paused"


# ── switching (hold `locked("switch")`) ──────────────────────────────────

def _unproven_path() -> Path:
    return store.learn_dir() / "switch-unproven.json"


def switch(to: str, *, unproven: bool = False) -> dict:
    """Dictate with `to` from the next start on; returns the history row.
    `unproven`: undone by the next run unless `proven()` is called."""
    before = history()
    row = {"ts": time.time(), "from": active(), "to": to}
    if unproven:
        config.secure_write(_unproven_path(), json.dumps(row) + "\n")
    else:
        proven()    # your own choice settles an earlier one
    _write_history([*before, row])
    try:
        config.set_value("model", "name", to)
    except BaseException:
        _write_history(before)
        proven()
        raise
    keep(to)
    return row


def proven() -> None:
    _unproven_path().unlink(missing_ok=True)


def undo(row: dict) -> bool:
    """Take back the switch `row`; False when something else was chosen since."""
    rows = history()
    last = bool(rows) and rows[-1].get("ts") == row.get("ts")
    ours = last and same(active(), row["to"])
    if ours:
        config.set_value("model", "name", row["from"])
    if last:
        _write_history(rows[:-1])
    proven()
    return ours


def recover() -> dict | None:
    """Undo an unattended switch that a stop or a power loss left unproven.
    Returns it when the model changed back (dictation then needs a restart)."""
    try:
        row = json.loads(_unproven_path().read_bytes())
    except FileNotFoundError:
        return None
    except ValueError:      # cut off while it was written: nothing had been switched yet
        proven()
        return None
    return row if undo(row) else None


def roll_back() -> str:
    """Back to the model before the last switch; returns it."""
    rows = history()
    if not rows:
        raise SystemExit("nothing to roll back")
    # The last line may be missing (cut off): then the model before the current
    # one is where the last known switch went, not where it came from.
    known = same(active(), rows[-1]["to"])
    before = rows[-1]["from"] if known else rows[-1]["to"]
    if not usable(before):
        raise SystemExit(f"the model before, {before}, is no longer there. Nothing was changed; "
                         "choose another: voiceio models list")
    config.private_dir(store.learn_dir())
    paused_path().touch()       # first: a stop in between must not let it switch again
    proven()
    config.set_value("model", "name", before)
    if known:
        _write_history(rows[:-1])
    return before
