"""Keep the audio of an open dictation where a crash can't take it.

A recording lives in the daemon's memory until it is decoded and typed. If
the daemon is killed in between (OOM, a frozen desktop, a SIGKILL), those
words are gone. So while recording, the samples also go to a file in
$XDG_RUNTIME_DIR (RAM, private to the user, cleared at logout), written by a
thread of its own so the audio callback never touches the disk. The file is
deleted once the dictation is done. One whose decode failed is kept (`keep`)
and decoded again. One left behind by a dead daemon is an orphan: the next
start decodes it into history and says so.

Bounded, since $XDG_RUNTIME_DIR is RAM (a tmpfs of ~10 % of it):

- one recording's file stops growing at MAX_FILE_SECS (the recorder stops a
  take at 30 min anyway); what it holds is kept, as a contiguous prefix;
- audio waiting for the writer thread is at most MAX_PENDING_BYTES: past it
  (a stalled disk) that recording is no longer spooled, the prefix written
  so far is kept, and the recording itself goes on in memory;
- orphans and kept ones together: the newest MAX_ORPHANS, and of those only
  as many as fit in MAX_ORPHAN_BYTES (always the newest one), stay for
  recovery; the daemon deletes the older ones (`over_cap`) and says so. These
  are crash copies, not saved recordings: a recovered dictation is in history,
  and retained WAVs live elsewhere.
"""
from __future__ import annotations

import contextlib
import errno
import logging
import math
import os
import queue
import re
import threading
from pathlib import Path

import numpy as np

from voiceio import runtime_dir

log = logging.getLogger(__name__)

# pid, rid, sample rate; "-typed" when the start of its text was typed
_NAME = re.compile(r"^recording-(\d+)-(\d+)-(\d+)(-typed)?\.f32$")
MIN_SECS = 0.3   # what the recorder calls too short, too
MAX_FILE_SECS = 31 * 60
MAX_PENDING_BYTES = 32 * 1024 * 1024
MAX_ORPHANS = 10
MAX_ORPHAN_BYTES = 512 * 1024 * 1024


def spool_dir() -> Path:
    return runtime_dir.find() / "voiceio-spool"


def _ensure_private(d: Path) -> None:
    """Create `d` as ours alone, or raise PermissionError: in a folder others
    can enter, a recording could be read, swapped or planted."""
    runtime_dir.ensure(d)
    if not runtime_dir.is_private(d):
        raise PermissionError(errno.EPERM, "spool folder is not private to this user", str(d))


class Spool:
    """The current process's recordings, one file each."""

    def __init__(self, directory: Path | None = None) -> None:
        self._dir = directory or spool_dir()
        self._queue: queue.Queue = queue.Queue()
        self._files: dict[int, object] = {}
        self._paths: dict[int, Path] = {}
        # Held to make a file, and to remove one that was cancelled.
        self._file_lock = threading.Lock()
        self._cancelled: set[int] = set()
        # Bytes of audio queued for the writer, and the recordings no longer
        # spooled because the queue was full (under _pending_lock).
        self._pending = 0
        self._pending_lock = threading.Lock()
        self._overflowed: set[int] = set()
        self._kept: list[Path] = []
        threading.Thread(target=self._run, name="spool", daemon=True).start()

    def path(self, rid: int, sample_rate: int) -> Path:
        return self._dir / f"recording-{os.getpid()}-{rid}-{sample_rate}.f32"

    def begin(self, rid: int, sample_rate: int, prebuffer: np.ndarray | None = None) -> None:
        with self._pending_lock:
            self._overflowed.discard(rid)
        self._paths[rid] = self.path(rid, sample_rate)
        self._queue.put(("begin", rid, sample_rate))
        if prebuffer is not None and len(prebuffer):
            self.write(rid, prebuffer)

    def write(self, rid: int, chunk: np.ndarray) -> None:
        """From the audio callback: hand the chunk over, never block."""
        size = int(getattr(chunk, "nbytes", 0))
        with self._pending_lock:
            if rid in self._overflowed:
                return
            if self._pending + size > MAX_PENDING_BYTES:
                # A gap would splice the words around it: stop spooling this
                # recording instead, and keep the prefix already written.
                self._overflowed.add(rid)
                log.warning("spool: writer %d MB behind, no longer spooling this recording",
                            self._pending >> 20)
                return
            self._pending += size
        self._queue.put(("write", rid, chunk))

    def finish(self, rid: int) -> None:
        """The dictation is decoded and delivered: forget it."""
        self._queue.put(("finish", rid, None))

    def cancel(self, rid: int) -> None:
        """The same at once, however far behind the writer is: once this
        returns, no restart finds the recording."""
        with self._file_lock, contextlib.suppress(OSError):
            self._cancelled.add(rid)
            if (path := self._paths.get(rid)) is not None:
                path.unlink(missing_ok=True)
        self.finish(rid)

    def keep(self, rid: int, typed: bool = False, timeout: float = 2.0) -> Path | None:
        """Its decode failed: leave the file for another try, and say where it
        is (None: there is none). finish() no longer deletes it. `typed`: the
        start of its text was typed; the file's name says so."""
        kept: list[Path] = []
        done = threading.Event()
        self._queue.put(("keep", rid, (kept, done, typed)))
        done.wait(timeout)
        return kept[0] if kept else None

    def over_cap(self) -> list[Path]:
        """The oldest recordings waiting for another try, past what the spool
        may hold."""
        waiting = []
        for p in [*self._kept, *(p for p, _ in _dead(self._dir))]:
            with contextlib.suppress(FileNotFoundError):    # decoded since
                waiting.append((p.stat().st_mtime, p.stat().st_size, p))
        waiting.sort(key=lambda e: e[0], reverse=True)
        total, over = 0, []
        for i, (_, size, p) in enumerate(waiting):
            if i and (i >= MAX_ORPHANS or total + size > MAX_ORPHAN_BYTES):
                over.append(p)
            else:
                total += size
        return over

    def flush(self, timeout: float = 2.0) -> None:
        done = threading.Event()
        self._queue.put(("flush", 0, done))
        done.wait(timeout)

    def _run(self) -> None:
        paths, room = self._paths, {}   # room: bytes each file may still grow by
        while True:
            op, rid, arg = self._queue.get()
            if op == "write":
                with self._pending_lock:
                    self._pending -= int(getattr(arg, "nbytes", 0))
            try:
                if op == "begin":
                    _ensure_private(self._dir)
                    with self._file_lock:
                        if rid in self._cancelled:
                            continue
                        fd = os.open(paths[rid], os.O_WRONLY | os.O_CREAT | os.O_TRUNC
                                     | getattr(os, "O_NOFOLLOW", 0), 0o600)
                    self._files[rid] = os.fdopen(fd, "wb", buffering=0)
                    room[rid] = int(MAX_FILE_SECS * arg) * 4
                elif op == "write" and rid in self._files:
                    data = np.ascontiguousarray(arg, dtype=np.float32).tobytes()
                    left = room.get(rid, 0)
                    if len(data) > left:
                        data = data[:left - left % 4]
                        if left > 0:
                            log.warning("spool: recording reached %d min, not spooling more",
                                        MAX_FILE_SECS // 60)
                    if data:
                        self._files[rid].write(data)
                        room[rid] = left - len(data)
                    else:
                        room[rid] = 0
                elif op == "finish":
                    room.pop(rid, None)
                    with self._pending_lock:
                        self._overflowed.discard(rid)
                    f = self._files.pop(rid, None)
                    if f is not None:
                        f.close()
                    p = paths.pop(rid, None)
                    if p is not None:
                        p.unlink(missing_ok=True)
                    self._cancelled.discard(rid)
                elif op == "keep":
                    kept, done, typed = arg
                    f, p = self._files.pop(rid, None), paths.pop(rid, None)
                    room.pop(rid, None)
                    if f is not None:
                        f.close()
                    if p is not None and p.exists():
                        if typed:
                            p = p.rename(p.with_name(f"{p.stem}-typed{p.suffix}"))
                        kept.append(p)
                        self._kept.append(p)
                    done.set()
                elif op == "flush":
                    arg.set()
            except OSError as e:   # a full or missing runtime dir: recording goes on
                log.warning("spool: %s failed: %s", op, e)
                self._files.pop(rid, None)


def was_typed(path: Path) -> bool:
    """The start of its text was typed (see Spool.keep)."""
    return path.stem.endswith("-typed")


def spoken(path: Path) -> tuple[float, int]:
    """Sorts recordings in the order they were made: those of this process,
    which are the last ones, by their number, older ones by their time first."""
    m = _NAME.match(path.name)
    pid, rid = int(m[1]), int(m[2])
    if pid == os.getpid():
        return math.inf, rid
    try:
        return path.stat().st_mtime, rid
    except OSError:     # deleted meanwhile (over_cap)
        return 0.0, rid


def _dead(d: Path) -> list[tuple[Path, int]]:
    """The files of daemons that are gone, and their sample rates."""
    # Not ours alone: a file there may be someone else's, not a dictation.
    names = [(p, _NAME.match(p.name)) for p in sorted(d.glob("recording-*.f32"))
             ] if runtime_dir.is_private(d) else []
    return [(p, int(m[3])) for p, m in names
            if m and int(m[1]) != os.getpid() and not _alive(int(m[1]))]


def orphans(directory: Path | None = None) -> list[tuple[Path, np.ndarray, int]]:
    """Recordings a dead daemon left behind: (path, audio, sample_rate), in the
    order they were made. Files of a process still alive are not orphans."""
    out = []
    for p, rate in sorted(_dead(directory or spool_dir()), key=lambda e: spoken(e[0])):
        audio = np.fromfile(p, dtype=np.float32)
        if len(audio) < MIN_SECS * rate:
            p.unlink(missing_ok=True)
            continue
        out.append((p, audio, rate))
    return out


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
