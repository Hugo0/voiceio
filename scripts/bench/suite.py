#!/usr/bin/env python3
"""voiceio's benchmark: one command, one JSON file, no microphone or display.

    python scripts/bench/suite.py fetch --data DIR
    python scripts/bench/suite.py run --data DIR --out new.json
    python scripts/bench/suite.py run --data DIR --out ab.json \\
        --arm old=v1.26.2 --arm new=WORKTREE
    python scripts/bench/suite.py show ab.json

What it measures (`--suite` picks some; the default is all but names,
screen, soak, server and conversation):

    start     `voiceio run` until the hotkey works, split into its steps, as
              an X11 session and as a Wayland session that types with ydotool
    toggle    `voiceio toggle`: from launching the client to the daemon
              getting the message, and to the client's exit
    dictate   whole dictations through the running daemon: the clip plays into
              a fake microphone in real time, "stop" goes over the control
              socket, and the wait ends when the final text is typed. Stopped
              right at the last word and after a pause. Also draft cadence,
              word errors and memory
    screen    the same dictations typed by the real typer into a real window:
              from the last word, and from letting go of the hotkey (hold) or
              pressing it (tap), to the last letter that changed in the
              window, split into recording tail, decoding and typing. Needs a
              running display server: X11 (xdotool, python3-tk) or sway (foot,
              wtype). X11 without a window manager cannot say which window has
              focus, and then typed words are not corrected while speaking
    soak      many short dictations (--soak) through one daemon: does its
              memory level off, and which part of it grows
    idle      CPU, wake-ups and helper processes started per minute while
              nobody dictates
    accuracy  one-shot decodes: word error rate, punctuation and casing
    names     one-shot decodes of made-up sentences (names.json: invented names
              and technical terms, read by Piper voices), without and with the
              word list: how many of the terms are right, how many appear that
              nobody said. Needs piper-tts
    cleanup   the text pipeline on written cases (cleanup_cases.jsonl)
    server    `python -m voiceio.server`: end of speech to final over
              /ws/transcribe, the time to the first audio byte of /tts, and
              both at once. Needs ffmpeg and the engine named by --tts
    conversation
              hands-free turns over /ws/conversation, spoken by --tts: end of
              speech to end_of_turn and to the final, the first partial, and
              turns ended in a pause inside a sentence

An arm is LABEL=REF: a git ref, a directory holding a voiceio checkout, or
WORKTREE. Arms take turns on every single measurement, so a busy or slow
machine hits all of them alike: compare arms of one run, never two runs.
baseline-1.26.2-*.json next to this file are version 1.26.2 on 4-CPU GitHub
runners (each names its CPU and run): the size of things, not an arm.

Audio: Mini LibriSpeech dev-clean-2 (openslr.org/31) with the punctuated text
of LibriSpeech-PC (openslr.org/145), both CC BY 4.0, 150 MB, downloaded by
`fetch` and never committed. `fetch` writes the layout `voiceio learn eval
--dataset DIR/utterances` reads too. Your own dictations are scored with
`voiceio learn eval` and scripts/bench/finalize_latency.py; both share this
suite's metrics (voiceio.learn.metrics).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import random
import shutil
import socket
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))   # the scoring code is this checkout's, for every arm

RATE = 16000
SITES = ("https://www.openslr.org", "https://openslr.elda.org")   # the second is its EU mirror
AUDIO = "/resources/31/dev-clean-2.tar.gz"
TEXT = "/resources/145/manifests.tar.gz"
SUITES = ("start", "toggle", "dictate", "idle", "accuracy", "cleanup", "names", "screen", "soak",
          "server", "conversation")
DEFAULT_SUITES = SUITES[:-5]
READY_TIMEOUT = 300.0
STOPS = {"at once": 0.15, "after a pause": 1.5}     # seconds from the last sample to the press


# ── data ─────────────────────────────────────────────────────────────────

def _write_wav(path: Path, pcm) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def _read_flac(data: bytes):
    import av   # comes with faster-whisper
    import numpy as np
    with av.open(io.BytesIO(data)) as c:
        return np.concatenate([f.to_ndarray().reshape(-1) for f in c.decode(audio=0)]
                              ).astype(np.int16)


def _download(path: str):
    """openslr.org answers 503 when busy: ask the mirror, then both once more."""
    for i, site in enumerate(SITES * 2):
        try:
            return urllib.request.urlopen(site + path, timeout=60)
        except OSError as e:
            if i == len(SITES) * 2 - 1:
                raise
            print(f"  {site}: {e}", flush=True)
            time.sleep(5 * i)


def fetch(data: Path, utterances: int = 200) -> None:
    """Download and lay out: `utterances` single sentences, and dictations made
    of consecutive sentences of one reader, 0.4 to 0.9 s apart."""
    import numpy as np
    if (data / "dictations" / "test.jsonl").exists():
        return
    data.mkdir(parents=True, exist_ok=True)
    print("downloading LibriSpeech dev-clean-2 and LibriSpeech-PC (150 MB, CC BY 4.0)…", flush=True)
    with _download(TEXT) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:
            if m.name.endswith("dev-clean.json"):
                text = {Path(d["audio_filepath"]).stem: d["text"]
                        for d in map(json.loads, t.extractfile(m).read().decode().splitlines())}
                break
    clips = {}
    with _download(AUDIO) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:
            stem = Path(m.name).stem
            if m.name.endswith(".flac") and stem in text:
                clips[stem] = _read_flac(t.extractfile(m).read())
    rng = random.Random(1)
    names = sorted(clips)
    picked = sorted(rng.sample(names, min(utterances, len(names))))
    _dataset(data / "utterances", [(n, clips[n], text[n]) for n in picked])

    chapters: dict[str, list[str]] = {}
    for n in names:
        chapters.setdefault(n.rsplit("-", 1)[0], []).append(n)
    takes = []
    keys = sorted(chapters)
    rng.shuffle(keys)
    for i, key in enumerate(keys):
        want = (5, 15, 40)[i % 3]
        parts, words, secs, last = [], [], 0.0, None
        for n in chapters[key]:
            number = int(n.rsplit("-", 1)[1])
            if last is not None and number != last + 1:   # a sentence is missing
                parts, words, secs = [], [], 0.0
            last = number
            if parts:
                parts.append(np.zeros(int(rng.uniform(0.4, 0.9) * RATE), dtype=np.int16))
            parts.append(clips[n])
            words.append(text[n])
            secs = sum(map(len, parts)) / RATE
            if secs >= want:
                break
        if want <= secs <= want * 2:
            takes.append((f"{want}s-{key}", np.concatenate(parts), " ".join(words)))
    _dataset(data / "dictations", takes)
    print(f"{len(picked)} utterances, {len(takes)} dictations in {data}")


def _dataset(folder: Path, rows: list) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, pcm, text in rows:
        path = folder / f"{name}.wav"
        _write_wav(path, pcm)
        lines.append(json.dumps({"file_name": str(path.resolve()), "text": text,
                                 "secs": round(len(pcm) / RATE, 2), "source": "librispeech"}))
    (folder / "test.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rows(folder: Path) -> list[dict]:
    return [json.loads(x) for x in (folder / "test.jsonl").read_text(encoding="utf-8").splitlines()]


# ── arms and their environment ───────────────────────────────────────────

class Arm:
    def __init__(self, spec: str, work: Path) -> None:
        self.label, _, ref = spec.partition("=")
        ref, *settings = ref.split(",")
        ref = ref or "WORKTREE"
        self.settings = settings    # lines of [model] in this arm's config.toml
        if ref == "WORKTREE":
            self.tree = REPO
        elif (Path(ref) / "voiceio" / "__init__.py").exists():
            self.tree = Path(ref).resolve()
        else:
            self.tree = work / f"tree-{self.label}"
            self.tree.mkdir()
            tar = subprocess.run(["git", "-C", str(REPO), "archive", ref, "voiceio"],
                                 check=True, capture_output=True).stdout
            subprocess.run(["tar", "x", "-C", str(self.tree)], input=tar, check=True)
        self.ref = ref

    def describe(self) -> dict:
        version = next(line.split('"')[1] for line in
                       (self.tree / "voiceio" / "__init__.py").read_text().splitlines()
                       if line.startswith("__version__"))
        out = {"ref": self.ref, "version": version}
        if self.settings:
            out["settings"] = self.settings
        with contextlib.suppress(subprocess.CalledProcessError, OSError):
            rev = "HEAD" if self.ref == "WORKTREE" else self.ref
            out["commit"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", rev],
                                           check=True, capture_output=True, text=True).stdout.strip()
        return out


# Helper programs of a desktop session, as stubs: each notes that it was
# started (its name only) and answers the way a healthy one would.
_STUBS = {
    "xdotool": "", "xclip": "", "wl-copy": "", "pgrep": "echo 4242",
    "ydotool": 'echo "Usage: ydotool; YDOTOOL_SOCKET"', "systemctl": "",
}
SESSIONS = {
    "x11": {"env": {"XDG_SESSION_TYPE": "x11", "XDG_CURRENT_DESKTOP": "XFCE", "DISPLAY": ":99",
                    "XAUTHORITY": "/dev/null", "XDG_SESSION_DESKTOP": "xfce"},
            "tools": ("xdotool", "xclip", "systemctl", "pgrep")},
    "wayland": {"env": {"XDG_SESSION_TYPE": "wayland", "XDG_CURRENT_DESKTOP": "KDE",
                        "WAYLAND_DISPLAY": "wayland-99", "DISPLAY": ":99",
                        "XDG_SESSION_DESKTOP": "KDE"},
                "tools": ("ydotool", "wl-copy", "systemctl", "pgrep")},
}


class Sandbox:
    """A home of its own for one arm: config, state, sockets, stub tools."""

    def __init__(self, arm: Arm, model: str, session: str | None = None,
                 display: dict | None = None) -> None:
        self.arm = arm
        self.dir = Path(tempfile.mkdtemp(prefix="vio-"))   # short: AF_UNIX paths
        self.run = self.dir / "run"
        self.run.mkdir(mode=0o700)
        self.helpers = self.dir / "helpers.log"
        cfg = self.dir / "cfg" / "voiceio"
        cfg.mkdir(parents=True)
        self.config = cfg / "config.toml"
        self.config.write_text(
            "\n".join(["[model]", f'name = "{model}"', *arm.settings])
            + '\n[hotkey]\nbackend = "socket"\n'
            '[tts]\nenabled = false\n[bubble]\nenabled = false\n')
        keep = {k: v for k, v in os.environ.items()
                if not k.startswith(("XDG_", "WAYLAND", "DISPLAY", "XAUTH", "GTK_", "QT_", "XMOD",
                                     "PYTHON", "VOICEIO", "BENCH_"))}
        cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        self.env = {**keep, "HOME": str(self.dir), "PYTHONPATH": str(arm.tree),
                    "XDG_RUNTIME_DIR": str(self.run), "XDG_CONFIG_HOME": str(self.dir / "cfg"),
                    "XDG_STATE_HOME": str(self.dir / "state"),
                    "XDG_DATA_HOME": str(self.dir / "data"), "XDG_CACHE_HOME": cache,
                    "HF_HOME": os.environ.get("HF_HOME") or cache + "/huggingface",
                    "HF_HUB_DISABLE_XET": "1"}
        self.env.update(display or {})
        if session:
            tools = self.dir / "bin"
            tools.mkdir()
            for name in SESSIONS[session]["tools"]:
                stub = tools / name
                stub.write_text(f'#!/bin/sh\necho {name} >> "{self.helpers}"\n{_STUBS[name]}\n')
                stub.chmod(0o755)
            self.env.update(SESSIONS[session]["env"], PATH=str(tools))

    def python(self, *args: str, env: dict | None = None, **popen) -> subprocess.Popen:
        """Python with this arm's voiceio. Started in the sandbox, never in a
        checkout: `-c` and `-m` import from the current directory first."""
        return subprocess.Popen([sys.executable, *args], cwd=self.dir,
                                env={**self.env, **(env or {})}, **popen)

    def check_tree(self) -> None:
        p = self.python("-c", "import voiceio; print(voiceio.__file__)", stdout=subprocess.PIPE,
                        text=True)
        got = Path(p.communicate()[0].strip()).resolve()
        if not got.is_relative_to(self.arm.tree.resolve()):
            raise SystemExit(f"arm {self.arm.label} would run {got}, not {self.arm.tree}")

    @property
    def socket(self) -> Path:
        return self.run / "voiceio.sock"

    def helper_starts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        if self.helpers.exists():
            for name in self.helpers.read_text().split():
                out[name] = out.get(name, 0) + 1
        return out

    def close(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


class Daemon:
    """`voiceio run` with a fake sound card (probe.py)."""

    def __init__(self, box: Sandbox, *, typer: str = "") -> None:
        self.box = box
        self.events_path = box.dir / f"events-{time.monotonic_ns()}.jsonl"
        self.events_path.touch()
        self.log = open(box.dir / "daemon.log", "a")
        self.t0 = time.monotonic()
        self.proc = box.python(
            str(HERE / "probe.py"), "daemon", str(self.events_path),
            stdin=subprocess.PIPE, stdout=self.log, stderr=self.log, text=True,
            env={"BENCH_TYPER": typer} if typer else None)

    def events(self) -> list[dict]:
        text = self.events_path.read_text(encoding="utf-8")
        return [json.loads(line) for line in text[:text.rfind("\n") + 1].splitlines()]

    def wait(self, event: str, *, after: float = 0.0, timeout: float = READY_TIMEOUT) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for e in self.events():
                if e["event"] == event and e["t"] >= after:
                    return e
            if self.proc.poll() is not None:
                break
            time.sleep(0.02)
        tail = (self.box.dir / "daemon.log").read_text(errors="replace")[-3000:]
        raise RuntimeError(f"{self.box.arm.label}: no '{event}' event "
                           f"(daemon exit code {self.proc.poll()})\n{tail}")

    def send(self, command: str) -> float:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            t = time.monotonic()
            s.sendto(command.encode(), str(self.box.socket))
        return t

    def state(self) -> str:
        try:
            return (self.box.run / "voiceio.state").read_text()
        except OSError:
            return ""

    def wait_state(self, want: str, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        while self.state() != want:
            if time.monotonic() > deadline:
                raise RuntimeError(f"daemon stayed {self.state()!r}, wanted {want!r}")
            time.sleep(0.01)

    def play(self, wav: str) -> None:
        self.proc.stdin.write(f"play {wav}\n")
        self.proc.stdin.flush()

    def memory(self, command: str = "memory") -> dict:
        asked = time.monotonic()
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()
        return self.wait("memory", after=asked)

    def pids(self) -> list[int]:
        return _family(self.proc.pid)

    def stop(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(25)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdin.close()
        self.log.close()


# ── /proc ────────────────────────────────────────────────────────────────

def _family(pid: int) -> list[int]:
    """The process and its descendants (Linux; only itself elsewhere)."""
    parents = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError, IndexError, ValueError):
            parents[int(stat.parent.name)] = int(stat.read_text().rsplit(")", 1)[1].split()[1])
    out = [pid]
    for p in out:
        out += [c for c, parent in parents.items() if parent == p]
    return out


def _cpu_and_wakeups(pids: list[int]) -> tuple[float, int]:
    ticks = switches = 0
    for pid in pids:
        with contextlib.suppress(OSError):
            f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            ticks += int(f[11]) + int(f[12])
        for status in Path(f"/proc/{pid}/task").glob("*/status"):
            with contextlib.suppress(OSError):
                for line in status.read_text().splitlines():
                    if line.startswith("voluntary_ctxt"):
                        switches += int(line.split()[1])
    return ticks / os.sysconf("SC_CLK_TCK"), switches


def _memory_mb(pids: list[int]) -> float:
    """Proportional share: two worker processes share the model's file pages."""
    kb = 0
    for pid in pids:
        with contextlib.suppress(OSError):
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    kb += int(line.split()[1])
    return round(kb / 1024, 1)


# ── suites: each returns {arm label: results} ────────────────────────────

def _turns(arms: list, n: int):
    """n rounds over the arms, the order rotating."""
    for i in range(n):
        k = i % len(arms)
        yield from arms[k:] + arms[:k]


def _stats(xs: list[float], digits: int = 3) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    return {"n": len(s), "median": round(statistics.median(s), digits),
            "p90": round(s[min(len(s) - 1, int(len(s) * 0.9))], digits),
            "p95": round(s[min(len(s) - 1, int(len(s) * 0.95))], digits),
            "min": round(s[0], digits), "max": round(s[-1], digits)}


def suite_start(arms: list[Arm], a) -> dict:
    """The first start of each arm is thrown away: it fills the disk cache."""
    out: dict = {arm.label: {} for arm in arms}
    for session in SESSIONS:
        seen: dict = {arm.label: [] for arm in arms}
        for i, arm in enumerate(_turns(arms, a.rounds + 1)):
            box = Sandbox(arm, a.model, session)
            d = Daemon(box)
            try:
                d.wait("hotkeys")
                at = {e["event"]: e["t"] - d.t0 for e in reversed(d.events())}
                if i >= len(arms):
                    seen[arm.label].append(at)
            finally:
                d.stop()
                box.close()
        for label, runs in seen.items():
            steps = ("python", "imports", "model", "init", "mic_open", "hotkeys")
            out[label][session] = {
                s: _stats([r[s] for r in runs if s in r]) for s in steps}
    return out


def suite_toggle(arms: list[Arm], a) -> dict:
    got: dict = {arm.label: ([], []) for arm in arms}
    boxes = {arm.label: Sandbox(arm, a.model) for arm in arms}
    code = "import sys; sys.argv[1:] = ['toggle']; from voiceio.cli import _entry_point; _entry_point()"
    for i, arm in enumerate(_turns(arms, a.clients + 1)):
        box = boxes[arm.label]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            box.socket.unlink(missing_ok=True)
            s.bind(str(box.socket))
            s.settimeout(30)
            t0 = time.monotonic()
            p = box.python("-c", code)
            assert s.recv(64) == b"toggle"
            heard = time.monotonic() - t0
            p.wait()
            if i >= len(arms):
                got[arm.label][0].append(heard)
                got[arm.label][1].append(time.monotonic() - t0)
    floor = []
    for _ in range(a.clients):
        t0 = time.monotonic()
        boxes[arms[0].label].python("-c", "pass").wait()
        floor.append(time.monotonic() - t0)
    for box in boxes.values():
        box.close()
    return {label: {"heard": _stats(h, 4), "exit": _stats(e, 4), "bare_python": _stats(floor, 4)}
            for label, (h, e) in got.items()}


def _pick_dictations(rows: list[dict], per_length: int) -> list[dict]:
    out, count = [], {}
    for r in rows:
        kind = Path(r["file_name"]).name.split("-")[0]
        if count.setdefault(kind, 0) < per_length:
            count[kind] += 1
            out.append({**r, "kind": kind})
    return out


def suite_dictate(arms: list[Arm], a) -> dict:
    """Stop styles: "at once" presses 150 ms after the last sample of speech
    (the recordings end in a little silence of their own), "after a pause"
    1.5 s after it, as someone who reads the text before pressing."""
    from voiceio.learn import metrics
    rows = _pick_dictations(_rows(a.data / "dictations"), a.dictations)
    part, parts = map(int, a.part.split("/"))
    rows = rows[part - 1::parts]
    boxes = {arm.label: Sandbox(arm, a.model) for arm in arms}
    daemons = {label: Daemon(box, typer="texts") for label, box in boxes.items()}
    runs: dict = {arm.label: [] for arm in arms}
    memory: dict = {}
    try:
        for d in daemons.values():
            d.wait("hotkeys")
        time.sleep(3)
        for label, d in daemons.items():
            memory[label] = {"ready_mb": _memory_mb(d.pids())}
        for i, row in enumerate(rows):
            for style, pause in STOPS.items():
                if a.stop and style != a.stop:
                    continue
                k = i % len(arms)
                for arm in arms[k:] + arms[:k]:
                    d = daemons[arm.label]
                    begin = d.send("toggle")
                    d.wait_state("recording")
                    d.play(row["file_name"])
                    start = d.wait("speech_start", after=begin)["t"]
                    end = d.wait("speech_end", after=begin)["t"]
                    time.sleep(max(0.0, end + pause - time.monotonic()))
                    stop = d.send("toggle")
                    done = d.wait("commit", after=stop, timeout=120)
                    d.wait_state("idle")
                    shown = [e for e in d.events()
                             if e["event"] == "draft" and begin < e["t"] < stop]
                    drafts = [e["t"] for e in shown]
                    al = metrics.align(row["text"], done["text"])
                    runs[arm.label].append({
                        "kind": row["kind"], "style": style, "secs": row["secs"],
                        "stop_to_text": done["t"] - stop,
                        "first_draft": drafts[0] - start if drafts else None,
                        "draft_gaps": [y - x for x, y in zip(drafts, drafts[1:])],
                        "errors": al.errors, "ref_words": al.ref_words,
                        # What a typer was given, [at (0 is the stop), text]: public speech.
                        "shown": [[round(e["t"] - stop, 2), e["text"]] for e in [*shown, done]]})
                    time.sleep(1.0)   # past the 0.8 s debounce, and let decodes drain
                    runs[arm.label][-1].update(
                        memory_mb=_memory_mb(d.pids()), at=(begin, stop, done["t"]))
            print(f"  dictation {i + 1}/{len(rows)} ({row['kind']}): " + ", ".join(
                f"{label} {r[-1]['stop_to_text']:.2f}s" for label, r in runs.items()), flush=True)
        for label, d in daemons.items():
            memory[label]["after_mb"] = _memory_mb(d.pids())
        time.sleep(15)      # a decode is noted when it ends, which can be long after the stop
        for label, d in daemons.items():
            decodes = [e for e in d.events() if e["event"] == "decode"]
            for r in runs[label]:
                begin, stop, done = r.pop("at")
                # [asked for at (0 is the stop), seconds, of audio, lane, final]
                r["decodes"] = [
                    [round(e["start"] - stop, 2), e["secs"], e["audio"], e["lane"], e["final"]]
                    for e in decodes if e["start"] < done and e["start"] + e["secs"] > begin]
    finally:
        for d in daemons.values():
            d.stop()
        for box in boxes.values():
            box.close()
    out = {}
    for label, rs in runs.items():
        waits = {}
        for style in ("at once", "after a pause"):
            for kind in ("all", *dict.fromkeys(r["kind"] for r in rs)):
                waits[f"{style}, {kind}"] = _stats(
                    [r["stop_to_text"] for r in rs
                     if r["style"] == style and kind in ("all", r["kind"])])
        out[label] = {
            "stop_to_text": waits,
            "first_draft": _stats([r["first_draft"] for r in rs if r["first_draft"]]),
            "draft_gap": _stats([g for r in rs for g in r["draft_gaps"]]),
            "wer": round(sum(r["errors"] for r in rs) / max(1, sum(r["ref_words"] for r in rs)), 4),
            "ref_words": sum(r["ref_words"] for r in rs),
            **memory[label],
            "runs": [{k: [round(g, 2) for g in v] if k == "draft_gaps"
                      else round(v, 3) if isinstance(v, float) else v
                      for k, v in r.items()} for r in rs]}
    return out


def _display() -> tuple[dict, list[str]]:
    """The running display server: the environment that reaches it, and the
    command that opens window.py on it."""
    env = os.environ
    python = "/usr/bin/python3"     # the one that has python3-tk
    window = str(HERE / "window.py")
    if env.get("SWAYSOCK"):
        return ({"XDG_SESSION_TYPE": "wayland", "XDG_CURRENT_DESKTOP": "sway",
                 "SWAYSOCK": env["SWAYSOCK"],
                 # Absolute: each daemon has a runtime folder of its own.
                 "WAYLAND_DISPLAY": str(Path(env["XDG_RUNTIME_DIR"]) / env["WAYLAND_DISPLAY"])},
                ["foot", "--app-id", "foot", "--", python, window, "tty"])
    if env.get("DISPLAY"):
        return {"XDG_SESSION_TYPE": "x11", "DISPLAY": env["DISPLAY"],
                **({"XAUTHORITY": env["XAUTHORITY"]} if "XAUTHORITY" in env else {})}, [
                python, window, "tk"]
    raise SystemExit("the screen suite needs a display: run it under xvfb-run or sway")


class Window:
    """window.py on the running display, and what its text was when."""

    def __init__(self, command: list[str], folder: Path) -> None:
        self.path = folder / "window.jsonl"
        self.path.touch()
        self.proc = subprocess.Popen([*command, str(self.path)], start_new_session=True)
        deadline = time.monotonic() + 30
        while not self.changes():
            if time.monotonic() > deadline or self.proc.poll() is not None:
                raise RuntimeError("the window never got focus")
            time.sleep(0.05)

    def changes(self) -> list[tuple[float, str]]:
        out, text = [], ""
        raw = self.path.read_text(encoding="utf-8")
        for line in raw[:raw.rfind("\n") + 1].splitlines():
            e = json.loads(line)
            text = text[:e["keep"]] + e["add"]
            out.append((e["t"], text))
        return out

    def settled(self, secs: float = 1.5) -> list[tuple[float, str]]:
        """The changes, once there was none for `secs`."""
        while time.monotonic() - (seen := self.changes())[-1][0] < secs:
            time.sleep(0.1)
        return seen

    def clear(self) -> None:
        request = Path(f"{self.path}.clear")
        request.touch()
        deadline = time.monotonic() + 30
        while request.exists() or self.changes()[-1][1]:
            if time.monotonic() > deadline:
                raise RuntimeError("the window did not empty its field")
            time.sleep(0.05)

    def close(self) -> None:
        self.proc.terminate()
        self.proc.wait(10)


def suite_screen(arms: list[Arm], a) -> dict:
    """Two ways to stop, both 150 ms after the last sample of speech: "hold"
    lets go of a held hotkey (the recording then goes on for
    hotkey.release_tail_ms), "tap" presses it again."""
    from voiceio import focus
    from voiceio.learn import metrics
    rows = _pick_dictations(_rows(a.data / "dictations"), a.dictations)
    part, parts = map(int, a.part.split("/"))
    rows = rows[part - 1::parts]
    display, command = _display()
    folder = Path(tempfile.mkdtemp(prefix="vio-win-"))
    window = Window(command, folder)
    known = focus.focused_identity() is not None
    print(f"  voiceio {'can' if known else 'cannot'} tell which window has focus", flush=True)
    boxes = {arm.label: Sandbox(arm, a.model, display=display) for arm in arms}
    daemons = {label: Daemon(box, typer="real") for label, box in boxes.items()}
    runs: dict = {arm.label: [] for arm in arms}
    try:
        for d in daemons.values():
            d.wait("hotkeys")
        time.sleep(3)
        for i, row in enumerate(rows):
            for style, press, release in (("hold", "press", "release"), ("tap", "toggle", "toggle")):
                k = i % len(arms)
                for arm in arms[k:] + arms[:k]:
                    d = daemons[arm.label]
                    window.clear()
                    begin = d.send(press)
                    d.wait_state("recording")
                    d.play(row["file_name"])
                    end = d.wait("speech_end", after=begin)["t"]
                    time.sleep(max(0.0, end + 0.15 - time.monotonic()))
                    stop = d.send(release)
                    d.wait_state("idle", timeout=180)
                    seen = [c for c in window.settled() if c[0] >= begin]
                    # A stop that changed nothing on screen settles at once:
                    # stay past the 0.8 s debounce.
                    time.sleep(max(0.0, stop + 1.5 - time.monotonic()))
                    text = seen[-1][1] if seen else ""
                    events = d.events()
                    typing = [e for e in events if e["event"] == "typing" and e["start"] >= stop]
                    last = max([t for t, _ in seen if t >= stop], default=stop)
                    first = min((e["start"] for e in typing), default=last)
                    al = metrics.align(row["text"], text)
                    runs[arm.label].append({
                        "kind": row["kind"], "style": style, "secs": row["secs"],
                        "speech_to_screen": last - end, "key_to_screen": last - stop,
                        "key_to_typing": first - stop, "typing": last - first,
                        "typed": sum(e["chars"] for e in typing if e["what"] != "delete_chars"),
                        "deleted": sum(e["chars"] for e in typing if e["what"] == "delete_chars"),
                        "chars": len(text), "lost": sum(
                            e["chars"] * (-1 if e["what"] == "delete_chars" else 1)
                            for e in events if e["event"] == "typing" and e["start"] >= begin
                        ) - len(text), "errors": al.errors, "ref_words": al.ref_words,
                        "decodes": [[round(e["start"] - stop, 2), e["secs"], e["audio"], e["final"]]
                                    for e in events if e["event"] == "decode"
                                    and begin < e["start"] < last and e["start"] + e["secs"] > stop]})
            print(f"  dictation {i + 1}/{len(rows)} ({row['kind']}): " + ", ".join(
                f"{label} {r[-1]['key_to_typing']:.2f}+{r[-1]['typing']:.2f}s"
                for label, r in runs.items()), flush=True)
    finally:
        for d in daemons.values():
            d.stop()
        for box in boxes.values():
            box.close()
        window.close()
        shutil.rmtree(folder, ignore_errors=True)
    out = {}
    for label, rs in runs.items():
        out[label] = {style: {what: _stats([r[what] for r in rs if r["style"] == style])
                              for what in ("speech_to_screen", "key_to_screen", "key_to_typing",
                                           "typing", "typed", "deleted")}
                      for style in ("hold", "tap")}
        out[label]["focus_known"] = known
        out[label]["wer"] = round(sum(r["errors"] for r in rs)
                                  / max(1, sum(r["ref_words"] for r in rs)), 4)
        out[label]["runs"] = [{k: round(v, 3) if isinstance(v, float) else v
                               for k, v in r.items()} for r in rs]
    return out


def suite_soak(arms: list[Arm], a) -> dict:
    """Single sentences, every one of them in turn, then again. The arms run
    side by side, each in its own process, and stop 150 ms after the speech."""
    rows = _rows(a.data / "utterances")
    boxes = {arm.label: Sandbox(arm, a.model) for arm in arms}
    daemons = {label: Daemon(box, typer="1") for label, box in boxes.items()}
    seen: dict = {arm.label: [] for arm in arms}
    spoken = 0.0
    t0 = time.monotonic()

    def note(i: int, command: str = "memory") -> None:
        for label, d in daemons.items():
            parts = {k: v for k, v in d.memory(command).items() if k not in ("t", "event")}
            seen[label].append({"dictations": i, "minutes": round((time.monotonic() - t0) / 60, 1),
                                "speech_min": round(spoken / 60, 1), **parts,
                                "all_processes": _memory_mb(d.pids())})
            print(f"  {label} {seen[label][-1]}", flush=True)
    try:
        for d in daemons.values():
            d.wait("hotkeys")
        time.sleep(3)
        note(0)
        for i in range(a.soak):
            row = rows[i % len(rows)]
            spoken += row["secs"]
            begun = {label: d.send("toggle") for label, d in daemons.items()}
            for label, d in daemons.items():
                d.wait_state("recording")
                d.play(row["file_name"])
            for label, d in daemons.items():
                d.wait("speech_end", after=begun[label])
            time.sleep(0.15)
            stop = {label: d.send("toggle") for label, d in daemons.items()}
            for d in daemons.values():
                d.wait_state("idle")
            time.sleep(max(0.0, max(stop.values()) + 1.2 - time.monotonic()))
            if (i + 1) % 10 == 0:
                note(i + 1)
        note(a.soak, "trim")
    finally:
        for d in daemons.values():
            d.stop()
        for box in boxes.values():
            box.close()
    return {label: {"start_mb": rs[0]["private"], "end_mb": rs[-2]["private"],
                    "after_trim_mb": rs[-1]["private"], "samples": rs} for label, rs in seen.items()}


def suite_idle(arms: list[Arm], a) -> dict:
    out: dict = {arm.label: {} for arm in arms}
    if not Path("/proc/self/stat").exists():
        return {label: {"skipped": "needs /proc"} for label in out}
    for session in SESSIONS:
        boxes = [Sandbox(arm, a.model, session) for arm in arms]
        daemons = [Daemon(box) for box in boxes]
        try:
            for d in daemons:
                d.wait("hotkeys")
            time.sleep(12)   # past start-up work and the first watchdog round
            before = [(_cpu_and_wakeups(d.pids()), d.box.helper_starts()) for d in daemons]
            time.sleep(a.idle_secs)
            for arm, d, ((cpu0, sw0), h0) in zip(arms, daemons, before):
                cpu1, sw1 = _cpu_and_wakeups(d.pids())
                h1 = d.box.helper_starts()
                minutes = a.idle_secs / 60
                out[arm.label][session] = {
                    "cpu_percent": round((cpu1 - cpu0) / a.idle_secs * 100, 2),
                    "wakeups_per_sec": round((sw1 - sw0) / a.idle_secs, 1),
                    "helpers_per_min": round((sum(h1.values()) - sum(h0.values())) / minutes, 1),
                    "helpers": {k: v - h0.get(k, 0) for k, v in h1.items() if v > h0.get(k, 0)},
                    "log_lines": (d.box.dir / "daemon.log").read_text(errors="replace").count("\n")}
        finally:
            for d in daemons:
                d.stop()
            for box in boxes:
                box.close()
    return out


def _probe(arm: Arm, a, mode: str, *args: str, env: dict | None = None) -> list[dict]:
    box = Sandbox(arm, a.model)
    try:
        out = box.dir / "out.jsonl"
        if box.python(str(HERE / "probe.py"), mode, str(out), *args, env=env).wait():
            raise RuntimeError(f"{arm.label}: probe.py {mode} failed")
        return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    finally:
        box.close()


def suite_accuracy(arms: list[Arm], a) -> dict:
    """Not interleaved: for errors, not for speed claims."""
    from voiceio.learn import metrics
    picked = a.data / f"accuracy-{a.utterances}.jsonl"
    picked.write_text("\n".join(map(json.dumps, _rows(a.data / "utterances")[:a.utterances])) + "\n")
    out = {}
    for arm in arms:
        head, *rows = _probe(arm, a, "decode", a.model, str(picked))
        words = errors = final_errors = loops = 0
        punct = metrics.PunctuationScore()
        for r in rows:
            al = metrics.align(r["ref"], r["raw"])
            words += al.ref_words
            errors += al.errors
            final_errors += metrics.align(r["ref"], r["text"]).errors
            loops += metrics.count_repetitions(r["raw"])
            punct += metrics.punctuation(r["ref"], r["text"])
        audio = sum(r["secs"] for r in rows)
        out[arm.label] = {
            "decoder": head["decoder"], "clips": len(rows), "ref_words": words,
            "wer_raw": round(errors / words, 4), "wer_final": round(final_errors / words, 4),
            "punctuation_f1": round(punct.f1, 4), "casing": round(punct.casing, 4),
            "loops": loops, "speed_x_realtime": round(audio / sum(r["took"] for r in rows), 2)}
    return out


# Four readers: two American, one Scottish, one Northern English voice.
VOICES = ("en_US-lessac-medium", "en_US-ryan-medium", "en_GB-alba-medium",
          "en_GB-northern_english_male-medium")


def _speak_names(folder: Path, cases: dict) -> None:
    """Every sentence by every voice, as 16 kHz wavs and a test.jsonl."""
    import re

    import av
    import numpy as np
    from piper import PiperVoice
    from piper.download_voices import download_voice
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in cases.get("voices", VOICES):
        download_voice(name, folder)
        voice = PiperVoice.load(folder / f"{name}.onnx")
        for i, (text, terms) in enumerate(cases["sentences"]):
            say = re.sub(r"\w+", lambda m: cases["say"].get(m.group(), m.group()), text)
            pcm = np.concatenate([c.audio_int16_array for c in voice.synthesize(say)])
            frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = voice.config.sample_rate
            to16k = av.AudioResampler(format="s16", layout="mono", rate=RATE)
            pcm = np.concatenate([f.to_ndarray().reshape(-1)
                                  for f in [*to16k.resample(frame), *to16k.resample(None)]])
            quiet = np.random.default_rng(i).normal(0, 20, RATE * 3 // 10).astype(np.int16)
            rows.append((f"{name}-{i:02}", np.concatenate([quiet, pcm.astype(np.int16), quiet]),
                         text))
    _dataset(folder, rows)


def suite_names(arms: list[Arm], a) -> dict:
    """The word list holds every term of the sentences and twice as many that
    nobody says. "invented" counts list words in the text beyond those said."""
    from voiceio.learn import metrics
    cases = json.loads((HERE / a.names).read_text(encoding="utf-8"))
    folder = a.data / Path(a.names).stem
    if not (folder / "test.jsonl").exists():
        _speak_names(folder, cases)
    listed = cases["vocabulary"]
    terms_of = dict(cases["sentences"])
    (folder / "vocabulary.txt").write_text("\n".join(listed) + "\n", encoding="utf-8")
    out: dict = {arm.label: {} for arm in arms}
    for arm in arms:
        for kind, env in (("without list", None),
                          ("with list", {"BENCH_VOCABULARY": str(folder / "vocabulary.txt")})):
            _, *rows = _probe(arm, a, "decode", a.model, str(folder / "test.jsonl"), env=env)
            said = right = spelled = invented = errors = words = 0
            missed = []
            for r in rows:
                terms = terms_of[r["ref"]]
                n, hit = metrics.term_hits(r["ref"], r["text"], terms)
                cased = sum(t in r["text"] for t in terms)
                # "notion" written as the listed Notion counts too.
                extra = [t for t in listed if t not in terms
                         and metrics.term_hits(t, r["text"], [t])[1]
                         and (t in r["text"] or not metrics.term_hits(r["ref"], t, [t])[0])]
                al = metrics.align(r["ref"], r["text"])
                said, right, spelled = said + n, right + hit, spelled + cased
                invented, errors, words = (invented + len(extra), errors + al.errors,
                                           words + al.ref_words)
                if hit < n or extra:
                    missed.append({"ref": r["ref"], "got": r["text"], "invented": extra})
            took = [r["took"] for r in rows]
            out[arm.label][kind] = {
                "clips": len(rows), "terms_said": said, "terms_right": round(right / said, 4),
                "terms_right_and_cased": round(spelled / said, 4), "invented": invented,
                "wer": round(errors / words, 4), "took": _stats(took), "missed": missed}
    return out


def suite_cleanup(arms: list[Arm], a) -> dict:
    out = {}
    for arm in arms:
        rows = _probe(arm, a, "pipeline", str(HERE / "cleanup_cases.jsonl"))
        wrong = [r for r in rows if r["got"] != r["want"]]
        out[arm.label] = {"cases": len(rows), "right": len(rows) - len(wrong),
                          "wrong": [{k: r[k] for k in ("kind", "said", "want", "got")} for r in wrong]}
    return out


@contextlib.asynccontextmanager
async def _server(arm: Arm, a, http, port: int):
    """`python -m voiceio.server` of that arm, ready: (its URL, its process)."""
    import asyncio

    import aiohttp
    if not shutil.which("ffmpeg"):
        raise SystemExit("the server suites need ffmpeg")
    box = Sandbox(arm, a.model)
    proc = box.python(
        "-m", "voiceio.server", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={"VOICE_PORT": str(port), "VOICE_MODEL": a.model, "VOICE_TTS_ENGINE": a.tts})
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(int(READY_TIMEOUT * 2)):
            if proc.poll() is not None:
                raise SystemExit(f"arm {arm.label}: the server ended ({proc.returncode})")
            try:
                async with http.get(base + "/health") as r:
                    if r.status == 200:
                        break
            except aiohttp.ClientError:
                await asyncio.sleep(0.5)
        yield base, proc
    finally:
        proc.terminate()
        proc.wait(60)
        box.close()


def suite_server(arms: list[Arm], a) -> dict:
    """The path a remote client takes. "tts_first_audio" is the plain /tts,
    whose first byte comes when synthesis is over; "streamed" asks for it as
    it is made (an older version ignores that). The last two rows
    are a conversation: a transcription while a long reply is being spoken, and
    a short reply after the client has cut a long one off."""
    import asyncio

    import aiohttp

    say = ("The build is green. Four tests were slow, and one of them took nine seconds. "
           "Shall I look into it now, or wait until tomorrow?")

    async def one_arm(arm: Arm, port: int) -> dict:
        waits, first, streamed, alone, beside, after = [], [], [], [], [], []

        async def speak(http, text: str, **options) -> float:
            t = time.monotonic()
            async with http.post(base + "/tts", json={"text": text, **options}) as r:
                if r.status != 200:
                    raise SystemExit(f"/tts answered {r.status}: is {a.tts} installed?")
                await r.content.read(1)
                took = time.monotonic() - t
                await r.read()
            return took

        async def transcribe(http, clip: bytes) -> float:
            t = time.monotonic()
            async with http.post(base + "/transcribe", data=clip) as r:
                assert r.status == 200
                await r.read()
            return time.monotonic() - t

        async with aiohttp.ClientSession() as http:
            async with _server(arm, a, http, port) as (base, proc):
                for row in _pick_dictations(_rows(a.data / "dictations"), max(1, a.dictations // 2)):
                    with wave.open(row["file_name"]) as w:
                        pcm = w.readframes(w.getnframes())
                    async with http.ws_connect(base + "/ws/transcribe") as ws:
                        assert (await ws.receive_json())["type"] == "ready"
                        due = time.monotonic()
                        for i in range(0, len(pcm), 3200):
                            await ws.send_bytes(pcm[i:i + 3200])
                            due += 0.1
                            await asyncio.sleep(max(0.0, due - time.monotonic()))
                        end = time.monotonic()
                        await ws.send_json({"type": "stop"})
                        async for msg in ws:
                            if json.loads(msg.data)["type"] == "final":
                                waits.append(time.monotonic() - end)
                                break
                await speak(http, say)   # loads the voice
                clip = Path(min(_rows(a.data / "dictations"), key=lambda r: r["secs"])["file_name"]
                            ).read_bytes()
                for _ in range(a.rounds):
                    first.append(await speak(http, say))
                    streamed.append(await speak(http, say, stream=True))
                    alone.append(await transcribe(http, clip))
                    long = asyncio.create_task(speak(http, say * 12))
                    await asyncio.sleep(0.5)
                    beside.append(await transcribe(http, clip))
                    await long
                    long = asyncio.create_task(speak(http, say * 12))
                    await asyncio.sleep(0.5)
                    long.cancel()
                    await asyncio.gather(long, return_exceptions=True)
                    after.append(await speak(http, "Yes?"))
                memory = _memory_mb(_family(proc.pid))
                t = time.monotonic()
            stopping = time.monotonic() - t
        return {"end_of_speech_to_final": _stats(waits), "tts_engine": a.tts,
                "tts_first_audio": _stats(first), "tts_first_audio_streamed": _stats(streamed),
                "transcribe": _stats(alone),
                "transcribe_while_speaking": _stats(beside),
                "reply_after_interruption": _stats(after), "after_mb": memory,
                "shutdown": round(stopping, 2)}

    return {arm.label: asyncio.run(one_arm(arm, 18790 + i)) for i, arm in enumerate(arms)}


# What is said, with the pauses inside it in seconds, and how each stretch
# should be taken when it stops.
_TURNS = (
    (("Lights off.", "finished"),),
    (("What is the disk at?", "finished"),),
    (("Restart the server, then run the tests again.", "finished"),),
    (("How many people are in the room right now?", "finished"),),
    (("Go with plan A.", "unclear"),),
    (("lights off", "unclear"),),
    (("I think so", "unclear"),),
    (("Umm", "trailing"), 1.2, ("open the second file.", "finished")),
    (("Well, um.", "trailing"), 1.2, ("close all the windows.", "finished")),
    (("Check the tests and.", "trailing"), 1.2, ("tell me which ones are slow.", "finished")),
    (("First the parser,", "trailing"), 1.2, ("then the tests.", "finished")),
    (("Send it to the", "trailing"), 1.2, ("staging server.", "finished")),
    (("I would like to", "unclear"), 0.6, ("go home now.", "finished")),
    (("The build is green.", "finished"), 0.35, ("Two tests were slow.", "finished")),
)


def suite_conversation(arms: list[Arm], a) -> dict:
    """Speech from /tts, sent in real time in frames of 20 ms, silence
    included. Times count from the last loud sample. "wrong_ends" are turns
    that ended in a pause inside a sentence; "kinds" are the maybe_end
    messages that judged a stretch as it should be.

    Good for times. A synthetic voice says half a sentence as if it were whole,
    so whether turns end at the right place is for turn_end.py to measure."""
    import asyncio

    import aiohttp
    import numpy as np

    async def spoken(http, base: str, text: str) -> bytes:
        async with http.post(base + "/tts", json={"text": text}) as r:
            if r.status != 200:
                raise SystemExit(f"/tts answered {r.status}: is {a.tts} installed?")
            with wave.open(io.BytesIO(await r.read())) as w:
                rate, pcm = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), "<i2")
        at = np.arange(0, len(pcm), rate / RATE)
        pcm = np.interp(at, np.arange(len(pcm)), pcm)
        loud = np.flatnonzero(np.abs(pcm) > 0.02 * np.abs(pcm).max())
        return pcm[loud[0]:loud[-1] + 1].astype("<i2").tobytes()

    async def one_arm(arm: Arm, port: int) -> dict:
        ends: dict[str, list[float]] = {}
        finals, after_end, partials, wrong, heard = [], [], [], [], []
        pauses = 0
        async with aiohttp.ClientSession() as http, _server(arm, a, http, port) as (base, _proc):
            speech = {t[0]: await spoken(http, base, t[0])
                      for turn in _TURNS for t in turn if isinstance(t, tuple)}
            try:
                ws = await http.ws_connect(base + "/ws/conversation")
            except aiohttp.WSServerHandshakeError as e:
                return {"skipped": f"/ws/conversation answered {e.status}"}
            for _ in range(60):     # the first conversation fetches the voice model
                async with http.get(base + "/health") as r:
                    if (await r.json()).get("turn_voice", True):
                        break
                await asyncio.sleep(1)
            else:
                raise SystemExit(f"arm {arm.label}: the turn-end model did not load")
            got: list[tuple[float, dict]] = []

            async def listen() -> None:
                async for msg in ws:
                    got.append((time.monotonic(), json.loads(msg.data)))

            due = time.monotonic()

            async def play(pcm: bytes) -> None:
                nonlocal due
                for i in range(0, len(pcm), 640):
                    await ws.send_bytes(pcm[i:i + 640])
                    due += 0.02
                    await asyncio.sleep(max(0.0, due - time.monotonic()))

            listener = asyncio.create_task(listen())
            for _ in range(a.rounds):
                for turn in _TURNS:
                    await play(bytes(int(0.8 * RATE) * 2))
                    got.clear()
                    began = time.monotonic()
                    stretches = [t for t in turn if isinstance(t, tuple)]
                    judged: list[dict | None] = []      # the maybe_end of each stretch

                    def judge() -> None:
                        kinds = [m for _, m in got if m["type"] == "maybe_end"]
                        judged.append(kinds[-1] if len(kinds) > sum(map(bool, judged)) else None)

                    for part in turn:
                        if isinstance(part, float):
                            pauses += 1
                            await play(bytes(int(part * RATE) * 2))
                            wrong += [stretches[0][0] for _, m in got if m["type"] == "end_of_turn"]
                            judge()
                        else:
                            await play(speech[part[0]])
                            over = time.monotonic()
                    first_ends = sum(m["type"] == "end_of_turn" for _, m in got)
                    while sum(m["type"] == "final" for _, m in got) <= first_ends:
                        if time.monotonic() > over + 30:
                            raise SystemExit(f"no final for {turn}: {[m for _, m in got]}")
                        await play(bytes(640))
                    at = {m["type"]: t for t, m in got}     # the last of each
                    ends.setdefault(stretches[-1][1], []).append(at["end_of_turn"] - over)
                    finals.append(at["final"] - over)
                    after_end.append(at["final"] - at["end_of_turn"])
                    partials += [t - began for t, m in got if m["type"] == "partial"][:1]
                    judge()
                    heard += [{"said": text, "want": want, "got": m["kind"], "text": m["text"]}
                              for (text, want), m in zip(stretches, judged) if m]
            await ws.close()
            await listener
        return {"tts_engine": a.tts, "turns": len(finals),
                "end_of_speech_to_end_of_turn": {k: _stats(v) for k, v in ends.items()},
                "end_of_speech_to_final": _stats(finals), "end_of_turn_to_final": _stats(after_end),
                "speech_to_first_partial": _stats(partials),
                "pauses": pauses, "wrong_ends": len(wrong), "ended_after": wrong,
                "kinds": len(heard), "kinds_right": sum(h["want"] == h["got"] for h in heard),
                "kinds_wrong": [h for h in heard if h["want"] != h["got"]]}

    return {arm.label: asyncio.run(one_arm(arm, 18890 + i)) for i, arm in enumerate(arms)}


# ── report ───────────────────────────────────────────────────────────────

def machine() -> dict:
    cpu = platform.processor() or platform.machine()
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {"cpu": cpu, "cpus": os.cpu_count(), "system": platform.platform(),
            "python": platform.python_version(), "load": round(os.getloadavg()[0], 1),
            "runner": os.environ.get("ImageOS", ""), "run_id": os.environ.get("GITHUB_RUN_ID", "")}


def _flat(d: dict, prefix: str = "") -> dict:
    """{"start.x11.hotkeys": "1.23 (p95 1.40)"}: one line per number."""
    out = {}
    for k, v in d.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict) and "median" in v:
            slow = "p95" if "p95" in v else "p90"
            out[name] = f"{v['median']:g} ({slow} {v[slow]:g})"
        elif isinstance(v, dict) and set(v) == {"n"}:
            out[name] = "-"
        elif isinstance(v, dict):
            out.update(_flat(v, name + "."))
        elif not isinstance(v, list):
            out[name] = str(v)
    return out


def show(result: dict) -> str:
    m = result["machine"]
    lines = [f"model {result['model']} on {m['cpu']}, {m['cpus']} CPUs, {m['system']}, "
             f"Python {m['python']}, load {m['load']}"
             + (f", GitHub run {m['run_id']}" if m["run_id"] else "")]
    labels = list(result["arms"])
    lines.append("arms: " + ", ".join(
        f"{k} = {v['version']} ({v.get('commit', v['ref'])})" for k, v in result["arms"].items()))
    for suite, by_arm in result["suites"].items():
        flat = {label: _flat(by_arm[label]) for label in labels}
        names = list(dict.fromkeys(n for label in labels for n in flat[label]))
        width = max(map(len, names), default=0)
        lines += ["", f"[{suite}]" + " " * max(1, width - len(suite) + 1)
                  + "".join(f"{label:>24}" for label in labels)]
        lines += [f"  {n:<{width}}  " + "".join(f"{flat[label].get(n, '-'):>24}" for label in labels)
                  for n in names]
        if suite == "cleanup":
            for label in labels:
                lines += [f"  {label} wrong [{w['kind']}] {w['said']!r} -> {w['got']!r}, "
                          f"wanted {w['want']!r}" for w in by_arm[label]["wrong"]]
        if suite == "conversation":
            for label in labels:
                lines += [f"  {label} {w['said']!r} heard as {w['text']!r}: {w['got']}, wanted "
                          f"{w['want']}" for w in by_arm[label].get("kinds_wrong", ())]
    return "\n".join(lines)


def run(a) -> None:
    work = Path(tempfile.mkdtemp(prefix="vio-arms-"))
    try:
        arms = [Arm(spec, work) for spec in a.arm or ["new=WORKTREE"]]
        for arm in arms:
            box = Sandbox(arm, a.model)
            box.check_tree()
            box.close()
        result = {"machine": machine(), "model": a.model, "date": time.strftime("%Y-%m-%d"),
                  "arms": {arm.label: arm.describe() for arm in arms}, "suites": {}}
        for name in a.suite or DEFAULT_SUITES:
            print(f"== {name}", flush=True)
            result["suites"][name] = globals()[f"suite_{name}"](arms, a)
            Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
        print(show(result))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the public clips")
    r = sub.add_parser("run", help="measure")
    for q in (f, r):
        # Absolute: the measured processes run in folders of their own.
        q.add_argument("--data", type=lambda d: Path(d).resolve(), default=Path("bench-data").resolve())
    r.add_argument("--out", required=True, help="result file (JSON)")
    r.add_argument("--arm", action="append", help="LABEL=REF, a git ref, a directory or WORKTREE; "
                   "then [model] settings, e.g. four=WORKTREE,cpu_threads=4")
    r.add_argument("--suite", action="append", choices=SUITES)
    r.add_argument("--model", default="small", help="a [model] name (default small)")
    r.add_argument("--rounds", type=int, default=5, help="daemon starts per arm and session")
    r.add_argument("--clients", type=int, default=30, help="`voiceio toggle` runs per arm")
    r.add_argument("--dictations", type=int, default=4, help="per length (5, 15, 40 s)")
    r.add_argument("--part", default="1/1", help="K/N: every Nth dictation, to split a run over N machines")
    r.add_argument("--stop", choices=STOPS, help="only this stop style (default both)")
    r.add_argument("--utterances", type=int, default=100, help="clips scored for accuracy")
    r.add_argument("--names", default="names.json", help="sentences and word list of the names suite; "
                   "names_held_out.json has others, for a rule that was chosen on names.json")
    r.add_argument("--soak", type=int, default=300, help="dictations of the soak suite")
    r.add_argument("--idle-secs", type=float, default=60.0)
    r.add_argument("--tts", default="espeak", help="[server] tts engine")
    s = sub.add_parser("show", help="print result files as text")
    s.add_argument("files", nargs="+")
    a = p.parse_args()
    if a.cmd == "fetch":
        fetch(a.data)
    elif a.cmd == "show":
        print("\n\n".join(show(json.loads(Path(f).read_text())) for f in a.files))
    else:
        if {"dictate", "accuracy", "screen", "soak", "server"} & set(a.suite or DEFAULT_SUITES):
            fetch(a.data, max(200, a.utterances))
        run(a)


if __name__ == "__main__":
    main()
