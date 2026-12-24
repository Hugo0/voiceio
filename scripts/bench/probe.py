"""The part of bench.py that runs inside the voiceio being measured.

bench.py starts this file with PYTHONPATH set to the tree under test, so it
uses only names that old and new versions share. Three modes:

    probe.py daemon EVENTS [voiceio run arguments]
        The real daemon (`voiceio run`: config, model, VAD, state machine,
        streaming, watchdog, control socket) with two things replaced, because
        a CI runner has neither: the sound card (a fake `sounddevice` that
        delivers 100 ms chunks at real time, room noise or a clip) and, with
        BENCH_TYPER=1, the typer (one that notes when text would appear).
        BENCH_TYPER=real keeps the typer and notes each of its calls.
        Reads commands on stdin: `play <wav>`, `memory` (an event that says
        where this process's memory is) and `trim` (malloc_trim, then the same).
    probe.py decode OUT MODEL ROWS
        Final-quality decode of each clip through Engine.transcribe. With
        BENCH_VOCABULARY=FILE, biased with that word list.
    probe.py pipeline OUT CASES
        The default text pipeline on written cases, no model.

Events are JSON lines {"t": time.monotonic(), "event": ...}: that clock is
the same for every process of one machine.
"""
from __future__ import annotations

import importlib.abc
import importlib.util
import json
import os
import sys
import threading
import time
import types
import wave

CHUNK = 1600            # 100 ms, the size real capture delivers
RATE = 16000


class Events:
    def __init__(self, path: str) -> None:
        self._f = open(path, "a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()

    def __call__(self, event: str, **fields) -> None:
        with self._lock:
            self._f.write(json.dumps({"t": time.monotonic(), "event": event, **fields}) + "\n")


# ── fake sound card ──────────────────────────────────────────────────────

class Mic:
    """What the fake microphone hears: quiet noise, or a clip once."""

    def __init__(self, emit: Events) -> None:
        self._emit = emit
        self._queue: list = []
        self._noise = None
        self._lock = threading.Lock()

    def play(self, path: str) -> None:
        import numpy as np
        with wave.open(path) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        with self._lock:
            self._queue.append(pcm.astype(np.float32) / 32768)

    def chunk(self):
        import numpy as np
        if self._noise is None:
            self._noise = np.random.default_rng(0).normal(0, 6e-4, RATE).astype(np.float32)
        i = np.random.randint(0, RATE - CHUNK)
        out = self._noise[i:i + CHUNK].copy()
        with self._lock:
            if not self._queue:
                return out, None
            clip = self._queue[0]
            started = not getattr(self, "_playing", False)
            self._playing = True
            out[:len(clip[:CHUNK])] += clip[:CHUNK]
            self._queue[0] = clip[CHUNK:]
            ended = not len(self._queue[0])
            if ended:
                self._queue.pop(0)
                self._playing = False
        return out, "speech_end" if ended else "speech_start" if started else None


def fake_sounddevice(mic: Mic, emit: Events) -> types.ModuleType:
    sd = types.ModuleType("sounddevice")

    class PortAudioError(Exception):
        pass

    class _Stream:
        closed = False
        active = stopped = False
        latency = 0.08
        device = 0

        def __init__(self, samplerate=RATE, callback=None, **_kw) -> None:
            self.samplerate = samplerate
            self._callback = callback

        def start(self) -> None:
            self.active, self.stopped = True, False

        def stop(self) -> None:
            self.active, self.stopped = False, True

        def close(self) -> None:
            self.active, self.closed = False, True

        abort = stop

        def write(self, data) -> bool:
            time.sleep(len(data) / self.samplerate)
            return False

    class InputStream(_Stream):
        def start(self) -> None:
            super().start()
            emit("mic_open")
            threading.Thread(target=self._run, daemon=True, name="fake-mic").start()

        def _run(self) -> None:
            due = time.monotonic()
            while self.active:
                due += CHUNK / RATE
                time.sleep(max(0.0, due - time.monotonic()))
                data, event = mic.chunk()
                if self.active:
                    self._callback(data.reshape(-1, 1), CHUNK, None, None)
                if event:
                    emit(event)

    sd.PortAudioError = PortAudioError
    sd.InputStream, sd.OutputStream = InputStream, _Stream
    sd.query_devices = lambda *a, **k: {"name": "bench", "max_input_channels": 1,
                                        "default_samplerate": float(RATE)}
    sd.query_hostapis = lambda *a, **k: {"name": "bench", "default_input_device": 0}
    sd._initialize = sd._terminate = lambda *a, **k: None
    sd.default = types.SimpleNamespace(device=(0, 0))
    return sd


# ── daemon ───────────────────────────────────────────────────────────────

class NotingTyper:
    """A preedit typer (like IBus) that notes when text appears and how many
    words, never the text."""

    name = "bench"

    def __init__(self, emit: Events, texts: bool) -> None:
        self._emit, self._texts = emit, texts

    def probe(self):
        from voiceio.backends import ProbeResult
        return ProbeResult(ok=True)

    def _note(self, event: str, text: str) -> None:
        self._emit(event, words=len(text.split()), **({"text": text} if self._texts else {}))

    def type_text(self, text: str) -> None:
        self._note("commit", text)

    commit_text = type_text

    def update_preedit(self, text: str) -> None:
        self._note("draft", text)

    def delete_chars(self, n: int) -> None: ...
    def clear_preedit(self) -> None: ...


def note_typing(typer, emit: Events):
    """Emit a "typing" event for each call of a real typer: what, when it
    started, how long it took and how many characters."""
    def watch(name: str) -> None:
        real = getattr(typer, name, None)
        if real is None:
            return

        def call(arg, **kw):
            t0 = time.monotonic()
            try:
                return real(arg, **kw)
            finally:
                emit("typing", what=name, start=t0, secs=round(time.monotonic() - t0, 3),
                     chars=arg if isinstance(arg, int) else len(arg))
        setattr(typer, name, call)
    for name in ("type_text", "delete_chars", "update_preedit", "commit_text"):
        watch(name)
    return typer


def note_decodes(decoder, emit: Events):
    """Emit a "decode" event for each decode of each lane: when it was asked
    for, how long that took (waiting for the lane included), of how much audio."""
    def watch(lane: str, one) -> None:
        real = one.decode

        def decode(audio, *, final=False, **k):
            t0 = time.monotonic()
            try:
                return real(audio, final=final, **k)
            finally:
                emit("decode", start=t0, secs=round(time.monotonic() - t0, 3), lane=lane,
                     final=final, audio=round(len(audio) / RATE, 2))
        one.decode = decode
        if once := getattr(one, "decode_once", None):
            def decode_once(audio, **k):
                t0 = time.monotonic()
                try:
                    return once(audio, **k)
                finally:
                    emit("decode", start=t0, secs=round(time.monotonic() - t0, 3), lane=lane,
                         final=True, audio=round(len(audio) / RATE, 2))
            one.decode_once = decode_once
    if hasattr(decoder, "final"):   # Parakeet's draft lane is the decoder itself
        watch("draft", decoder.draft)
        watch("final", decoder.final)
    else:
        watch("only", decoder)
    return decoder


def after_import(name: str, fn) -> None:
    """Call fn(module) once `name` has been imported, whoever imports it."""
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            real = spec.loader.exec_module

            def exec_module(module):
                real(module)
                fn(module)
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, Finder())


def memory_parts() -> dict:
    """This process's memory in MB. "private": what only it uses, in RAM or
    swapped out. "malloc": what malloc took from the system, "malloc_free" the
    part of it no one uses now. "python": live Python objects (a count)."""
    import ctypes
    import gc
    import re
    import tempfile
    out = dict.fromkeys(("rss", "private", "swap"), 0.0)
    with open("/proc/self/smaps_rollup") as f:
        for line in f:
            name, _, rest = line.partition(":")
            for key, names in (("rss", ("Rss",)), ("swap", ("Swap",)),
                               ("private", ("Private_Clean", "Private_Dirty", "Swap"))):
                if name in names:
                    out[key] += int(rest.split()[0]) / 1024
    libc = ctypes.CDLL(None)
    libc.fopen.restype = ctypes.c_void_p
    with tempfile.NamedTemporaryFile("r") as f:
        stream = ctypes.c_void_p(libc.fopen(f.name.encode(), b"w"))
        libc.malloc_info(0, stream)
        libc.fclose(stream)
        total = f.read().rpartition("</heap>")[2]   # the sums over all pools
    sizes = {k: int(v) / 2**20 for k, v in re.findall(
        r'type="(fast|rest|mmap|current)" (?:count="\d+" )?size="(\d+)"', total)}
    out.update(malloc=sizes["current"] + sizes["mmap"], malloc_mmap=sizes["mmap"],
               malloc_free=sizes["fast"] + sizes["rest"])
    return {**{k: round(v, 1) for k, v in out.items()}, "python": len(gc.get_objects()),
            "threads": threading.active_count()}


def daemon(events: str, argv: list[str]) -> None:
    emit = Events(events)
    emit("python")
    mic = Mic(emit)
    sys.modules["sounddevice"] = fake_sounddevice(mic, emit)

    def patch_app(app) -> None:
        emit("imports")

        def noted(cls_or_mod, name: str, event: str) -> None:
            real = getattr(cls_or_mod, name, None)
            if real is None:
                return

            def wrapper(*a, **k):
                out = real(*a, **k)
                emit(event)
                return out
            setattr(cls_or_mod, name, wrapper)
        build = app.build_decoder
        app.build_decoder = lambda *a, **k: note_decodes(build(*a, **k), emit)
        noted(app, "build_decoder", "model")
        noted(app, "load_vad", "vad")
        noted(app.VoiceIO, "__init__", "init")
        noted(app.VoiceIO, "_start_hotkeys", "hotkeys")
        if kind := os.environ.get("BENCH_TYPER"):
            from voiceio.typers import chain
            if kind == "real":
                select = chain.select
                chain.select = lambda *a, **k: note_typing(select(*a, **k), emit)
            else:
                typer = NotingTyper(emit, kind == "texts")
                chain.select = lambda *a, **k: typer
    after_import("voiceio.app", patch_app)

    def commands() -> None:
        for line in sys.stdin:
            cmd, _, arg = line.strip().partition(" ")
            if cmd == "play":
                mic.play(arg)
            elif cmd in ("memory", "trim"):
                if cmd == "trim":
                    import ctypes
                    ctypes.CDLL(None).malloc_trim(0)
                emit("memory", after=cmd, **memory_parts())
    threading.Thread(target=commands, daemon=True).start()

    sys.argv = ["voiceio", "run", *argv]
    from voiceio.cli import main
    main()


# ── offline ──────────────────────────────────────────────────────────────

def decode(out: str, model: str, rows_path: str) -> None:
    from voiceio.config import Config
    from voiceio.core.decoders.base import Bias
    from voiceio.core.engine import Engine
    from voiceio.learn.teacher import load_wav
    cfg = Config()
    cfg.model.name = model
    vocabulary = os.environ.get("BENCH_VOCABULARY", "")
    cfg.model.vocabulary_file = vocabulary
    rows = [json.loads(line) for line in open(rows_path, encoding="utf-8")]
    t0 = time.monotonic()
    engine = Engine.from_config(cfg, lanes=1, prefix=False)
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"load_secs": round(time.monotonic() - t0, 3),
                            "decoder": engine.decoder.name}) + "\n")
        for row in rows:
            audio = load_wav(row["file_name"])
            t0 = time.monotonic()
            result = engine.transcribe(audio, bias=engine.bias() if vocabulary else Bias())
            f.write(json.dumps({"secs": round(len(audio) / RATE, 2), "ref": row["text"],
                                "raw": result.raw, "text": result.text,
                                "took": round(time.monotonic() - t0, 4)}) + "\n")
    engine.close()


def pipeline(out: str, cases_path: str) -> None:
    from voiceio.commands import CommandProcessor
    from voiceio.config import Config
    from voiceio.core.pipeline import Pipeline
    run = Pipeline.from_config(Config(), commands=CommandProcessor(), prefix=False)
    with open(out, "w", encoding="utf-8") as f:
        for line in open(cases_path, encoding="utf-8"):
            case = json.loads(line)
            f.write(json.dumps({**case, "got": run(case["said"], final=True).text}) + "\n")


if __name__ == "__main__":
    mode, target, *rest = sys.argv[1:]
    if mode == "daemon":
        daemon(target, rest)
    else:
        {"decode": decode, "pipeline": pipeline}[mode](target, *rest)
