"""`voiceio doctor --selftest`: prove each stage of a first dictation works,
without a microphone or a desktop.

Stages, each one line (`✓ stage — detail` or `✗ stage — what failed — fix`):

- model: the configured decoder loads (downloaded first if needed, size shown);
- transcribe: a bundled spoken clip goes through `Engine.transcribe`, the
  decode + text pipeline the daemon runs on a finished utterance, and the text
  must loosely match what the clip says;
- type: what each text-injection backend can honestly claim in this session.
  An injection nobody can see (no focused window here) is "not verified here",
  never a ✓.

Only model and transcribe decide the exit code: a headless box has no window
to type into. The clip (voiceio/data/selftest-en.wav, LibriSpeech, CC BY 4.0;
see selftest-en.txt) is English, so the decode runs with language "en".
"""
from __future__ import annotations

import contextlib
import dataclasses
import difflib
import logging
import re
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SAMPLE = Path(__file__).parent / "data" / "selftest-en.wav"
EXPECTED = "I also offered to help your brother to escape, but he would not go."
MIN_OVERLAP = 0.7
REPORT_CMD = "voiceio doctor --selftest --report"

OK, FAIL, UNVERIFIED = "✓", "✗", "–"


@dataclass
class Stage:
    name: str
    ok: bool | None          # None: could not be verified here
    detail: str
    fix: str = ""
    # What the public report may say about this stage instead of `detail`
    # (never a transcript): empty means `detail` is safe to share.
    public: str = ""

    def line(self) -> str:
        mark = OK if self.ok else (FAIL if self.ok is False else UNVERIFIED)
        parts = [f"{mark} {self.name}", self.detail]
        if self.ok is False and self.fix:
            parts.append(self.fix)
        return " — ".join(p for p in parts if p)


@dataclass
class Result:
    stages: list[Stage] = field(default_factory=list)
    heard: str | None = None
    skipped: str = ""        # why model + transcribe did not run (setup only)

    @property
    def passed(self) -> bool:
        """model and transcribe both ran and passed."""
        need = {s.name: s.ok for s in self.stages if s.name in ("model", "transcribe")}
        return need.get("model") is True and need.get("transcribe") is True

    @property
    def model_loaded(self) -> bool:
        """The model stage ran and loaded the model (setup's selftest: offline)."""
        return any(s.name == "model" and s.ok is True for s in self.stages)

    @property
    def failed(self) -> Stage | None:
        return next((s for s in self.stages if s.ok is False
                     and s.name in ("model", "transcribe")), None)


# ── the match ────────────────────────────────────────────────────────────

def normalise(text: str) -> list[str]:
    """Lower-case words with punctuation dropped ("friends," == "Friends")."""
    return re.sub(r"[^\w\s]", "", text.lower().replace("-", " ")).split()


def overlap(expected: str, heard: str) -> float:
    """Words heard in order over the longer of the two word counts: missing
    words and invented ones (a hallucinated "Thank you.") both cost."""
    a, b = normalise(expected), normalise(heard)
    if not a or not b:
        return 0.0
    m = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    matched = sum(block.size for block in m.get_matching_blocks())
    return matched / max(len(a), len(b))


def load_sample(path: Path = SAMPLE) -> np.ndarray:
    """The bundled clip as float32 mono 16 kHz samples in [-1, 1]."""
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path.name}: expected 16 kHz mono 16-bit PCM")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


# ── the model ────────────────────────────────────────────────────────────

def model_downloaded(name: str) -> bool | None:
    """Is model `name` on disk? None when it can't be told without loading it."""
    from voiceio.core.decoders.catalog import info, runtime_of
    if name.startswith(("whispercpp:", "sherpa:")):
        return True
    local = _local_path(name)
    if local is not None and local.exists() and runtime_of(name) != "cohere":
        return True
    rt = runtime_of(name)
    if rt == "sherpa-onnx":
        m = info(name)
        if m is None or not m.url:
            return None
        from voiceio.core.decoders import fetch
        return fetch.is_downloaded(name)
    if rt == "cohere":
        return _hf_cached(name)
    if rt != "faster-whisper":
        return None
    try:
        from faster_whisper.utils import download_model
        d = Path(download_model(name, local_files_only=True))
        # A cut download leaves the snapshot directory without them.
        return (d / "model.bin").is_file() and any(d.glob("vocabulary.*"))
    except Exception:  # noqa: BLE001 — not cached (or not a valid name)
        return False


def _local_path(name: str) -> Path | None:
    """The filesystem path a model name points at, or None when it names no
    path (or one that can't be expanded, like "~nosuchuser/run")."""
    raw = name.split(":", 1)[1].strip() if name.startswith(("cohere:", "sherpa:")) else name
    try:
        return Path(raw).expanduser()
    except RuntimeError:
        return None


def _looks_local(name: str) -> bool:
    """Is the model named by a path (as opposed to a catalog name or repo id)?"""
    raw = name.split(":", 1)[1].strip() if name.startswith(("cohere:", "sherpa:")) else name
    if raw.startswith(("/", "~", ".")):
        return True
    try:
        return Path(raw).exists()
    except OSError:
        return False


def _hf_cached(name: str) -> bool | None:
    """Is a transformers (Cohere) model complete on disk: in the Hugging Face
    cache, or a local directory, with every weight file present (a cut
    download leaves a snapshot directory without them)? For a LoRA adapter
    its base model must be cached too. None when huggingface_hub isn't
    importable."""
    import json

    from voiceio.core.decoders.cohere import DEFAULT_REPO, resolve_source
    source, _label = resolve_source(name)
    path = Path(source)
    if path.is_dir():
        adapter = path / "adapter_config.json"
        if adapter.is_file():
            try:
                base = json.loads(adapter.read_text(encoding="utf-8")).get(
                    "base_model_name_or_path") or DEFAULT_REPO
            except (OSError, ValueError, AttributeError):
                return False
            return _hf_cached(f"cohere:{base}") if base != source else False
        return _weights_complete(path)
    if path.exists() or _looks_local(source):
        return False   # a file, or a local path that isn't there
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return None
    try:
        snap = snapshot_download(source, local_files_only=True)
    except Exception:  # noqa: BLE001 — not cached (or not a valid repo id)
        return False
    return _weights_complete(Path(snap))


# What CohereDecoder's AutoProcessor.from_pretrained reads besides the
# weights: the feature-extractor config (transformers 5 folds it into
# processor_config.json) and the tokenizer's vocabulary.
_PROCESSOR_CONFIGS = ("preprocessor_config.json", "processor_config.json")
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json")


def _weights_complete(d: Path) -> bool:
    """A transformers model directory a Cohere load can use offline: its
    config, the processor's files (feature extractor + tokenizer), and all
    its weights: every shard an index names, or else at least one weight file."""
    import json
    if not (d / "config.json").is_file():
        return False
    if not any((d / f).is_file() for f in _PROCESSOR_CONFIGS):
        return False
    if not any((d / f).is_file() for f in _TOKENIZER_FILES):
        return False
    indexes = sorted(d.glob("*.index.json"))
    if indexes:
        for index in indexes:
            try:
                shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                return False
            if not shards or not all((d / f).is_file() for f in shards):
                return False
        return True
    return any(f.is_file() for pat in ("*.safetensors", "pytorch_model*.bin")
               for f in d.glob(pat))


def model_size(name: str) -> str:
    """Download size of a model, as the wizard shows it ("" when unknown)."""
    from voiceio.core.decoders.catalog import info
    m = info(name)
    if m is not None and m.download_mb:
        return f"{m.download_mb} MB"
    from voiceio.setup.speech import COHERE_CHOICE, MODELS, PARAKEET_CHOICE
    sizes = {n: s for n, s, _ in (*MODELS, PARAKEET_CHOICE, COHERE_CHOICE)}
    base = name.removesuffix(".en")
    return sizes.get(name) or sizes.get(base, "")


@contextlib.contextmanager
def quiet_hub():
    """No Hugging Face "unauthenticated requests" warning during a download."""
    hf = logging.getLogger("huggingface_hub")
    prev = hf.level
    hf.setLevel(logging.ERROR)
    try:
        yield
    finally:
        hf.setLevel(prev)


def _download(name: str, progress: Callable[[int, int], None] | None = None) -> None:
    """Fetch a model that is not on disk (raises on failure). `progress(done,
    total)` in bytes, for the models voiceio downloads itself."""
    from voiceio.core.decoders.catalog import info, runtime_of
    rt = runtime_of(name)
    if rt == "sherpa-onnx" and (m := info(name)) is not None and m.url:
        from voiceio.core.decoders import fetch
        fetch.download(name, progress=progress)
    elif rt == "faster-whisper":
        from faster_whisper.utils import download_model
        with quiet_hub():
            download_model(name)
    # Other runtimes fetch on first load.


def _english(cfg):
    """A copy of `cfg` whose model decodes English: the clip is English."""
    import copy
    cfg = copy.copy(cfg)
    cfg.model = dataclasses.replace(cfg.model, language="en", decode_lanes=1)
    return cfg


def check_model(cfg, *, download: bool = True, out: Callable[[str], None] = print,
                build=None) -> tuple[Stage, object | None]:
    """Load the configured decoder into an Engine. Returns (stage, engine or None).

    `download=False`: report a model that isn't on disk as skipped (None)
    instead of fetching it. `build`: Engine factory (tests)."""
    name = cfg.model.name
    try:
        have = model_downloaded(name)
    except Exception:  # noqa: BLE001 — unknown; let the load decide
        have = None
    if not download and have is not True:
        # Loading a model that may not be cached could fetch it (Cohere's
        # from_pretrained, a catalog sherpa model): with downloads off, skip.
        why = "is not downloaded yet" if have is False else "may not be downloaded yet"
        return Stage("model", None, f"'{name}' {why}; skipped",
                     public="model not downloaded yet"), None
    if have is False:
        size = model_size(name)
        try:
            from voiceio.core.decoders import check_runtime
            check_runtime(name)
        except Exception as e:  # noqa: BLE001 — no download it couldn't use
            return Stage("model", False, f"'{name}' can't run here: {_short(e)}",
                         _fix_for(e, name), public=f"model can't run here ({_kind(e)})"), None
        out(f"  downloading model '{name}'" + (f" ({size})" if size else "")
            + ", once; it stays cached")
        try:
            _download(name)
        except Exception as e:  # noqa: BLE001
            return Stage("model", False, f"could not download '{name}': {_short(e)}",
                         "check the network, then: voiceio doctor --selftest",
                         public=f"model download failed ({_kind(e)})"), None
    t0 = time.monotonic()
    from contextlib import nullcontext

    from voiceio.core.decoders import local_files_only
    try:
        # Downloads off: a loader that would fetch a missing file fails instead.
        with nullcontext() if download else local_files_only():
            if build is None:
                from voiceio.core.engine import Engine
                engine = Engine.from_config(_english(cfg), lanes=1, prefix=False)
            else:
                engine = build(_english(cfg))
    except Exception as e:  # noqa: BLE001
        return Stage("model", False, f"'{name}' did not load: {_short(e)}", _fix_for(e, name),
                     public=f"model did not load ({_kind(e)})"), None
    return Stage("model", True, f"{name} loaded in {time.monotonic() - t0:.1f}s"), engine


def _fix_for(e: Exception, name: str) -> str:
    m = re.search(r"pip install [^\n]+", str(e))
    if m:
        return m.group(0).strip()
    try:
        return f"{_repair_hint(name)}, or try: voiceio models use small"
    except Exception:  # noqa: BLE001 — a hint must never crash the check
        return "try: voiceio models use small"


def _repair_hint(name: str) -> str:
    """How to replace a model's cached copy, per runtime (a damaged download
    is the usual reason a cached model won't load)."""
    from voiceio.core.decoders.catalog import info, runtime_of
    rt = runtime_of(name)
    if rt == "sherpa-onnx" and (m := info(name)) is not None and m.url:
        from voiceio.core.decoders import fetch
        return f"delete {fetch.model_path(name)}, then: voiceio models download {name}"
    if _looks_local(name):
        local = _local_path(name)
        if local is None or not local.exists():
            return f"check the model path {name}: it doesn't exist here"
        return f"check the model files at {name}"
    if rt in ("faster-whisper", "cohere"):
        return ("delete its copy under ~/.cache/huggingface/hub, then: voiceio doctor --selftest "
                "(downloads it again)")
    if rt == "whisper.cpp":
        return "check that the whisper.cpp server is running"
    return f"check the model files at {name}"


def _kind(e: BaseException) -> str:
    """The exception's class name: what the public report may say about it
    (its message can carry paths or decoded text)."""
    return type(e).__name__


def _short(e: Exception | str, limit: int = 160) -> str:
    text = " ".join(str(e).split()) or type(e).__name__
    return text if len(text) <= limit else text[:limit - 1] + "…"


# ── the transcript ───────────────────────────────────────────────────────

def check_transcribe(engine, *, audio: np.ndarray | None = None) -> tuple[Stage, str | None]:
    """Decode the clip through the engine's final path + text pipeline.

    Hotwords and prompt are left out (an empty Bias): a long personal
    vocabulary should not make a check of the install itself flaky."""
    from voiceio.core.decoders.base import Bias
    try:
        audio = load_sample() if audio is None else audio
    except (OSError, ValueError, EOFError, wave.Error, RuntimeError) as e:
        # RuntimeError: wave's chunk reader on a chunk longer than the file.
        return Stage("transcribe", False, f"bundled clip unreadable: {_short(e)}",
                     "reinstall voiceio", public=f"bundled clip unreadable ({_kind(e)})"), None
    t0 = time.monotonic()
    try:
        t = engine.transcribe(audio, bias=Bias())
    except Exception as e:  # noqa: BLE001 — DecodeError, a dead worker, ...
        return Stage("transcribe", False, f"decode failed: {_short(e)}", REPORT_CMD,
                     public=f"decode failed ({_kind(e)})"), None
    secs = time.monotonic() - t0
    # The decoder's own words, before the text pipeline: the user's
    # corrections and replacements would score (and show) their own rules,
    # not the install.
    heard = t.raw.strip()
    score = overlap(EXPECTED, heard)
    detail = f"heard: \"{heard}\" ({score:.0%} of the words, {len(audio) / 16000:.1f}s audio " \
             f"in {secs:.1f}s)"
    public = f"{score:.0%} of the words (needs {MIN_OVERLAP:.0%}); {_diagnose(heard)}"
    if score >= MIN_OVERLAP:
        return Stage("transcribe", True, detail, public=public), heard
    expected = f"expected \"{EXPECTED}\""
    return Stage("transcribe", False, f"{detail}; {expected}",
                 "try another model: voiceio models use small", public=public), heard


def _diagnose(heard: str) -> str:
    """A transcript-free category for the report: what kind of miss it was."""
    a, b = normalise(EXPECTED), normalise(heard)
    if not b:
        return "heard nothing"
    if overlap(EXPECTED, heard) >= MIN_OVERLAP:
        return "matched"
    if len(b) > 1.5 * len(a):
        return "too many words (hallucinated or repeated text)"
    if len(b) < 0.5 * len(a):
        return "too few words (speech lost or cut off)"
    return "different words (wrong language or a poor model)"


# ── typing ───────────────────────────────────────────────────────────────

def check_typers(cfg, platform=None, resolve=None) -> list[Stage]:
    """One line per typer backend the chain would consider here. An available
    backend is reported as available but "not verified here": nothing in a
    headless check can see the text arrive in a window."""
    from voiceio import platform as plat
    p = platform or plat.detect()
    if resolve is None:
        from voiceio.typers import chain as typer_chain
        from voiceio.typers import typer_options
        resolve = lambda: typer_chain.resolve(p, cfg.output.method, **typer_options(cfg))  # noqa: E731
    if not (p.display_server in ("wayland", "x11") or p.is_mac or p.is_windows):
        return [Stage("type", None, "no desktop session here (no WAYLAND_DISPLAY or DISPLAY); "
                                    "typing not verified")]
    try:
        results = resolve()
    except Exception as e:  # noqa: BLE001
        return [Stage("type", False, f"could not probe the typers: {_short(e)}", REPORT_CMD)]
    stages = []
    for name, _backend, probe in results:
        if probe.ok:
            stages.append(Stage(f"type ({name})", None,
                                "available; injection not verified here (needs a focused window)"))
        else:
            fix = probe.fix_hint or ("voiceio doctor --fix" if probe.fix_cmd else "")
            stages.append(Stage(f"type ({name})", False, _short(probe.reason or "unavailable"), fix))
    if not any(s.ok is None for s in stages):
        stages.append(Stage("type", False, "no backend can type in this session",
                            "voiceio doctor --fix"))
    return stages


# ── running it ───────────────────────────────────────────────────────────

def run(cfg=None, *, download: bool = True, typers: bool = True,
        out: Callable[[str], None] = print, build=None) -> Result:
    """Every stage, each printed as it finishes."""
    if cfg is None:
        from voiceio import config
        cfg = config.load()
    result = Result()

    def add(stage: Stage) -> None:
        result.stages.append(stage)
        out(stage.line())

    stage, engine = check_model(cfg, download=download, out=out, build=build)
    if stage.ok is None:
        result.skipped = stage.detail
    add(stage)
    if engine is not None:
        try:
            stage, result.heard = check_transcribe(engine)
            add(stage)
        finally:
            try:
                engine.decoder.close()
            except Exception:  # noqa: BLE001
                pass
    elif stage.ok is False:
        add(Stage("transcribe", False, "skipped: no model", stage.fix,
                  public="skipped: no model"))
    if typers:
        for s in check_typers(cfg):
            add(s)
    return result


def report_line(result: Result) -> str:
    """The line the public report carries for a failed selftest."""
    if result.passed:
        return "passed"
    s = result.failed
    if s is None:
        skip = next((st.public for st in result.stages if st.name == "model" and st.ok is None), "")
        return "not run" + (f" ({skip})" if skip else "")
    # Only a stage's `public` text, never its `detail`: that can hold a
    # transcript, a path, or whatever an exception's message said.
    return f"FAILED at {s.name}: {s.public or 'no details shared'}"


def offer_report(result: Result, *, yes: bool = False, force: bool = False,
                 comment: str = "") -> None:
    """After a failure: in a terminal, ask (default No) whether to post a report
    prefilled with the failing stage; otherwise print how to file one.
    `force` (doctor --selftest --report) skips the first question; the report
    itself is always shown and confirmed by `report.share`."""
    from voiceio.report import _ask, _interactive
    if result.passed and not force:
        return
    # `--yes` means "post without asking" only together with --report (force):
    # a bare `doctor --selftest -y` must never post to the public board.
    yes = yes and force
    if not force:
        if not _interactive():
            print(f"\nTo report this: {REPORT_CMD}")
            return
        answer = _ask(f"\nThe {result.failed.name if result.failed else 'selftest'} stage failed. "
                      "Post a report to the public feedback board? You'll see it first. [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            return
    share_report(result, yes=yes, comment=comment)


def share_report(result: Result, *, yes: bool = False, comment: str = "") -> bool:
    from voiceio.report import _interactive, ask_details, build_report, share
    works = ""
    if not comment and not yes and _interactive():
        comment, works = ask_details()
    try:
        health, missing, perms = _health()
        from voiceio.errorlog import last_error
        text = build_report(health, missing_deps=missing, perm_issues=perms, comment=comment,
                            works=works, last_error=last_error(), selftest=report_line(result))
    except Exception as e:  # noqa: BLE001 — the report must not crash the check
        print(f"\nCould not build the report ({type(e).__name__}); nothing was posted.")
        return False
    return share(text, yes=yes)


def _health():
    """The doctor checks for the report (distro, session, backends), with a
    bare platform-only report where a probe can't run (no PortAudio here)."""
    from voiceio import config
    from voiceio import platform as plat
    from voiceio.health import HealthReport, check_health
    try:
        health = check_health()
    except Exception:  # noqa: BLE001
        health = HealthReport(platform=plat.detect())
    try:
        missing = plat.check_system_deps()
    except Exception:  # noqa: BLE001
        missing = []
    return health, missing, [p for p, _, _ in config.check_permissions()]


def after_setup(*, interactive: bool, progress: Callable[..., None] | None = None,
                build=None) -> Result:
    """End of `voiceio setup`: model + transcribe on the saved config, never a
    download, never fatal. Prints `voiceio heard: "…"` or the failing stage.
    `build`: Engine factory, on the model setup has in memory."""
    try:
        result = run(download=False, typers=False, out=lambda _line: None, build=build)
    except Exception as e:  # noqa: BLE001 — setup must finish regardless
        result = Result([Stage("model", False, f"selftest crashed: {_short(e)}", REPORT_CMD,
                               public=f"selftest crashed ({_kind(e)})")])
    s = result.failed
    if result.passed:
        print(f"\n  voiceio heard: \"{result.heard}\"")
    elif result.skipped:
        print(f"\n  Selftest skipped: {result.skipped}. Run 'voiceio doctor --selftest' after "
              "the model is downloaded.")
    elif s is not None:
        print(f"\n  Selftest failed at the {s.name} stage: {s.detail}")
        if s.fix:
            print(f"  Fix: {s.fix}")
    if progress is not None:
        if result.passed:
            progress("selftest", status="ok", heard=repr(result.heard))
        elif result.skipped:
            progress("selftest", status="skipped", reason=repr(result.skipped))
        elif s is not None:
            progress("selftest", status="error", stage=s.name, reason=repr(s.detail),
                     report=repr(REPORT_CMD))
    if not result.passed and not result.skipped:
        if interactive:
            offer_report(result)
        else:
            print(f"  To report this: {REPORT_CMD}")
    return result
