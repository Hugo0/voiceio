"""Known speech models and what each can do.

The default is chosen on the user's own audio (`voiceio models bench`), not
from leaderboards: what matters for dictation full of names and jargon is
*biasing* — how the model can be steered toward the user's vocabulary — and
leaderboard WER says nothing about it. Every entry states its license; the
defaults are permissive. voiceio never ships weights: they are fetched from
the model's own source on first use, under that model's license.
"""
from __future__ import annotations

from dataclasses import dataclass

from voiceio.core.decoders.base import BiasMode

WHISPER_DEFAULT = "small"
PARAKEET = "parakeet-tdt-0.6b-v2"
PARAKEET_V3 = "parakeet-tdt-0.6b-v3"
COHERE_NANO = "cohere-transcribe-2.0-nano"
# The same model exported to ONNX by sherpa-onnx: no torch, no transformers.
COHERE_NANO_ONNX = "cohere-transcribe-2.0-nano-onnx"
COHERE_NANO_ONNX_INT8 = "cohere-transcribe-2.0-nano-onnx-int8"
# The 25 European languages Parakeet v3 was trained on. It detects which one
# is spoken by itself, so `[model] language` only picks the model.
PARAKEET_V3_LANGUAGES = frozenset(
    "bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split())
# The 14 languages Cohere Transcribe 2.0 was trained on.
COHERE_LANGUAGES = frozenset(
    "en fr de it es pt el nl pl ar vi zh ja ko".split())


@dataclass(frozen=True)
class ModelInfo:
    name: str               # what goes in `[model] name`
    runtime: str            # "faster-whisper" | "sherpa-onnx" | "whisper.cpp"
    params: str
    license: str
    bias: BiasMode
    streaming: bool = False
    languages: str = "multilingual"
    notes: str = ""
    experimental: bool = False
    # Models voiceio downloads itself (sherpa-onnx): a release tarball, its
    # sha256, and its size. faster-whisper models come from the HF cache.
    # `sha256` may be a tuple of known-good digests: upstream sometimes
    # re-uploads an archive, and old caches and mirrors still hold the old one.
    # Every digest is pinned by hand; never trust a live one from GitHub.
    url: str = ""
    sha256: str | tuple[str, ...] = ""
    size_mb: int = 0

    @property
    def sha256s(self) -> tuple[str, ...]:
        """Every known-good sha256 of the archive (empty when there is none)."""
        return pins(self.sha256)


def pins(sha256: str | tuple[str, ...]) -> tuple[str, ...]:
    """A pin (one digest or a tuple of them) as a tuple, lower-cased."""
    if isinstance(sha256, str):
        sha256 = (sha256,) if sha256 else ()
    return tuple(h.lower() for h in sha256)


_SHERPA_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"

# Only models an adapter in voiceio.core.decoders can actually run. Next up,
# once sherpa-onnx ships its streaming modified_beam_search fix (PR #3895,
# after v1.13.8): Nemotron streaming via OnlineRecognizer (true streaming +
# unlimited hotwords), and Qwen3-ASR (free-text context biasing).
CATALOG: tuple[ModelInfo, ...] = (
    ModelInfo(PARAKEET, "sherpa-onnx", "600M", "CC-BY-4.0", BiasMode.UNBOUNDED, languages="en",
              notes="default when sherpa-onnx has the NeMo TDT beam-search fix: text ~0.7s after you stop "
                    "talking vs ~4.4s with Whisper, every proper noun of your vocabulary as a hotword",
              url=f"{_SHERPA_RELEASES}/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
              # Re-uploaded upstream 2026-11-07 (Hugo0/voiceio#9); the old one stays valid.
              sha256=("6fc4426b54aa549a0019b8a75b8dea59164e71790a37ac56a045ad57f915f714",
                      "157c157bc51155e03e37d2466522a3a737dd9c72bb25f36eb18912964161e1ad"),
              size_mb=482),
    ModelInfo(PARAKEET_V3, "sherpa-onnx", "600M", "CC-BY-4.0", BiasMode.UNBOUNDED,
              languages=",".join(sorted(PARAKEET_V3_LANGUAGES)),
              notes="the default for the other 24 European languages it covers; v2 stays the "
                    "English default (trained on English only, lower English WER)",
              url=f"{_SHERPA_RELEASES}/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
              # Re-uploaded upstream 2026-12-14 with a better encoder (29 fp32
              # convolutions, fewer dropped words: k2-fsa/sherpa-onnx#4510) and
              # 2026-11-07 (Hugo0/voiceio#9); the older ones stay valid.
              sha256=("a2bc508667e1016024d4a335627c1f3d866a0b9e70a2279fed299b18e756e3d1",
                      "1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9",
                      "5793d0fd397c5778d2cf2126994d58e9d56b1be7c04d13c7a15bb1b4eafb16bf"),
              size_mb=488),
    ModelInfo("small", "faster-whisper", "244M", "MIT", BiasMode.HOTWORDS | BiasMode.PROMPT,
              notes="~5x realtime on a laptop CPU; hotwords cap ~35 terms; "
                    "the model `voiceio learn` fine-tunes"),
    ModelInfo("medium", "faster-whisper", "769M", "MIT", BiasMode.HOTWORDS | BiasMode.PROMPT,
              notes="better on names, ~2.5x slower than small"),
    ModelInfo("large-v3-turbo", "faster-whisper", "809M", "MIT",
              BiasMode.HOTWORDS | BiasMode.PROMPT,
              notes="best Whisper for dictation; GPU or whisper.cpp+Vulkan recommended; "
                    "also the default learn teacher"),
    ModelInfo("distil-large-v3", "faster-whisper", "756M", "MIT",
              BiasMode.HOTWORDS | BiasMode.PROMPT, languages="en"),
    ModelInfo("whispercpp:http://127.0.0.1:8080", "whisper.cpp", "any GGUF", "per model",
              BiasMode.PROMPT, notes="a whisper.cpp server, e.g. a Vulkan build on an AMD "
                                     "iGPU; no hotwords, prompt only", experimental=True),
    ModelInfo(COHERE_NANO, "cohere", "456M", "Apache-2.0", BiasMode.UNBOUNDED,
              languages=",".join(sorted(COHERE_LANGUAGES)),
              notes="default when [cohere] is installed: 14 languages, built-in disfluency "
                    "removal (`clean`), unbounded proper-noun trie hotwords, ~20x RT on CPU"),
    # sherpa-onnx's own export (k2-fsa/sherpa-onnx#4481). Its Cohere path is
    # greedy with a fixed prompt: no hotwords, so no vocabulary biasing.
    ModelInfo(COHERE_NANO_ONNX, "sherpa-onnx", "456M", "Apache-2.0", BiasMode.NONE,
              languages=",".join(sorted(COHERE_LANGUAGES)),
              notes="Cohere Transcribe 2.0 Nano without PyTorch (fp32 ONNX, 1.8 GB on disk): "
                    "14 languages, `clean` mode, NO vocabulary biasing; needs sherpa-onnx "
                    "newer than 2.0.4",
              url=f"{_SHERPA_RELEASES}/sherpa-onnx-cohere-transcribe-2.0-nano.tar.bz2",
              sha256="ec4960bec0400d68f454dfc506b01e6e4f6dc9722822c6789b5c769c8cf6c8bf",
              size_mb=643),
    ModelInfo(COHERE_NANO_ONNX_INT8, "sherpa-onnx", "456M", "Apache-2.0", BiasMode.NONE,
              languages=",".join(sorted(COHERE_LANGUAGES)),
              notes="the int8 export of the above (0.95 GB on disk): faster, but int8 "
                    "costs ~1.5 WER points on the PyTorch path (not yet measured for this)",
              url=f"{_SHERPA_RELEASES}/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2",
              sha256="9ebcb7a6e2717f685111d515e39e872bc54e9c2bd45c2b16a52e8b619b9cafb3",
              size_mb=516),
)


def info(name: str) -> ModelInfo | None:
    """Catalog entry for a model name (custom paths and fine-tunes return None)."""
    for m in CATALOG:
        if m.name == name or (m.name.startswith("whispercpp:") and name.startswith("whispercpp:")):
            return m
    return None


def runtime_of(name: str) -> str:
    """The runtime that decodes `[model] name`: anything that isn't a sherpa,
    cohere, or whisper.cpp model is faster-whisper (a size, HF repo, or
    CTranslate2 path such as a `voiceio learn` fine-tune)."""
    if name.startswith("sherpa:"):
        return "sherpa-onnx"
    if name.startswith("cohere:"):
        return "cohere"
    if name.startswith("whispercpp:"):
        return "whisper.cpp"
    m = info(name)
    return m.runtime if m is not None else "faster-whisper"


def sherpa_label(name: str) -> str:
    """Stable short label for a sherpa-onnx model spec (`sherpa:<path>` or
    catalog name). A fine-tune lives at `<run>/sherpa`, so use its run name
    rather than colliding every fine-tune on `sherpa:sherpa`."""
    from pathlib import Path
    if info(name) is not None:
        return name
    raw = name.removeprefix("sherpa:")
    path = Path(raw).expanduser()
    if path.name == "sherpa" and path.parent.name:
        return path.parent.name
    return path.name


def _finetune_is_parakeet(name: str) -> bool:
    """True when `name` is a local voiceio Parakeet fine-tune (`<run>/sherpa`
    whose sibling `train.json` records a Parakeet base). Never inspects the
    user's directory name, so telemetry family cannot leak custom names."""
    import json
    from pathlib import Path
    if not name.startswith("sherpa:"):
        return False
    path = Path(name.removeprefix("sherpa:")).expanduser()
    if path.name != "sherpa":
        return False
    meta_path = path.parent / "train.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    base = str(meta.get("base", ""))
    base_id = str(meta.get("base_id", ""))
    return base in (PARAKEET, PARAKEET_V3) or base_id.startswith("nvidia/parakeet")


def is_sherpa_cohere(name: str) -> bool:
    """Whether `name` is Cohere Transcribe run by sherpa-onnx: a catalog
    entry, or a `sherpa:<dir>` holding that export (its tokens.txt has the
    v2 `<|clean|>` prompt token, which no transducer's has)."""
    if runtime_of(name) != "sherpa-onnx":
        return False
    m = info(name)
    if m is not None:
        return m.name.startswith("cohere-transcribe")
    from pathlib import Path
    from voiceio.config import MODELS_DIR
    path = Path(name.removeprefix("sherpa:")).expanduser()
    tokens = (path if path.is_absolute() else MODELS_DIR / path) / "tokens.txt"
    try:
        return "<|clean|>" in tokens.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def family(name: str) -> str:
    """'parakeet', 'cohere', 'whisper', 'whisper.cpp' or 'sherpa-onnx': the kind of
    model, never the name itself (a fine-tune's name is a path under $HOME)."""
    runtime = runtime_of(name)
    if runtime == "faster-whisper":
        return "whisper"
    if runtime == "cohere":
        return "cohere"
    if runtime == "whisper.cpp":
        return "whisper.cpp"
    if is_sherpa_cohere(name):
        return "cohere"
    m = info(name)
    if m is not None and m.name.startswith("parakeet"):
        return "parakeet"
    if _finetune_is_parakeet(name):
        return "parakeet"
    return "sherpa-onnx"


def is_whisper(name: str) -> bool:
    """Whether `name` decodes with faster-whisper (Whisper CT2 fine-tunes)."""
    return runtime_of(name) == "faster-whisper"


def is_parakeet(name: str) -> bool:
    """Whether `name` decodes with a Parakeet sherpa-onnx model (stock or fine-tuned)."""
    return family(name) == "parakeet"


def is_cohere(name: str) -> bool:
    """Whether `name` decodes with a Cohere Transcribe 2.0 model (stock or
    fine-tuned) on PyTorch — what `voiceio learn` fine-tunes. The sherpa-onnx
    export is `is_sherpa_cohere`."""
    return runtime_of(name) == "cohere"


def default_model(language: str = "en") -> str:
    """`[model] name` when the config doesn't set one.

    1. Cohere Transcribe 2.0 Nano when `[cohere]` (`torch` + `transformers>=5.27.0`)
       is installed and the language is one of its 14 languages (or `"auto"`):
       beats stock Parakeet on WER, vocab recall, speed, and multilingual support.
    2. Parakeet when `sherpa-onnx` has the NeMo TDT modified_beam_search fix
       (English gets v2; the other 24 European languages get v3).
    3. Whisper `small` otherwise.
    """
    if not language or language == "auto" or language in COHERE_LANGUAGES:
        from voiceio.core.decoders.cohere import features as cohere_features
        if cohere_features().usable:
            return COHERE_NANO
    if language in PARAKEET_V3_LANGUAGES:
        from voiceio.core.decoders.sherpa import features
        if features().length_reward:
            return PARAKEET if language == "en" else PARAKEET_V3
    return WHISPER_DEFAULT
