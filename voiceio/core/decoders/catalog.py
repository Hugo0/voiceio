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
PARAKEET_ULTRA = "parakeet-tdt-0.6b-ultra"      # v3, trained further by Moondream
COHERE_NANO = "cohere-transcribe-2.0-nano"
# The same model exported to ONNX by sherpa-onnx: no torch, no transformers.
COHERE_NANO_ONNX = "cohere-transcribe-2.0-nano-onnx"
COHERE_NANO_ONNX_INT8 = "cohere-transcribe-2.0-nano-onnx-int8"
# The 25 European languages of Parakeet v3 and Ultra. They detect which one
# is spoken by themselves, so `[model] language` only picks the model.
PARAKEET_V3_LANGUAGES = frozenset(
    "bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split())
# The 14 languages Cohere Transcribe 2.0 was trained on.
COHERE_LANGUAGES = frozenset(
    "en fr de it es pt el nl pl ar vi zh ja ko".split())


@dataclass(frozen=True)
class HubFiles:
    """A model's files in a Hugging Face repository, at one revision. Nobody
    can change what a revision holds, unlike a release archive, which gets
    replaced under the same name; still, each file has its pinned sha256."""
    repo: str
    revision: str
    files: tuple[tuple[str, str, int], ...]     # name, sha256, bytes

    def url(self, name: str) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{name}"

    @property
    def size(self) -> int:
        return sum(size for _, _, size in self.files)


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
    # Models voiceio downloads itself (sherpa-onnx): its files, and where those
    # can't be had a release tarball (its sha256 and size), which holds the
    # same ones. faster-whisper models come from the HF cache.
    # `sha256` may be a tuple of known-good digests: upstream sometimes
    # re-uploads an archive, and old caches and mirrors still hold the old one.
    # Every digest is pinned by hand; never trust a live one from GitHub.
    url: str = ""
    sha256: str | tuple[str, ...] = ""
    size_mb: int = 0
    hub: HubFiles | None = None

    @property
    def download_mb(self) -> int:
        return round(self.hub.size / 1e6) if self.hub else self.size_mb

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
                      # 2026-12-24: the same weights but for float rounding (1e-7).
                      "a9f4d77966a4e739464084347424dbaf284f905534cf9864b76bdeb684de4bcc",
                      "157c157bc51155e03e37d2466522a3a737dd9c72bb25f36eb18912964161e1ad",
                      # 2026-12-25: the encoder's weights in a file of their own, which
                      # takes less memory (k2-fsa/sherpa-onnx#4558). Same graph, weights
                      # but for float rounding, same text on upstream's samples.
                      "32138e576b4f074155bb3c51f3a7c242c741948b5fce2c6e670cfbf43ccd4775"),
              size_mb=482,
              hub=HubFiles(
                  "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
                  "84b478d541cdbf0c296a7ab5f1e20a6f8f998114",
                  (("encoder.int8.onnx",
                    "92a10bd9c23936ea0566c29f963bc57c2a5df4261b6a8921c39abea66557ca8b", 652282309),
                   ("decoder.int8.onnx",
                    "4d097bae3bac5c96018d5293ba39f1b657296102b142affda40378f38b020f41", 7257753),
                   ("joiner.int8.onnx",
                    "77a29f3e5ac7d37074e0af465391b80f314015d5b97f0f90c6c7767f1d56f428", 1739080),
                   ("tokens.txt",
                    "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d", 9384)))),
    ModelInfo(PARAKEET_V3, "sherpa-onnx", "600M", "CC-BY-4.0", BiasMode.UNBOUNDED,
              languages=",".join(sorted(PARAKEET_V3_LANGUAGES)),
              notes="25 European languages; parakeet-tdt-0.6b-ultra makes fewer mistakes in most of "
                    "them; the base `voiceio learn` fine-tunes for them",
              url=f"{_SHERPA_RELEASES}/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
              # Re-uploaded upstream 2026-12-14 with a better encoder (29 fp32
              # convolutions, fewer dropped words: k2-fsa/sherpa-onnx#4510) and
              # 2026-11-07 (Hugo0/voiceio#9); the older ones stay valid.
              sha256=("a2bc508667e1016024d4a335627c1f3d866a0b9e70a2279fed299b18e756e3d1",
                      # 2026-12-24: the same weights but for float rounding (1e-7).
                      "daf34ca320386195087cf4a8fe1080b50cc3da2a5648a6a06291f69be5ca18e8",
                      "1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9",
                      "5793d0fd397c5778d2cf2126994d58e9d56b1be7c04d13c7a15bb1b4eafb16bf",
                      # 2026-12-25: as for v2, the weights in their own file.
                      "45894326b0394a80b928be7f80dad937e94275acd0ebbd8de356c95f4d539f9d"),
              size_mb=488,
              hub=HubFiles(
                  "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
                  "47ae16ffe8296c615b38407145d645adf5f9e8c0",
                  (("encoder.int8.onnx",
                    "269c3819b33395c9a85b68afa6378d76cb52ccb2f38cb9e657285c23e0a1ebe8", 653312901),
                   ("decoder.int8.onnx",
                    "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5", 11845274),
                   ("joiner.int8.onnx",
                    "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98", 6355277),
                   ("tokens.txt",
                    "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d", 93939),
                   ("bpe.vocab",
                    "41d5e71b3591642eff088151efd7acd4e750124cc0054c8ba9fa3245187a4804", 117408)))),
    # Same graph, tokens and speed as v3. On 2,400 FLEURS clips in the 24
    # languages other than English: 11.4 % word errors against v3's 13.4 %.
    ModelInfo(PARAKEET_ULTRA, "sherpa-onnx", "600M", "CC-BY-4.0", BiasMode.UNBOUNDED,
              languages=",".join(sorted(PARAKEET_V3_LANGUAGES)),
              notes="the default for the 24 European languages besides English: Parakeet v3 trained "
                    "further by Moondream, fewer mistakes at the same speed; v2 stays the English default",
              url=f"{_SHERPA_RELEASES}/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8.tar.bz2",
              # Not the archive before 2026-12-24: it has the encoder that drops
              # words (k2-fsa/sherpa-onnx#4595).
              sha256=("146a05bee1b4469581783aa27b6d24e0c6fe3da95c7771bb869d84f3328a743d",
                      # 2026-12-25: as for v2, the weights in their own file.
                      "daf0c8a415d98707b4d0815387d9fce02449725710f7447062578a5dd823d50b"),
              size_mb=488,
              hub=HubFiles(
                  "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8",
                  "4b0343cafa24552cee726dedd0c36d7aaf97d87d",
                  (("encoder.int8.onnx",
                    "11c856ea0e80397aeff33bdb14ff80e7adf67d331da1797626a9c57b16aa1250", 653312951),
                   ("decoder.int8.onnx",
                    "1fab98fe6c12aded87d2da66272cc9e148d0a0044ce3850a12fe56302ec4a922", 11845274),
                   ("joiner.int8.onnx",
                    "8a71aaccfdba3d451775507a889afd2257d2e754463fd81095a8c8f290f924c2", 6355277),
                   ("tokens.txt",
                    "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d", 93939),
                   ("bpe.vocab",
                    "41d5e71b3591642eff088151efd7acd4e750124cc0054c8ba9fa3245187a4804", 117408)))),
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
    ModelInfo(COHERE_NANO_ONNX, "sherpa-onnx", "456M", "Apache-2.0", BiasMode.NONE, experimental=True,
              languages=",".join(sorted(COHERE_LANGUAGES)),
              notes="Cohere Transcribe 2.0 Nano without PyTorch (fp32 ONNX, 1.8 GB on disk): "
                    "14 languages, `clean` mode, NO vocabulary biasing; needs sherpa-onnx "
                    "newer than 2.0.4",
              url=f"{_SHERPA_RELEASES}/sherpa-onnx-cohere-transcribe-2.0-nano.tar.bz2",
              sha256="ec4960bec0400d68f454dfc506b01e6e4f6dc9722822c6789b5c769c8cf6c8bf",
              size_mb=643,
              hub=HubFiles(
                  "csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano",
                  "037c1b5a058950784bf9c68d4e399caf0c22d83f",
                  (("cohere-encoder.onnx",
                    "502ab942478e833bffc3fdc688dc9adb5c214fd949f9e0b1b1ce1f4e2aa49f00", 1468803211),
                   ("cohere-decoder.onnx",
                    "0424fe863d9051ed4c9d6e64f1aead350c2950bc870fe09d518da2eb9f18c8d1", 369390840),
                   ("tokens.txt",
                    "21ab6cd6f8e45f78021764f2e904e66434ff3a82508463a7f0a218eada320899", 207432)))),
    ModelInfo(COHERE_NANO_ONNX_INT8, "sherpa-onnx", "456M", "Apache-2.0", BiasMode.NONE, experimental=True,
              languages=",".join(sorted(COHERE_LANGUAGES)),
              notes="the int8 export of the above (0.95 GB on disk): faster, and as "
                    "accurate as PyTorch in float32 (184 to 188 errors, 160 FLEURS clips, de fr ja en)",
              url=f"{_SHERPA_RELEASES}/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2",
              sha256="9ebcb7a6e2717f685111d515e39e872bc54e9c2bd45c2b16a52e8b619b9cafb3",
              size_mb=516,
              hub=HubFiles(
                  "csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano-int8",
                  "e8087fbfca7657daa7b26e19b91f4c4ce4f366ac",
                  (("cohere-encoder.int8.onnx",
                    "7625f9d004119645e2060e4838ac89eeece62b7908d69b210a4d33af56723104", 754558826),
                   ("cohere-decoder.int8.onnx",
                    "2cf352c3c11f894d5bee528a5adbaa66751dd541655996085e3fb0d7a52ed706", 199935724),
                   ("tokens.txt",
                    "21ab6cd6f8e45f78021764f2e904e66434ff3a82508463a7f0a218eada320899", 207432)))),
)


def info(name: str) -> ModelInfo | None:
    """Catalog entry for a model name (custom paths and fine-tunes return None)."""
    for m in CATALOG:
        if m.name == name or (m.name.startswith("whispercpp:") and name.startswith("whispercpp:")):
            return m
    return None


def understands(name: str, language: str) -> bool:
    """Whether this model writes that language. True where nobody knows: a
    fine-tune, a server. "auto" needs a model with more languages than one."""
    m = info(name)
    languages = m.languages if m is not None else "en" if name.endswith(".en") else "multilingual"
    if languages == "multilingual" or not language:
        return True
    return languages != "en" if language == "auto" else language in languages.split(",")


def language_problem(name: str, language: str) -> str:
    """What to tell someone whose model doesn't know their language, or ""."""
    if understands(name, language):
        return ""
    from voiceio.setup.languages import language_name
    m = info(name)
    only = "understands only English" if m is None or m.languages == "en" else "doesn't understand it"
    return (f"Your language is set to {language_name(language)}, and {name} {only}. "
            "For a model that fits: voiceio models use auto")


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


def training_base(name: str) -> str:
    """The stock model `voiceio learn` starts from for the Parakeet that
    dictates: a fine-tune's train.json names it."""
    if name.startswith("sherpa:"):
        import json
        from pathlib import Path
        run = Path(name.removeprefix("sherpa:")).expanduser().parent
        meta = json.loads((run / "train.json").read_text(encoding="utf-8"))
        return meta.get("base") or meta["base_id"]
    return PARAKEET_V3 if name == PARAKEET_ULTRA else name     # Ultra has no NeMo files


def parakeet_for(language: str) -> str:
    """The Parakeet for one of its languages. Someone who already has v3 keeps
    it: an update must not start a 670 MB download, or fail without network."""
    if language == "en":
        return PARAKEET
    from voiceio.core.decoders.fetch import is_downloaded
    if is_downloaded(PARAKEET_V3) and not is_downloaded(PARAKEET_ULTRA):
        return PARAKEET_V3
    return PARAKEET_ULTRA


def default_model(language: str = "en") -> str:
    """`[model] name` when the config doesn't set one.

    1. Cohere Transcribe 2.0 Nano when `[cohere]` (`torch` + `transformers>=5.27.0`)
       is installed and the language is one of its 14 languages (or `"auto"`):
       beats stock Parakeet on WER, vocab recall, speed, and multilingual support.
    2. Parakeet when `sherpa-onnx` has the NeMo TDT modified_beam_search fix
       (English gets v2; the other 24 European languages get Ultra, or v3
       where that one is already downloaded).
    3. Whisper `small` otherwise.
    """
    if not language or language == "auto" or language in COHERE_LANGUAGES:
        from voiceio.core.decoders.cohere import features as cohere_features
        if cohere_features().usable:
            return COHERE_NANO
    if language in PARAKEET_V3_LANGUAGES:
        from voiceio.core.decoders.sherpa import features
        if features().length_reward:
            return parakeet_for(language)
    return WHISPER_DEFAULT
