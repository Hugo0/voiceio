"""Cohere Transcribe 2.0 decoder (HuggingFace transformers, CPU dynamic int8 or GPU).

`CohereLabs/cohere-transcribe-2.0-nano` (456M, Apache 2.0, 14 languages) uses a
FastConformer encoder + GQA Transformer decoder with built-in `clean`
(disfluency-free) and `verbatim` transcription modes.

On CPU, native `bfloat16` (AVX-512 BF16 on modern x86_64) runs ~22x realtime
with zero WER loss, half the RAM, and sub-second load time. CPUs without it run
dynamic `int8`, except for the encoder's feed-forward outputs (see
`_stays_float`), with the accuracy of float32. Local PEFT LoRA fine-tunes (`cohere:<dir>` containing
`adapter_config.json`) are merged into the base weights on load so fine-tuned
models run at the same CPU speed.

All heavy dependencies (`torch`, `transformers`, `peft`) are imported lazily so
the base headless/server install stays lightweight.
"""
from __future__ import annotations

import functools
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voiceio.core.decoders.base import (
    Bias,
    BiasMode,
    Capabilities,
    DecodeError,
    DecodeResult,
)
from voiceio.core.decoders.loops import TOKENS_SEEN, collapse_loops, stuck

log = logging.getLogger(__name__)

# Catalog short names -> HuggingFace repo IDs.
HF_REPO_IDS: dict[str, str] = {
    "cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
}

DEFAULT_REPO = HF_REPO_IDS["cohere-transcribe-2.0-nano"]

# The 14 languages trained into Cohere Transcribe 2.0.
SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    "en fr de it es pt el nl pl ar vi zh ja ko".split()
)

DEFAULT_TRANSCRIPT_MODE = "clean"
# Measured on v0007 held-out dictations (CohereLabs/cohere-transcribe-2.0-nano):
# proper-noun trie LogitsProcessor boosts zero-shot vocab recall 73.1% -> 92.3%
# (+19.2 pts) while improving WER (5.13% -> 5.05%) at ~20x RT greedy.
# Fine-tuned LoRA adapters already assign high probability to known jargon, so
# they use a gentler boost to avoid over-biasing.
STOCK_START_BOOST = 1.5
STOCK_CONT_BOOST = 3.0
FINETUNE_START_BOOST = 0.8
FINETUNE_CONT_BOOST = 2.0
# Decode at most 30s per generate() call so multi-minute clips don't batch
# dozens of 30s chunks in parallel and spike activation/KV-cache RAM.
MAX_CHUNK_SECS = 30.0
_CUT_SEARCH_FROM_SECS = 22.0
_SAMPLE_RATE = 16000
# Audio that loops is decoded again in halves, down to this.
_MIN_HALVE_SECS = 10.0
_MAX_TOKENS_PER_SEC = 15


def _split_long_audio(wav: np.ndarray, max_secs: float = MAX_CHUNK_SECS) -> list[np.ndarray]:
    """Split audio longer than `max_secs` at the quietest interior 200ms spot."""
    max_samples = int(max_secs * _SAMPLE_RATE)
    if wav.size <= max_samples:
        return [wav]
    search_from = int(_CUT_SEARCH_FROM_SECS * _SAMPLE_RATE)
    win = int(0.2 * _SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    start = 0
    while start < wav.size:
        if wav.size - start <= max_samples:
            chunks.append(wav[start:])
            break
        lo = start + search_from
        hi = start + max_samples
        seg = wav[lo:hi]
        if seg.size >= win:
            # Energy in non-overlapping 200ms frames; cut at the quietest one.
            n_frames = seg.size // win
            frames = seg[: n_frames * win].reshape(n_frames, win)
            quiet_idx = int(np.argmin(np.mean(frames * frames, axis=1)))
            cut = lo + quiet_idx * win + win // 2
        else:
            cut = hi
        chunks.append(wav[start:cut])
        start = cut
    return chunks


def _halves(wav: np.ndarray) -> list[np.ndarray]:
    """Cut `wav` in two at the quietest 200ms spot of its middle third."""
    win = int(0.2 * _SAMPLE_RATE)
    lo = wav.size // 3
    n = lo // win
    frames = wav[lo:lo + n * win].reshape(n, win)
    cut = lo + int(np.argmin(np.mean(frames * frames, axis=1))) * win + win // 2
    return [wav[:cut], wav[cut:]]


def _stop_when_stuck(input_ids, scores, **kwargs):
    """Stopping criterion for `generate`: end a sequence that repeats itself,
    which would otherwise run on to the length limit."""
    import torch
    return torch.tensor([stuck(row) for row in input_ids[:, -TOKENS_SEEN:].tolist()],
                        dtype=torch.bool, device=input_ids.device)


@dataclass(frozen=True)
class CohereFeatures:
    torch_installed: bool = False
    transformers_installed: bool = False
    cohere_asr_v2: bool = False

    @property
    def usable(self) -> bool:
        return self.torch_installed and self.transformers_installed and self.cohere_asr_v2


@functools.lru_cache(maxsize=1)
def features() -> CohereFeatures:
    """Detect whether PyTorch + transformers with Cohere ASR v2 support are importable."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return CohereFeatures()
    try:
        import transformers
    except ImportError:
        return CohereFeatures(torch_installed=True)
    has_v2 = hasattr(transformers, "CohereAsrV2ForConditionalGeneration")
    if not has_v2:
        try:
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING
            has_v2 = "cohere_asr_v2" in CONFIG_MAPPING
        except Exception:  # noqa: BLE001
            has_v2 = False
    return CohereFeatures(
        torch_installed=True,
        transformers_installed=True,
        cohere_asr_v2=has_v2,
    )


def capabilities_for() -> Capabilities:
    return Capabilities(bias=BiasMode.UNBOUNDED)


def _proper_nouns(hotwords: str | None) -> tuple[str, ...]:
    """Extract proper nouns (terms with at least one uppercase letter) from `Bias.hotwords`.

    Matches `sherpa.py`: biasing lowercase jargon causes false insertions.
    """
    if not hotwords:
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for raw in hotwords.replace("\n", ",").split(","):
        term = raw.strip()
        if term and term not in seen and any(c.isupper() for c in term):
            seen.add(term)
            out.append(term)
    return tuple(out)


class TrieHotwordLogitsProcessor:
    """Autoregressive trie logit-biasing for unbounded proper-noun vocabularies.

    Applies a gentle `start_boost` to the first subword of each proper noun and
    a stronger `cont_boost` to continuation subwords once a prefix has already
    been emitted, so biasing fires primarily when the acoustics match the start
    of a vocabulary term.
    """

    def __init__(
        self,
        tokenizer,
        terms: tuple[str, ...],
        *,
        start_boost: float = STOCK_START_BOOST,
        cont_boost: float = STOCK_CONT_BOOST,
    ):
        import torch

        self.start_boost = start_boost
        self.cont_boost = cont_boost
        self.root: dict[int, dict] = {}
        start_ids: set[int] = set()
        self.max_len = 0

        for term in terms:
            # Encode with and without leading space so sentence-start and mid-sentence match.
            for variant in (term, " " + term):
                ids = tokenizer.encode(variant, add_special_tokens=False)
                if not ids:
                    continue
                start_ids.add(ids[0])
                node = self.root
                for tid in ids:
                    node = node.setdefault(tid, {})
                if len(ids) > self.max_len:
                    self.max_len = len(ids)

        self._start_ids = sorted(start_ids)
        self._start_tensor = (
            torch.tensor(self._start_ids, dtype=torch.long) if self._start_ids else None
        )

    def __call__(self, input_ids, scores):
        import torch

        if self._start_tensor is not None and self.start_boost > 0.0:
            scores[:, self._start_tensor.to(scores.device)] += self.start_boost
        if self.cont_boost > 0.0 and self.max_len > 1:
            bsz, seq_len = input_ids.shape
            lookback = min(seq_len, self.max_len - 1)
            for b in range(bsz):
                tail = input_ids[b, seq_len - lookback :].tolist()
                boost_next: set[int] = set()
                for k in range(len(tail)):
                    node = self.root
                    for tid in tail[k:]:
                        node = node.get(tid)
                        if node is None:
                            break
                    else:
                        if node:
                            boost_next.update(node.keys())
                if boost_next:
                    idx = torch.tensor(sorted(boost_next), dtype=torch.long, device=scores.device)
                    scores[b, idx] += self.cont_boost
        return scores


def default_threads() -> int:
    return max(1, min(8, (os.cpu_count() or 4) // 2 or 1))


def resolve_source(name: str) -> tuple[str, str]:
    """Return ``(model_source, label)`` for a catalog name or ``cohere:<path-or-repo>``."""
    if name in HF_REPO_IDS:
        return HF_REPO_IDS[name], name
    if name.startswith("cohere:"):
        raw = name.split(":", 1)[1].strip()
        if raw in HF_REPO_IDS:
            return HF_REPO_IDS[raw], raw
        try:
            path = Path(raw).expanduser()
        except RuntimeError:  # "~nosuchuser/..."
            return raw, raw
        if path.exists():
            label = path.parent.name if path.name == "cohere" and path.parent.name else path.name
            return str(path), label
        return raw, raw
    return name, name


def _stays_float(name: str) -> bool:
    """Whether the `nn.Linear` called ``name`` must not become int8.

    `down_proj` of the encoder's feed-forward blocks gets the product of two
    projections; probably its few large values leave the rest too little of the 8 bits.
    With it in int8 English loses little, but other languages fall apart. All in
    int8 against all but this, 50 FLEURS clips each: German 12.0 -> 5.2 % word
    errors, Spanish 7.0 -> 1.9, Greek 18.9 -> 7.7, Japanese 31.3 -> 3.6 (of
    characters); about 8 % slower, 0.2 GB more memory. No other layer matters.
    """
    parts = name.split(".")
    return ("encoder" in parts and "decoder" not in parts and parts[-1] == "down_proj"
            and any(p.startswith("feed_forward") for p in parts))


def _quantize_linear_low_ram(model, torch) -> tuple[object, bool]:
    """Quantize the `nn.Linear` layers to dynamic `qint8` one by one from `bfloat16`.

    Avoids materializing a full `float32` copy of the 456M model in RAM during
    startup (cuts peak RSS from ~3.5-4.3 GB down to ~2.5 GB so the decoder fits
    comfortably inside 4 GB cgroup / low-RAM servers). Returns the model and
    whether it is int8 now.
    """
    import gc

    from voiceio import memory

    q_ao = getattr(torch, "ao", None)
    q_mod = getattr(getattr(q_ao, "nn", None), "quantized", None)
    q_lin_cls = getattr(getattr(q_mod, "dynamic", None), "Linear", None)
    q_cfg = getattr(getattr(q_ao, "quantization", None), "default_dynamic_qconfig", None)
    engine = getattr(getattr(getattr(torch, "backends", None), "quantized", None), "engine", "none")
    if (q_lin_cls is None or q_cfg is None or engine == "none"
            or not any(_stays_float(n) for n, _ in model.named_modules())):
        # Slow and right, rather than fast and wrong outside English.
        log.warning("Cohere Transcribe runs in float32, which is slower: this PyTorch has no "
                    "int8 layers, or this transformers version names the model's layers differently")
        return model.float(), False

    for path, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear) or _stays_float(path):
            for p in mod.parameters(recurse=False):
                if p.dtype != torch.float32:
                    p.data = p.data.float()
            for name, b in list(mod.named_buffers(recurse=False)):
                if b is not None and b.is_floating_point() and b.dtype != torch.float32:
                    mod.register_buffer(name, b.float())

    def _replace(parent, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            path = f"{prefix}{name}"
            if _stays_float(path):
                continue
            if isinstance(child, torch.nn.Linear):
                child.weight.data = child.weight.data.float()
                if child.bias is not None:
                    child.bias.data = child.bias.data.float()
                child.qconfig = q_cfg
                setattr(parent, name, q_lin_cls.from_float(child))
                del child
            else:
                _replace(child, f"{path}.")

    _replace(model)
    gc.collect()
    memory.give_back()
    return model, True


class CohereDecoder:
    """Decoder backed by HuggingFace `CohereLabs/cohere-transcribe-2.0*`."""

    capabilities = Capabilities(bias=BiasMode.UNBOUNDED)

    def __init__(
        self,
        model_source: str,
        *,
        language: str = "en",
        transcript_mode: str = DEFAULT_TRANSCRIPT_MODE,
        device: str = "auto",
        compute_type: str = "auto",
        threads: int | None = None,
        label: str | None = None,
        local_files_only: bool = False,
    ):
        self._source = model_source
        # True: never fetch from the Hub (setup with downloads switched off).
        self._local_only = local_files_only
        self.name = label or model_source
        if not language or language == "auto":
            self._language: str | None = None
        elif language in SUPPORTED_LANGUAGES:
            self._language = language
        else:
            log.warning(
                "Cohere Transcribe does not support language %r; falling back to 'en'",
                language,
            )
            self._language = "en"
        self._transcript_mode = transcript_mode if transcript_mode in ("clean", "verbatim") else DEFAULT_TRANSCRIPT_MODE
        self._device_pref = device
        self._compute_type = compute_type
        self._threads = threads or default_threads()
        self._lock = threading.Lock()
        self._processor = None
        self._model = None
        self._device = "cpu"
        self._dtype = None
        self._is_finetune = False
        self._trie_cache_key: str | None = None
        self._trie_cache_proc = None
        self._load()

    def _select_cpu_mode(self, torch) -> tuple[object, bool]:
        """Return ``(dtype, dynamic_int8)`` for CPU execution."""
        ct = self._compute_type
        if ct == "dynamic_int8":
            return torch.float32, True
        if ct == "float32":
            return torch.float32, False
        if ct in ("bfloat16", "bf16"):
            return torch.bfloat16, False
        # auto / default ("int8" from ModelConfig): prefer native AVX-512 BF16
        # (22x RT, 0 WER loss) when available; on older CPUs without AVX-512 BF16,
        # honor explicit "int8" with dynamic int8 (~2.5x faster & half the RAM of fp32).
        cpu_mod = getattr(torch, "cpu", None)
        bf16_check = getattr(cpu_mod, "_is_avx512_bf16_supported", None)
        if callable(bf16_check) and bf16_check():
            return torch.bfloat16, False
        if ct == "int8":
            return torch.float32, True
        return torch.float32, False

    def _load(self) -> None:
        feat = features()
        if not feat.torch_installed:
            raise DecodeError("PyTorch is required for Cohere Transcribe: pip install 'python-voiceio[cohere]'")
        if not feat.transformers_installed or not feat.cohere_asr_v2:
            raise DecodeError(
                "transformers>=5.27.0 is required for Cohere Transcribe 2.0: "
                "pip install 'python-voiceio[cohere]'"
            )
        # On a CUDA card transformers would fetch compiled code from the Hub by
        # itself and run it: more than the model anybody asked for.
        os.environ.setdefault("USE_HUB_KERNELS", "0")
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
        mps_ok = bool(mps_mod is not None and callable(getattr(mps_mod, "is_available", None)) and mps_mod.is_available())
        use_cuda = (
            self._device_pref == "cuda"
            or (self._device_pref == "auto" and torch.cuda.is_available())
        )
        use_mps = (
            not use_cuda
            and (
                self._device_pref == "mps"
                or (self._device_pref == "auto" and mps_ok)
            )
        )
        self._device = "cuda" if use_cuda else ("mps" if use_mps else "cpu")
        if self._device == "cpu" and self._threads > 0:
            torch.set_num_threads(self._threads)

        if use_cuda:
            dtype, quantize = torch.bfloat16, False
        elif use_mps:
            dtype, quantize = torch.float32, False
        else:
            dtype, quantize = self._select_cpu_mode(torch)
        self._dtype = dtype
        # When dynamic int8 is selected on CPU, load & merge weights in bfloat16
        # (half the RAM) and quantize Linear layers one-by-one into float32/qint8.
        load_dtype = torch.bfloat16 if quantize else dtype

        source_path = Path(self._source)
        adapter_cfg = source_path / "adapter_config.json" if source_path.is_dir() else None
        if adapter_cfg is not None and adapter_cfg.is_file():
            self._is_finetune = True
            self._load_peft_adapter(source_path, self._device, load_dtype, quantize)
            return

        t0 = time.monotonic()
        local = self._local_only
        self._processor = AutoProcessor.from_pretrained(self._source, local_files_only=local)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(self._source, dtype=load_dtype,
                                                          local_files_only=local)
        model.eval()
        if self._device != "cpu":
            model = model.to(self._device)
        elif quantize:
            model, quantize = _quantize_linear_low_ram(model, torch)
        self._model = model
        log.info(
            "Loaded Cohere Transcribe %s on %s (dtype=%s, int8=%s) in %.1fs",
            self.name, self._device, dtype, quantize, time.monotonic() - t0,
        )

    def _load_peft_adapter(self, adapter_dir: Path, device: str, load_dtype, quantize: bool) -> None:
        import json

        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        try:
            from peft import PeftModel
        except ImportError as e:
            raise DecodeError(
                f"peft is required to load LoRA adapter {adapter_dir}: pip install peft"
            ) from e

        cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        base_id = cfg.get("base_model_name_or_path") or DEFAULT_REPO
        t0 = time.monotonic()
        proc_src = str(adapter_dir) if (adapter_dir / "processor_config.json").is_file() else base_id
        local = self._local_only
        self._processor = AutoProcessor.from_pretrained(proc_src, local_files_only=local)
        base = AutoModelForSpeechSeq2Seq.from_pretrained(base_id, dtype=load_dtype,
                                                         local_files_only=local)
        merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
        del base
        merged.eval()
        if device != "cpu":
            merged = merged.to(device)
        elif quantize:
            merged, quantize = _quantize_linear_low_ram(merged, torch)
        self._model = merged
        log.info(
            "Loaded & merged Cohere LoRA %s (base=%s) on %s (dtype=%s, int8=%s) in %.1fs",
            self.name, base_id, self._device, self._dtype, quantize, time.monotonic() - t0,
        )

    def _logits_processors(self, hotwords: str | None):
        """Return a cached `LogitsProcessorList` for proper-noun hotwords, or None."""
        if not hotwords or self._processor is None:
            return None
        tokenizer = getattr(self._processor, "tokenizer", None)
        if tokenizer is None:
            return None
        if hotwords == self._trie_cache_key:
            return self._trie_cache_proc
        terms = _proper_nouns(hotwords)
        if not terms:
            self._trie_cache_key = hotwords
            self._trie_cache_proc = None
            return None
        start_b = FINETUNE_START_BOOST if self._is_finetune else STOCK_START_BOOST
        cont_b = FINETUNE_CONT_BOOST if self._is_finetune else STOCK_CONT_BOOST
        proc = TrieHotwordLogitsProcessor(tokenizer, terms, start_boost=start_b, cont_boost=cont_b)
        try:
            from transformers import LogitsProcessorList
            lp = LogitsProcessorList([proc])
        except Exception:  # noqa: BLE001 — faked transformers in unit tests
            lp = [proc]
        self._trie_cache_key = hotwords
        self._trie_cache_proc = lp
        return lp

    def decode(self, audio: np.ndarray, *, final: bool = False,
               bias: Bias = Bias()) -> DecodeResult:
        if self._model is None or self._processor is None:
            raise DecodeError("Cohere Transcribe decoder is closed")
        wav = np.asarray(audio, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            return DecodeResult("", (), 0.0)

        t0 = time.monotonic()
        parts: list[str] = []
        with self._lock:
            lp = self._logits_processors(bias.hotwords)
            try:
                for chunk in _split_long_audio(wav):
                    if chunk.size and (piece := self._transcribe(chunk, lp, recover=final)):
                        parts.append(piece)
            except Exception as e:  # noqa: BLE001
                raise DecodeError(f"Cohere Transcribe decode failed: {e}") from e
        # A loop can also span chunks.
        return DecodeResult(collapse_loops(" ".join(parts)), (), time.monotonic() - t0)

    def _transcribe(self, wav: np.ndarray, lp, *, recover: bool) -> str:
        """The text of one chunk, without repetition loops.

        A loop hides what was said after it, so with `recover` the audio is
        decoded again: without hotwords, which can start a loop and keep it
        going, then in halves. Each decode ends soon after it starts to loop,
        except the last one of a short piece: what sounds like a loop may be
        speech, and a decoder that gets to the end by itself was not stuck."""
        text, looped = self._generate(wav, lp)
        if looped and recover:
            log.warning("Cohere Transcribe repeated itself on %.1fs of audio; decoding it again",
                        wav.size / _SAMPLE_RATE)
            if lp is not None:
                text, looped = self._generate(wav, None)
            if looped and wav.size >= _MIN_HALVE_SECS * _SAMPLE_RATE:
                halves = [self._transcribe(h, None, recover=True) for h in _halves(wav)]
                if joined := " ".join(filter(None, halves)):
                    text, looped = joined, False
            elif looped:
                text, looped = self._generate(wav, None, to_the_end=True)
        return collapse_loops(text, was_stuck=looped)

    def _generate(self, wav: np.ndarray, lp, *, to_the_end: bool = False) -> tuple[str, bool]:
        """One greedy pass over `wav`: its text, and whether it fell into a loop
        (`to_the_end`: and never got out of it, within more tokens than anybody
        says in that time)."""
        import torch

        inputs = self._processor.apply_transcription_request(
            wav,
            language=self._language,
            transcript_mode=self._transcript_mode,
        )
        prepared = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                if v.is_floating_point():
                    v = v.to(device=self._device, dtype=self._dtype)
                else:
                    v = v.to(device=self._device)
            prepared[k] = v
        gen_kwargs = {"logits_processor": lp} if lp is not None else {}
        if to_the_end:
            gen_kwargs["max_new_tokens"] = 32 + int(_MAX_TOKENS_PER_SEC * wav.size / _SAMPLE_RATE)
        else:
            gen_kwargs["stopping_criteria"] = [_stop_when_stuck]
        with torch.inference_mode():
            out_ids = self._model.generate(**prepared, **gen_kwargs)
        decoded = self._processor.decode(
            out_ids,
            skip_special_tokens=True,
            audio_chunk_index=inputs.get("audio_chunk_index"),
        )
        text = (decoded[0] if isinstance(decoded, list) else str(decoded)).strip()
        rows = [row if isinstance(row, list) else row.tolist() for row in out_ids]
        if to_the_end:
            eos = self._processor.tokenizer.eos_token_id
            return text, any(eos not in row for row in rows)
        return text, any(map(stuck, rows)) or collapse_loops(text) != text

    def healthy(self) -> bool:
        return self._model is not None and self._processor is not None

    def recover(self) -> None:
        if not self.healthy():
            self._load()

    def close(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
