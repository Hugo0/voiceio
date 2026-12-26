"""Speech decoders behind one protocol (see `base`)."""
from voiceio.core.decoders.base import (
    Bias,
    BiasMode,
    Capabilities,
    DecodeError,
    DecodeResult,
    Decoder,
)

__all__ = [
    "Bias", "BiasMode", "Capabilities", "DecodeError", "DecodeResult", "Decoder",
    "build_decoder", "capabilities_of", "local_files_only",
]

_LOCAL_ONLY = False


class local_files_only:  # noqa: N801 — used as `with local_files_only():`
    """Within this block, decoders load only what is already on disk: a
    loader that would fetch missing weights (Cohere's from_pretrained) fails
    instead. Setup's selftest uses it when downloads are switched off."""

    def __enter__(self):
        global _LOCAL_ONLY
        self._prev, _LOCAL_ONLY = _LOCAL_ONLY, True
        return self

    def __exit__(self, *exc):
        global _LOCAL_ONLY
        _LOCAL_ONLY = self._prev
        return False


def capabilities_of(model_cfg) -> Capabilities:
    """The `Capabilities` build_decoder(model_cfg) would declare, without
    loading a model (doctor, `voiceio vocab show`)."""
    name = model_cfg.name
    if name.startswith("whispercpp:"):
        from voiceio.core.decoders.whispercpp import WhisperCppServer
        return WhisperCppServer.capabilities
    from voiceio.core.decoders.catalog import runtime_of
    rt = runtime_of(name)
    if rt == "sherpa-onnx":
        from voiceio.core.decoders.catalog import is_sherpa_cohere
        from voiceio.core.decoders.sherpa import SherpaCohere, capabilities_for
        if is_sherpa_cohere(name):
            return SherpaCohere.capabilities
        return capabilities_for(model_cfg.decoding)
    if rt == "cohere":
        from voiceio.core.decoders.cohere import capabilities_for as cohere_caps
        return cohere_caps()
    from voiceio.core.decoders.faster_whisper import capabilities_for
    return capabilities_for(name)


def build_decoder(model_cfg, lanes: int | None = None) -> Decoder:
    """The decoder for `[model] name`:

    - ``whispercpp:<url>``  a whisper.cpp server (e.g. Vulkan on an AMD iGPU)
    - ``parakeet-tdt-0.6b-v2`` and other sherpa-onnx catalog names: downloaded
                            on first use (see fetch.py)
    - ``sherpa:<dir>``      a sherpa-onnx transducer (dir, or a name under
                            the models dir); `[model] decoding` overrides
                            the method (modified_beam_search where the
                            installed sherpa-onnx has the TDT fix);
                            Cohere Transcribe's export (cohere-transcribe-
                            2.0-nano-onnx) decodes greedy with no hotwords
    - anything else         faster-whisper (a size name, HF repo, or path to a
                            CTranslate2 model such as a `voiceio learn` run);
                            two worker processes when `lanes` >= 2
    """
    name = model_cfg.name
    if name.startswith("whispercpp:"):
        from voiceio.core.decoders.whispercpp import WhisperCppServer
        return WhisperCppServer(name.split(":", 1)[1], language=model_cfg.language)
    from voiceio.core.decoders.catalog import runtime_of
    rt = runtime_of(name)
    if rt == "sherpa-onnx":
        return _sherpa(model_cfg)
    if rt == "cohere":
        return _cohere(model_cfg)

    from voiceio.core.decoders.faster_whisper import Transcriber, auto_cpu_threads
    lanes = model_cfg.decode_lanes if lanes is None else lanes
    if not model_cfg.cpu_threads:
        import dataclasses
        model_cfg = dataclasses.replace(model_cfg, cpu_threads=auto_cpu_threads(lanes))
    if lanes < 2:
        return Transcriber(model_cfg, local_files_only=_LOCAL_ONLY)
    return _two_lanes(model_cfg)


def _may_use_gpu(model_cfg) -> bool:
    if model_cfg.device == "auto":
        from voiceio.platform import nvidia_gpu_present
        return nvidia_gpu_present()
    return model_cfg.device != "cpu"


def _two_lanes(model_cfg) -> Decoder:
    """Both processes load at the same time. The draft one only from disk: on
    a first run the final one downloads the model, and the draft one is
    started again after that.

    On a GPU the final one loads first, alone: with room for one copy, the
    draft one could take it, and the final one failed to start or landed on
    the CPU."""
    import contextlib
    import logging
    from concurrent.futures import ThreadPoolExecutor

    from voiceio.core.decoders.faster_whisper import Transcriber
    from voiceio.core.decoders.lanes import DualLane
    log = logging.getLogger(__name__)
    draft = None
    if _may_use_gpu(model_cfg):
        final = Transcriber(model_cfg, local_files_only=_LOCAL_ONLY)
    else:
        with ThreadPoolExecutor(1, thread_name_prefix="draft-lane") as pool:
            early = pool.submit(Transcriber, model_cfg, local_files_only=True)
            try:
                final = Transcriber(model_cfg, local_files_only=_LOCAL_ONLY)
            except BaseException as e:
                if early.exception() is not None:
                    raise
                early.result().close()
                if not isinstance(e, Exception):
                    raise
                # Memory for one copy, and the draft one had it: once more, alone.
                log.warning("The decoder did not start beside a second one; starting it alone",
                            exc_info=True)
                final = Transcriber(model_cfg, local_files_only=_LOCAL_ONLY)
            else:
                with contextlib.suppress(Exception):    # not on disk yet, usually
                    draft = early.result()
    if draft is None:
        try:
            draft = Transcriber(model_cfg, local_files_only=_LOCAL_ONLY)
        except Exception:  # noqa: BLE001 — e.g. no memory for a second copy
            log.warning("Could not start a second decoder process; using one lane",
                        exc_info=True)
            return final
    return DualLane(draft=draft, final=final)


def check_runtime(name: str) -> None:
    """Raise DecodeError if the installed runtime can't run model `name`.
    Cheap (no model load): callers run it before a download of 500 MB or
    more that could not be used (build_decoder, `doctor --selftest`)."""
    from voiceio.core.decoders.catalog import is_sherpa_cohere, runtime_of
    rt = runtime_of(name)
    if rt == "sherpa-onnx":
        from voiceio.core.decoders.sherpa import COHERE_REQUIREMENT, features
        if not features().installed:
            raise DecodeError("sherpa-onnx not installed: pip install 'python-voiceio[sherpa]'")
        if is_sherpa_cohere(name) and not features().cohere_v2:
            raise DecodeError("this sherpa-onnx can't run Cohere Transcribe 2.0: "
                              f"pip install -U '{COHERE_REQUIREMENT}'")


def _sherpa(model_cfg) -> Decoder:
    from pathlib import Path

    from voiceio.core.decoders import fetch
    from voiceio.core.decoders.catalog import is_sherpa_cohere
    from voiceio.core.decoders.sherpa import (
        FINETUNE_HOTWORDS_SCORE,
        HOTWORDS_SCORE,
        SherpaCohere,
        SherpaTransducer,
        default_threads,
        lighten,
    )
    name = model_cfg.name
    cohere = is_sherpa_cohere(name)
    check_runtime(name)
    hotwords_score = HOTWORDS_SCORE
    if name.startswith("sherpa:"):
        from voiceio.core.decoders.catalog import finetune_is_parakeet, sherpa_label
        model_dir = Path(name.split(":", 1)[1]).expanduser()
        if not model_dir.is_absolute():
            model_dir = fetch.models_dir() / model_dir
        label = sherpa_label(name)
        ours = finetune_is_parakeet(name)      # from `voiceio learn`
        if (model_dir.parent / "train.json").is_file():
            hotwords_score = FINETUNE_HOTWORDS_SCORE
    else:  # a catalog model: fetched on first use, like Whisper's
        if _LOCAL_ONLY and not fetch.is_downloaded(name):
            raise DecodeError(f"model {name} is not downloaded and downloads are off")
        try:
            model_dir = fetch.download(name)
        except OSError as e:
            raise DecodeError(f"could not get model {name}: {e}") from e
        label, ours = name, True
    threads = model_cfg.cpu_threads or default_threads()
    if cohere:
        return SherpaCohere(model_dir, threads=threads, language=model_cfg.language, label=label)
    decoder = SherpaTransducer(model_dir, threads=threads,
                               method=model_cfg.decoding, hotwords_score=hotwords_score,
                               label=label)
    if ours:   # nobody else's files are touched
        lighten(model_dir, later=True)
    return decoder


def _cohere(model_cfg) -> Decoder:
    from voiceio.core.decoders.cohere import CohereDecoder, default_threads, resolve_source
    source, label = resolve_source(model_cfg.name)
    return CohereDecoder(
        source,
        language=model_cfg.language,
        device=model_cfg.device,
        compute_type=model_cfg.compute_type,
        threads=model_cfg.cpu_threads or default_threads(),
        label=label,
        local_files_only=_LOCAL_ONLY,
    )
