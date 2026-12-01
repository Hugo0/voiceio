"""TTS engine selection chain — same pattern as hotkeys/chain.py."""
from __future__ import annotations

import logging

from voiceio.backends import ProbeResult
from voiceio.config import TTSConfig

log = logging.getLogger(__name__)

# Engine classes by name
_ENGINES = {
    "espeak": "voiceio.tts.espeak:EspeakEngine",
    "piper": "voiceio.tts.piper_engine:PiperEngine",
    "edge-tts": "voiceio.tts.edge_engine:EdgeEngine",
    "supertonic": "voiceio.tts.supertonic_engine:SupertonicEngine",
    "pocket": "voiceio.tts.pocket_engine:PocketTTSEngine",
    "openai": "voiceio.tts.openai_engine:OpenAITTSEngine",
}

# Preference order when engine = "auto"
_AUTO_ORDER = ["piper", "supertonic", "pocket", "edge-tts", "espeak"]

# Engines that send the text off this machine to be synthesized. Auto-selection
# can silently land on one (edge-tts needs no install, so it probes OK wherever
# there is a network), which is fine on a desktop that opted in and wrong for a
# caller that promised its user nothing leaves the box. `allow_network=False`
# makes that promise keepable — see `select`.
CLOUD_ENGINES = frozenset({"edge-tts"})


def _create(name: str, cfg: TTSConfig):
    """Instantiate an engine by name."""
    qualname = _ENGINES[name]
    module_path, cls_name = qualname.rsplit(":", 1)
    import importlib
    module = importlib.import_module(module_path)
    cls = getattr(module, cls_name)
    if name == "piper":
        return cls(model=cfg.model)
    if name == "supertonic":
        return cls(language=cfg.language)
    if name == "pocket":
        return cls(model=cfg.model, language=cfg.language)
    if name == "openai":
        return cls(base_url=cfg.base_url, api_key=cfg.api_key, model=cfg.model)
    return cls()


def probe_all(cfg: TTSConfig) -> list[tuple[str, ProbeResult]]:
    """Probe all engines in preference order. For doctor/health check."""
    results = []
    order = _AUTO_ORDER if cfg.engine == "auto" else [cfg.engine]
    for name in order:
        if name not in _ENGINES:
            results.append((name, ProbeResult(ok=False, reason=f"unknown engine '{name}'")))
            continue
        try:
            engine = _create(name, cfg)
            results.append((name, engine.probe()))
        except Exception as e:
            results.append((name, ProbeResult(ok=False, reason=str(e))))
    return results


def select(cfg: TTSConfig, allow_network: bool = True):
    """Select the first working TTS engine.

    Returns the engine instance, or None if none available.

    `allow_network=False` removes cloud engines (`CLOUD_ENGINES`) from
    consideration, so an offline caller cannot be silently upgraded to one by
    auto-selection. An *explicit* request for a cloud engine is refused rather
    than quietly downgraded: a caller who named edge-tts and got espeak would
    ship the wrong voice without knowing.
    """
    if cfg.engine != "auto":
        if cfg.engine not in _ENGINES:
            log.warning("TTS: unknown engine '%s'", cfg.engine)
            return None
        if not allow_network and cfg.engine in CLOUD_ENGINES:
            log.warning("TTS: '%s' is a cloud engine and network use is off",
                        cfg.engine)
            return None
        if not allow_network and cfg.engine == "openai":
            from voiceio.llm_api import _is_local
            if cfg.base_url and not _is_local(cfg.base_url):
                log.warning("TTS: 'openai' points to a remote host and network use is off")
                return None
        engine = _create(cfg.engine, cfg)
        probe = engine.probe()
        if probe.ok:
            log.info("TTS: using %s", cfg.engine)
            return engine
        log.warning("TTS: %s unavailable: %s", cfg.engine, probe.reason)
        return None

    order = _AUTO_ORDER if allow_network else [
        n for n in _AUTO_ORDER if n not in CLOUD_ENGINES
    ]
    for name in order:
        try:
            engine = _create(name, cfg)
            probe = engine.probe()
            if probe.ok:
                log.info("TTS: using %s", name)
                return engine
            log.debug("TTS: %s unavailable: %s", name, probe.reason)
        except Exception as e:
            log.debug("TTS: %s failed: %s", name, e)

    # Auto-selection finding nothing is the normal state of an install
    # without the [tts] extra or espeak-ng; the caller decides if it matters.
    log.info("TTS: no engine available")
    return None
