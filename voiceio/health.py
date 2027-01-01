"""Health check / diagnostic report for all backends."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from voiceio import platform as plat
from voiceio.hotkeys import chain as hotkey_chain
from voiceio.macos_launcher import LauncherStatus
from voiceio.typers import chain as typer_chain

log = logging.getLogger(__name__)


@dataclass
class BackendStatus:
    name: str
    ok: bool
    reason: str = ""
    fix_hint: str = ""
    fix_cmd: list[str] = field(default_factory=list)
    optional: bool = False   # failing, but another backend covers it


@dataclass
class IBusStatus:
    component_installed: bool = False
    daemon_running: bool = False
    socket_reachable: bool = False
    # The engine runs while voiceio does, so a silent one only matters then.
    voiceio_running: bool = True
    gnome_source_configured: bool | None = None     # None: not GNOME, or unreadable
    env_persisted: bool = False

@dataclass
class FeatureGroups:
    processing: dict[str, str] = field(default_factory=dict)
    accuracy: dict[str, str] = field(default_factory=dict)

@dataclass
class HealthReport:
    platform: plat.Platform
    hotkey_backends: list[BackendStatus] = field(default_factory=list)
    typer_backends: list[BackendStatus] = field(default_factory=list)
    audio_ok: bool = False
    audio_reason: str = ""
    cli_in_path: bool = False
    ibus_checks: IBusStatus | None = None
    tray_ok: bool = False
    tray_reason: str = ""
    tray_fix_hint: str = ""
    features: FeatureGroups = field(default_factory=FeatureGroups)
    warnings: list[str] = field(default_factory=list)
    # What a public report says for a warning that names the user's programs or keys.
    public_wording: dict[str, str] = field(default_factory=dict)
    # Where Whisper decodes: "cuda", or "cpu (why)". "" for other backends.
    whisper_device: str = ""
    # macOS: the permissions of voiceio.app, which the launchd agent runs
    # voiceio from. None when the agent is not installed.
    macos_app: LauncherStatus | None = None
    # What the config pins ("" for auto): the daemon uses that or nothing.
    hotkey_pinned: str = ""
    typer_pinned: str = ""
    # KDE hands IBus no text field, and nothing else types.
    kde_blocks_typing: bool = False

    @property
    def active_hotkey(self) -> str | None:
        return _active(self.hotkey_backends, self.hotkey_pinned)

    @property
    def active_typer(self) -> str | None:
        return _active(self.typer_backends, self.typer_pinned)

    @property
    def all_ok(self) -> bool:
        app_ok = self.macos_app is None or self.macos_app.ok
        return (self.active_hotkey is not None and self.active_typer is not None
                and not self.kde_blocks_typing and self.audio_ok and app_ok)


def _active(backends: list[BackendStatus], pinned: str) -> str | None:
    return next((b.name for b in backends if b.ok and pinned in ("", b.name)), None)


def _pinned() -> tuple[str, str]:
    """(hotkey backend, typer) the config names."""
    try:
        from voiceio.config import load
        cfg = load()
        return tuple("" if name == "auto" else name for name in (cfg.hotkey.backend, cfg.output.method))
    except Exception:  # noqa: BLE001 — the config has its own check
        return "", ""


def _with_pinned(chain, p: plat.Platform, pinned: str) -> list:
    """What `p` can use, and first what the config names, if that isn't in it."""
    found = chain.resolve(p)
    if not pinned or any(name == pinned for name, _, _ in found):
        return found
    try:
        return chain.resolve(p, override=pinned) + found
    except Exception as e:  # noqa: BLE001 — a name that doesn't exist
        from voiceio.backends import ProbeResult
        return [(pinned, None, ProbeResult(ok=False, reason=str(e))), *found]


def check_health(p: plat.Platform | None = None) -> HealthReport:
    """Run all probes and return a health report."""
    if p is None:
        p = plat.detect()

    report = HealthReport(platform=p)
    report.hotkey_pinned, report.typer_pinned = _pinned()

    # Probe hotkey backends
    for name, backend, probe in _with_pinned(hotkey_chain, p, report.hotkey_pinned):
        report.hotkey_backends.append(BackendStatus(
            name=name, ok=probe.ok, reason=probe.reason,
            fix_hint=probe.fix_hint, fix_cmd=probe.fix_cmd,
        ))

    _mark_evdev_optional(report)

    # Probe typer backends
    for name, backend, probe in _with_pinned(typer_chain, p, report.typer_pinned):
        report.typer_backends.append(BackendStatus(
            name=name, ok=probe.ok, reason=probe.reason,
            fix_hint=probe.fix_hint, fix_cmd=probe.fix_cmd,
        ))

    if p.is_mac:
        from voiceio import macos_launcher
        report.macos_app = macos_launcher.status()
        _judge_by_the_app(report)

    # Check audio
    report.audio_reason = plat.audio_problem()
    if not report.audio_reason:
        from voiceio.portaudio_mac import load_sounddevice
        _sd = load_sounddevice()
        try:
            _sd.query_devices(kind="input")
            report.audio_ok = True
        except Exception:
            # sounddevice raises an unhelpful "Error querying device -1" here.
            report.audio_reason = "no microphone / audio input device found"

    # Check CLI in PATH
    from voiceio.service import symlinks_installed
    report.cli_in_path = symlinks_installed()

    # Tray icon
    from voiceio.tray import probe_availability
    report.tray_ok, report.tray_reason, report.tray_fix_hint = probe_availability()

    # Check features
    report.features = _check_features()

    # IBus-specific checks (only if IBus is in the typer chain)
    ibus_backends = [b for b in report.typer_backends if b.name == "ibus"]
    if ibus_backends and ibus_backends[0].ok:
        report.ibus_checks = _check_ibus()

    # Platform-specific warnings
    if report.active_hotkey == "pynput":
        if report.platform.is_windows:
            report.warnings.append(
                "Windows antivirus software may block pynput keyboard hooks. "
                "If hotkeys stop working, add voiceio to your antivirus exclusions."
            )
        elif report.platform.is_mac and report.macos_app is None:
            report.warnings.append(
                "macOS requires Accessibility permission for pynput. "
                "Grant it in System Settings → Privacy & Security → Accessibility."
            )

    if report.platform.is_mac and (why := _shortcut_problem()):
        report.warnings.append(why)
        report.public_wording[why] = "the shortcut can't work on a Mac"
    if report.platform.is_mac and (taken := _keyboard_taken()):
        report.warnings.append(taken)
        report.public_wording[taken] = "a program keeps the keyboard to itself"

    if why := _language_problem():
        report.warnings.append(why)
        report.public_wording[why] = "the speech model doesn't understand the language that is set"

    report.whisper_device, gpu = _whisper_gpu()
    if gpu:
        report.warnings.append(gpu)
    others = any(b.ok for b in report.typer_backends if b.name not in ("ibus", "clipboard"))
    if kde := _kde_input_method_warning(report.platform, can_type=others):
        report.warnings.append(kde)
        report.kde_blocks_typing = not others
    if dead := _unused_keyboard_access(report):
        report.warnings.append(dead)
    if hidden := _bubble_problem(report.platform):
        report.warnings.append(hidden)
        report.public_wording[hidden] = "the recording bubble is on but can't show"

    return report


def _language_problem() -> str:
    from voiceio import config
    from voiceio.core.decoders.catalog import language_problem
    model = config.load().model
    return language_problem(model.name, model.language)


def _judge_by_the_app(report: HealthReport) -> None:
    """The service listens and types as voiceio.app. The probes answered for
    the terminal doctor runs in, whose own permissions don't matter then."""
    from voiceio.hotkeys.pynput_backend import NO_ACCESSIBILITY
    app = report.macos_app
    if app is None:
        return
    for backends, needs in ((report.hotkey_backends, ("Accessibility", "Input Monitoring")),
                            (report.typer_backends, ("Accessibility",))):
        lacks = [p.name for p in app.missing if p.name in needs]
        for b in backends:
            if b.name != "pynput" or not (b.ok or b.reason == NO_ACCESSIBILITY):
                continue    # not installed, say
            b.ok, b.fix_hint = not (lacks or app.problem), ""
            b.reason = "" if b.ok else "voiceio.app " + (
                f"is not allowed: {', '.join(lacks)} (see below)" if lacks else "needs a repair (see below)")


def _mark_evdev_optional(report: HealthReport) -> None:
    """On X11 a working pynput covers the hotkey: show evdev as optional and
    drop its root-only udev fix, so `doctor --fix` doesn't run it."""
    from voiceio.hotkeys.evdev import NOT_NEEDED_ON_X11, evdev_optional
    pynput_ok = any(b.name == "pynput" and b.ok for b in report.hotkey_backends)
    try:
        from voiceio.config import load
        backend = load().hotkey.backend
    except Exception:
        backend = "auto"
    if not evdev_optional(report.platform.display_server, pynput_ok, backend):
        return
    for b in report.hotkey_backends:
        if b.name == "evdev" and not b.ok:
            b.optional = True
            b.reason = NOT_NEEDED_ON_X11
            b.fix_hint = ""
            b.fix_cmd = []


def _keyboard_taken() -> str:
    from voiceio.typers.macos_keys import keyboard_taken_by
    try:
        program = keyboard_taken_by()
    except Exception:  # noqa: BLE001 — no pyobjc, no answer
        return ""
    if program is None:
        return ""
    return (f"{program or 'Another program'} keeps the keyboard to itself right now, so your shortcut does "
            "nothing. In Terminal, turn off Secure Keyboard Entry in the Terminal menu; elsewhere, "
            "leave the password field.")


def _shortcut_problem() -> str:
    """Setup up to 1.34 took any shortcut on a Mac: Command+V, and names the
    service then didn't know."""
    from voiceio.config import load
    from voiceio.hotkeys import combo
    try:
        key = load().hotkey.key
    except Exception:  # noqa: BLE001 — the config has its own check
        return ""
    why = combo.problem(combo.normalize(key), mac=True)
    return f"Your shortcut is {key}. {why} Pick another: voiceio setup" if why else ""


def _unused_keyboard_access(report: HealthReport) -> str:
    """Setup up to 1.33 pinned "socket" on KDE and made no shortcut there."""
    if report.platform.desktop != "kde" or not any(b.name == "evdev" and b.ok for b in report.hotkey_backends):
        return ""
    try:
        from voiceio.config import load
        if load().hotkey.backend != "socket":
            return ""
    except Exception:  # noqa: BLE001 — the config has its own check
        return ""
    return ('voiceio can read the keyboard, but its config says not to (hotkey.backend = "socket"). '
            "If your shortcut does nothing: voiceio config set hotkey.backend auto, then "
            "voiceio service restart.")


KDE_IBUS_STEPS = ("System Settings → Keyboard → Virtual Keyboard → choose IBus Wayland → Apply, "
                  "then log out and in.")


def _bubble_problem(p: plat.Platform) -> str:
    """Why the recording bubble, turned on by hand on Linux, doesn't show."""
    if not p.is_linux:
        return ""
    try:
        from voiceio.config import load
        if not load().bubble.enabled:
            return ""
    except Exception:  # noqa: BLE001 — the config has its own check
        return ""
    if p.is_gnome or not p.is_wayland:
        return ("The recording bubble is on, but this desktop can't show it: it needs "
                "Wayland with layer-shell (KDE, sway, Hyprland; not GNOME or X11).")
    from voiceio.bubble._panel_gtk import PROBE
    if plat.find_system_python(PROBE):
        return ""
    packages = plat.pkg_install("python3-gi", "python3-gi-cairo", "gtk4-layer-shell")
    return ("The recording bubble is on, but something it needs is missing. "
            f"Install: {packages}, then run 'voiceio service restart'.")


def kde_lacks_ibus(p: plat.Platform, kwinrc: Path | None = None) -> bool:
    """KWin on Wayland only hands text to the input method picked under
    Virtual Keyboard; without IBus there, voiceio can only paste."""
    if not (p.desktop == "kde" and p.display_server == "wayland"):
        return False
    import configparser
    rc = configparser.ConfigParser(interpolation=None, strict=False)
    try:    # the distribution's, then the user's
        rc.read(kwinrc or [
            *(Path(d) / "kwinrc" for d in reversed((os.environ.get("XDG_CONFIG_DIRS") or "/etc/xdg").split(":"))),
            Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "kwinrc"])
    except configparser.Error:
        return False
    # KWin writes it as "InputMethod[$e]" (a KConfig flag), so match the prefix.
    section = rc["Wayland"] if rc.has_section("Wayland") else {}
    return not any(k.startswith("inputmethod") and "ibus" in v.lower() for k, v in section.items())


def _kde_input_method_warning(p: plat.Platform, kwinrc: Path | None = None, *, can_type: bool = False) -> str:
    if not kde_lacks_ibus(p, kwinrc):
        return ""
    if can_type and p.input_method == "fcitx":     # fcitx5 has the preview too
        return ""
    lost = "there's no live preview" if can_type else "voiceio can't type into apps"
    return f"KDE isn't using IBus as its Wayland input method, so {lost}. {KDE_IBUS_STEPS}"


def _gpu_libs_warning() -> str:
    """Why Whisper can't use the GPU it sees, when that's a missing CUDA
    library (a torch for another CUDA major, pulled in by the train extra,
    is the usual way). The daemon then decodes on CPU instead."""
    return _whisper_gpu()[1]


def _whisper_gpu() -> tuple[str, str]:
    """(device Whisper decodes on, warning). The device is "cuda" or
    "cpu (why)", and "" for a non-Whisper model; a CPU fallback with a
    warning points at it rather than repeating it."""
    try:
        from voiceio.config import load
        cfg = load().model
        from voiceio.core.decoders.catalog import is_whisper
        if not is_whisper(cfg.name):
            return "", ""
        if cfg.device not in ("auto", "cuda"):
            return f"cpu (model.device = {cfg.device})", ""
    except Exception:  # noqa: BLE001
        return "", ""
    missing = plat.missing_cuda_libs()
    if missing is None:
        problem = plat.cuda_device_problem()
        return ("cpu (see warnings)" if problem else "cpu (no CUDA device)"), problem
    if not missing:
        return "cuda", ""
    return "cpu (see warnings)", (
        f"A GPU is present but {', '.join(missing)} can't be loaded, so Whisper "
        f"decodes on CPU. {plat.cuda_libs_hint(missing)}. Or set "
        "model.device = \"cpu\" in config.toml to stay on CPU.")


def _check_features() -> FeatureGroups:
    """Check which features are active based on config and files."""
    groups = FeatureGroups()
    try:
        from voiceio.config import load, CORRECTIONS_PATH, HISTORY_PATH
        cfg = load()

        # ── Processing toggles ──
        groups.processing["Voice commands"] = "on" if cfg.commands.enabled else "off"
        groups.processing["Smart punctuation"] = "on" if cfg.output.punctuation_cleanup else "off"
        groups.processing["Number conversion"] = "on" if cfg.output.number_conversion else "off"
        groups.processing["Silero VAD"] = cfg.audio.vad_backend
        from voiceio.quiet_audio import describe
        quiet = describe(cfg.audio.pause_media, cfg.audio.duck_volume)
        if quiet:
            groups.processing["Quiet while recording"] = quiet
        from voiceio.idle_audio import describe as describe_idle
        groups.processing["Audio when idle"] = describe_idle(
            cfg.audio.keep_warm, cfg.audio.warm_minutes)

        # LLM
        if cfg.llm.enabled:
            from voiceio.llm import LLMProcessor, OllamaStatus, diagnose_ollama
            status, _ = diagnose_ollama(cfg.llm)
            mode_desc = LLMProcessor(cfg.llm).describe_mode()
            if status == OllamaStatus.OK:
                groups.processing["LLM cleanup"] = f"on ({cfg.llm.model or 'auto'} via Ollama, mode={mode_desc})"
            elif status == OllamaStatus.NOT_INSTALLED:
                groups.processing["LLM cleanup"] = "enabled but Ollama not installed (ollama.com)"
            elif status == OllamaStatus.NOT_RUNNING:
                groups.processing["LLM cleanup"] = "enabled but Ollama not running (ollama serve)"
            elif status == OllamaStatus.MODEL_NOT_FOUND:
                model = cfg.llm.model or "any"
                groups.processing["LLM cleanup"] = f"enabled but model '{model}' not found (ollama pull {cfg.llm.model})"
        else:
            groups.processing["LLM cleanup"] = "off (enable in config or re-run 'voiceio setup')"

        groups.processing["Text-to-speech"] = _tts_status(cfg.tts)

        # ── Accuracy (learning stack) ──

        # History
        if HISTORY_PATH.exists():
            try:
                raw_lines = HISTORY_PATH.read_text(encoding="utf-8").splitlines()
                lines = [ln for ln in raw_lines if ln.strip()]
                if lines:
                    groups.accuracy["History"] = f"{len(lines)} entries"
                else:
                    groups.accuracy["History"] = "empty"
            except OSError:
                groups.accuracy["History"] = "active"
        else:
            groups.accuracy["History"] = "no file yet (starts on first dictation)"

        # Corrections dictionary
        if CORRECTIONS_PATH.exists():
            import json
            try:
                raw = json.loads(CORRECTIONS_PATH.read_text(encoding="utf-8"))
                n = len(raw) if isinstance(raw, dict) else 0
                groups.accuracy["Corrections"] = f"{n} rule(s)" if n else "file exists, empty"
            except (json.JSONDecodeError, OSError):
                groups.accuracy["Corrections"] = "file exists, unreadable"
        else:
            groups.accuracy["Corrections"] = "none"

        # Flagged words
        from voiceio.config import FLAGGED_PATH
        if FLAGGED_PATH.exists():
            try:
                raw = FLAGGED_PATH.read_text(encoding="utf-8").splitlines()
                flines = [w.strip() for w in raw if w.strip()]
                if flines:
                    groups.accuracy["Flagged words"] = f"{len(flines)} word(s)"
            except OSError:
                pass

        # Vocabulary
        if cfg.model.vocabulary_file:
            groups.accuracy["Vocabulary"] = cfg.model.vocabulary_file
        else:
            from voiceio.config import CONFIG_DIR
            default = CONFIG_DIR / "vocabulary.txt"
            if default.exists():
                groups.accuracy["Vocabulary"] = str(default)
            else:
                groups.accuracy["Vocabulary"] = "none"

        if cfg.model.screen_vocabulary:
            from voiceio.context_terms import describe as describe_screen
            groups.accuracy["Screen vocabulary"] = f"on ({describe_screen()})"
        else:
            groups.accuracy["Screen vocabulary"] = "off"

        groups.accuracy.update(_decoder_status(cfg))
        groups.accuracy.update(_learning_status(cfg))

        if cfg.postcorrect.enabled:
            from voiceio.llm_api import _is_local
            from voiceio.postcorrect import PostCorrector
            model = cfg.postcorrect.model or cfg.cloud.model
            corrector = PostCorrector(cfg)
            mode_desc = corrector.describe_mode()
            label = "Local postcorrect" if _is_local(cfg.cloud.base_url) else "Cloud postcorrect"
            groups.accuracy[label] = (
                f"on ({model}, mode={mode_desc}), adds up to {cfg.postcorrect.timeout_secs:g}s"
                if corrector.is_available() else
                "enabled but no API key for [cloud].base_url: put it in [cloud].api_key"
            )
    except Exception:
        pass
    return groups


TTS_INSTALL_HINT = "pip install 'python-voiceio[tts]' or install espeak-ng"


def _tts_status(tts_cfg) -> str:
    """Doctor's Text-to-speech line.

    `enabled = true` with `engine = "auto"` (the default) means "read aloud
    when an engine is installed", so no engine there is a quiet "off", not a
    warning: the user never asked for a particular engine. Naming an engine
    that is missing is a real misconfiguration and still warns.
    """
    if not tts_cfg.enabled:
        return "off"
    from voiceio.tts import probe_all as tts_probe_all
    results = tts_probe_all(tts_cfg)
    active = next((name for name, probe in results if probe.ok), None)
    if active:
        return f"on ({active})"
    if tts_cfg.engine == "auto":
        return f"off (no engine installed: {TTS_INSTALL_HINT})"
    reason = next((probe.reason for _, probe in results if probe.reason), "")
    return f"enabled but {tts_cfg.engine} unavailable" + (f" ({reason})" if reason else "")


def _decoder_status(cfg) -> dict[str, str]:
    """For a sherpa-onnx model: whether it can be biased, and why not. For
    Whisper: whether Parakeet would do better here."""
    from voiceio.core.decoders.catalog import (
        PARAKEET_ULTRA,
        PARAKEET_V3,
        WHISPER_DEFAULT,
        default_model,
        runtime_of,
    )
    from voiceio.core.decoders.fetch import SHERPA_REQUIREMENT
    from voiceio.core.decoders.sherpa import features
    f = features()
    fix = f"pip install -U '{SHERPA_REQUIREMENT}'"
    rt = runtime_of(cfg.model.name)
    if rt == "sherpa-onnx":
        if not f.installed:
            return {"Decoder": f"sherpa-onnx not installed — fix: {fix}"}
        from voiceio.core.decoders.catalog import is_sherpa_cohere
        if is_sherpa_cohere(cfg.model.name):
            from voiceio.core.decoders.sherpa import COHERE_REQUIREMENT
            if not f.cohere_v2:
                return {"Decoder": "this sherpa-onnx can't run Cohere Transcribe 2.0 — fix: "
                                   f"pip install -U '{COHERE_REQUIREMENT}'"}
            return {"Decoder": "Cohere Transcribe 2.0 on sherpa-onnx (clean mode, "
                               "NO vocabulary biasing)"}
        if not f.length_reward:
            return {"Decoder": "greedy, NO vocabulary biasing: this sherpa-onnx lacks the "
                               f"NeMo TDT beam-search fix — fix: {fix}"}
        how = "pre-tokenized" if f.pretokenized_hotwords else \
            f"sherpa-tokenized, misses many names — fix: {fix}"
        better = ""
        if cfg.model.name == PARAKEET_V3 and cfg.model.language != "en":
            better = (f"; {PARAKEET_ULTRA} makes fewer mistakes in most languages: "
                      f"voiceio models use {PARAKEET_ULTRA}")
        return {"Decoder": f"beam search, every proper noun as a hotword ({how}){better}"}
    if rt == "cohere":
        from voiceio.core.decoders.cohere import features as cohere_features
        cf = cohere_features()
        if not cf.usable:
            return {"Decoder": "Cohere Transcribe needs PyTorch + transformers with Cohere ASR v2"}
        return {"Decoder": "Cohere Transcribe 2.0 (clean mode, proper-noun trie hotwords)"}
    if rt == "faster-whisper" and f.length_reward and (best := default_model(cfg.model.language)) != WHISPER_DEFAULT:
        return {"Decoder": f"Whisper; {best} would put your text down several times "
                           f"sooner: voiceio models use {best}"}
    return {}


def _learning_status(cfg) -> dict[str, str]:
    """Whether voiceio is learning your voice: the model in use, whether
    recordings are kept to learn from, and whether it retrains nightly."""
    from pathlib import Path

    from voiceio import config, service
    from voiceio.learn.store import learn_dir
    out: dict[str, str] = {}
    models = learn_dir() / "models"
    name = cfg.model.name
    from voiceio.core.decoders.catalog import (
        COHERE_NANO,
        is_cohere,
        is_parakeet,
        is_sherpa_cohere,
        is_whisper,
        training_base,
    )
    raw_path = Path(name.removeprefix("sherpa:").removeprefix("cohere:")).expanduser()
    if models in raw_path.parents:
        out["Voice model"] = f"fine-tuned on you ({raw_path.parent.name})"
    elif is_cohere(name):
        if cfg.data.retain_audio:
            out["Voice model"] = (f"stock ({name}) — fine-tune with "
                                  f"`voiceio learn train --base {name}`")
        else:
            out["Voice model"] = f"stock ({name})"
    elif is_sherpa_cohere(name):
        out["Voice model"] = (f"stock ({name}) — `voiceio learn` fine-tunes the PyTorch "
                              f"{COHERE_NANO}, Parakeet or Whisper, not this export")
    elif is_parakeet(name):
        if cfg.data.retain_audio:
            out["Voice model"] = (f"stock ({name}) — fine-tune on a GPU with "
                                  f"`voiceio learn train --base {training_base(name)} --remote`")
        else:
            out["Voice model"] = f"stock ({name})"
    elif not is_whisper(name):
        out["Voice model"] = (f"{name} — `voiceio learn` fine-tunes Cohere Transcribe, Parakeet, "
                              "or Whisper, so its models aren't used while this is the decoder")
    else:
        out["Voice model"] = f"stock ({name})"
    if cfg.data.retain_audio:
        n = sum(1 for _ in config.RECORDINGS_DIR.glob("*.wav")) \
            if config.RECORDINGS_DIR.exists() else 0
        out["Recordings"] = f"on ({n} kept to learn from)"
    else:
        out["Recordings"] = "off (nothing to learn from)"
    out["Scheduled learning"] = service.learn_schedule_summary()
    return out


def _check_ibus() -> IBusStatus:
    """Run detailed IBus health checks."""
    from pathlib import Path
    from voiceio.ibus.install import component_installed, daemon_running, gnome_source_configured
    from voiceio.platform import detect

    status = IBusStatus()
    status.component_installed = component_installed()
    status.daemon_running = daemon_running()
    # Ping, not exists(): an engine can hold a socket file yet be deaf.
    from voiceio.ibus import ping_engine
    status.socket_reachable = ping_engine(timeout=1.0)
    if not status.socket_reachable:
        from voiceio.config import PID_PATH
        from voiceio.pidlock import daemon_alive
        status.voiceio_running = daemon_alive(PID_PATH)

    if detect().is_gnome:
        status.gnome_source_configured = gnome_source_configured()

    # Check env persistence
    env_file = Path.home() / ".config" / "environment.d" / "voiceio.conf"
    status.env_persisted = env_file.exists()

    return status


# ── ANSI colors (shared with the setup wizard) ───────────────────────────────

from voiceio.ui import BOLD, CYAN, DIM, GREEN, RED, RESET, YELLOW  # noqa: E402


def _icon(ok: bool, warn: bool = False) -> str:
    if ok:
        return f"{GREEN}✓{RESET}"
    if warn:
        return f"{YELLOW}⚠{RESET}"
    return f"{RED}✗{RESET}"


def _section(title: str) -> str:
    return f"\n{BOLD}{title}{RESET}\n{DIM}{'─' * 40}{RESET}"


def _check_line(label: str, ok: bool, detail: str = "",
                warn: bool = False) -> str:
    icon = _icon(ok, warn=warn)
    extra = f"  {DIM}{detail}{RESET}" if detail else ""
    return f"  {icon} {label}{extra}"


def _backend_line(b: BackendStatus, active: bool = False) -> list[str]:
    lines = []
    tag = f"  {CYAN}◀ active{RESET}" if active else ""
    if b.optional and not b.ok:
        lines.append(f"  {DIM}○{RESET} {b.name}  {DIM}{b.reason}{RESET}")
        return lines
    detail = ""
    if not b.ok:
        detail = b.reason
    lines.append(_check_line(f"{b.name}{tag}", b.ok, detail))
    if b.fix_hint and not b.ok:
        lines.append(f"    {DIM}→ {b.fix_hint}{RESET}")
    return lines


def _feature_line(name: str, status: str) -> str:
    """Format a feature line with colored status indicator."""
    s = status.lower()
    if s.startswith("on") or s.startswith("active") or s.startswith("silero"):
        icon = f"{GREEN}✓{RESET}"
    elif s.startswith("off") or s.startswith("none") or s.startswith("no ") \
            or s.startswith("empty"):
        icon = f"{DIM}○{RESET}"
    elif "not " in s or "error" in s:
        icon = f"{RED}✗{RESET}"
    elif "enabled but" in s:
        icon = f"{YELLOW}⚠{RESET}"
    else:
        icon = f"{GREEN}✓{RESET}"
    return f"  {icon} {BOLD}{name}{RESET}  {DIM}{status}{RESET}"


def _accuracy_tips(accuracy: dict[str, str]) -> list[str]:
    """Generate actionable tips based on accuracy feature status."""
    tips = []
    hist = accuracy.get("History", "")
    corr = accuracy.get("Corrections", "")
    vocab = accuracy.get("Vocabulary", "")

    if corr == "none" and "entries" in hist:
        tips.append("voiceio vocab suggest  — unusual words from your history")
    elif corr == "none":
        tips.append("voiceio corrections add WRONG RIGHT  — fix a word that keeps being misheard")
    if vocab == "none":
        tips.append("Add names/jargon to ~/.config/voiceio/vocabulary.txt")
    if accuracy.get("Recordings", "").startswith("off"):
        tips.append("voiceio config set data.retain_audio true  — keep recordings, to test models on your own voice")
    return tips


def _macos_app_lines(st: LauncherStatus) -> list[str]:
    """voiceio.app's permissions: the service has these, not the terminal's."""
    from voiceio.macos_launcher import STALE_GRANT_HINT, grant_steps
    lines = [_section("macOS permissions (voiceio.app, used by the service)")]
    if st.problem:
        lines.append(_check_line("voiceio.app", False, st.problem))
        if st.rebuild:
            lines.append(f"    {DIM}→ voiceio service install{RESET}")
        return lines
    for p in st.permissions:
        if p.granted is None:
            lines.append(_check_line(p.name, False, "not asked yet", warn=True))
        else:
            lines.append(_check_line(p.name, p.granted, "" if p.granted else "not granted"))
        if not p.granted:
            lines += [f"    {DIM}→ {step}{RESET}" for step in grant_steps(p)]
    if st.missing:
        lines.append(f"  {DIM}{STALE_GRANT_HINT}{RESET}")
    return lines


def format_report(report: HealthReport) -> str:
    """Format a health report as a human-readable string."""
    from voiceio.setup.ui import LOGO_DOCTOR

    lines = [LOGO_DOCTOR]

    # Platform header
    p = report.platform
    lines.append(
        f"  {BOLD}Platform{RESET}  "
        f"{p.os} / {p.display_server} / {p.desktop}"
    )

    active_hotkey, active_typer = report.active_hotkey, report.active_typer

    # Hotkey backends
    lines.append(_section("Hotkey backends"))
    for b in report.hotkey_backends:
        lines.extend(_backend_line(b, active=(b.name == active_hotkey)))

    # Typer backends
    lines.append(_section("Typer backends"))
    for b in report.typer_backends:
        lines.extend(_backend_line(b, active=(b.name == active_typer)))

    # System checks
    lines.append(_section("System"))
    lines.append(_check_line("Audio input", report.audio_ok,
                             report.audio_reason if not report.audio_ok else ""))
    lines.append(_check_line("CLI in PATH", report.cli_in_path,
                             "run 'voiceio doctor --fix'" if not report.cli_in_path else ""))
    lines.append(_check_line("Tray icon", report.tray_ok,
                             report.tray_reason if not report.tray_ok else "",
                             warn=not report.tray_ok))
    if report.tray_ok and report.tray_fix_hint:  # works, but degraded
        lines[-1] += f"  {DIM}{report.tray_reason}{RESET}"
    if report.tray_fix_hint:
        lines.append(f"    {DIM}→ {report.tray_fix_hint}{RESET}")
    if report.whisper_device:
        fallback = "warnings" in report.whisper_device  # a GPU it can't use
        lines.append(_check_line("Whisper decodes on", not fallback,
                                 report.whisper_device, warn=fallback))

    if report.macos_app is not None:
        lines += _macos_app_lines(report.macos_app)

    # IBus pipeline
    if report.ibus_checks is not None:
        ibus = report.ibus_checks
        lines.append(_section("IBus pipeline"))
        for label, ok, hint in [
            ("Component installed", ibus.component_installed, "voiceio setup"),
            ("Daemon running", ibus.daemon_running, "ibus-daemon -drxR"),
            ("Engine answers", ibus.socket_reachable,
             "voiceio service restart (or start voiceio)"),
            ("GNOME input source", ibus.gnome_source_configured, "voiceio setup"),
            ("Env persisted (reboot-safe)", ibus.env_persisted, "voiceio setup"),
        ]:
            if ok is None:
                continue        # no GNOME, no GNOME input source
            if label == "Engine answers" and not ok and not ibus.voiceio_running:
                lines.append(f"  {DIM}–{RESET} {label}  "
                             f"{DIM}starts with voiceio, which isn't running{RESET}")
                continue
            lines.append(_check_line(label, ok, hint if not ok else "",
                                     warn=not ok))

    # Processing features
    if report.features.processing:
        lines.append(_section("Processing"))
        for name, status in report.features.processing.items():
            lines.append(_feature_line(name, status))

    # Accuracy / learning stack
    if report.features.accuracy:
        lines.append(_section("Accuracy"))
        lines.append(f"  {DIM}What voiceio knows about your words, and whether it keeps learning.{RESET}")
        for name, status in report.features.accuracy.items():
            lines.append(_feature_line(name, status))
        # Show actionable tips at the bottom
        tips = _accuracy_tips(report.features.accuracy)
        for tip in tips:
            lines.append(f"  {DIM}→ {tip}{RESET}")

    # Warnings
    if report.warnings:
        lines.append(_section("Warnings"))
        for w in report.warnings:
            lines.append(f"  {YELLOW}⚠{RESET} {w}")

    return "\n".join(lines)


# ── Usage checks: how it is actually performing, from the user's own data ──

def _latency_hint(cfg) -> str:
    """Only suggest settings that differ from what is already in effect."""
    hints = []
    if cfg.model.decode_lanes < 2:
        hints.append("voiceio config set model.decode_lanes 2")
    if cfg.output.streaming_freeze_secs > 8:
        hints.append("voiceio config set output.streaming_freeze_secs 8")
    if cfg.postcorrect.enabled:
        hints.append("voiceio config set postcorrect.enabled false")
    return "  ·  ".join(hints)


def usage_findings(cfg=None) -> list[tuple[bool, str, str]]:
    """(ok, finding, hint) from history/traces/logs. Cheap: reads local files.

    These catch what the probes can't: everything can be "installed" while
    stopping a dictation takes 20s or the worker crashes daily.
    """
    import json
    import statistics
    import time

    from voiceio import config
    out: list[tuple[bool, str, str]] = []

    from voiceio import __version__
    waits: list[tuple[float, str | None]] = []
    if config.HISTORY_PATH.exists():
        for line in config.HISTORY_PATH.read_text(encoding="utf-8").splitlines()[-400:]:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            lat = row.get("latency") or {}
            if "finalize_total" in lat:
                waits.append((lat["finalize_total"], row.get("v")))
    # Judge this release on its own dictations once there are enough of them.
    current = [w for w, v in waits if v == __version__]
    if len(current) >= 10:
        sample, scope = current, f"last {len(current)} on {__version__}"
    else:
        sample, scope = [w for w, _ in waits], f"last {len(waits)} dictations"
        if waits and not current:
            scope += f", all before {__version__}"
    if len(sample) >= 10:
        p50 = statistics.median(sample)
        p90 = statistics.quantiles(sample, n=10, method="inclusive")[-1]
        out.append((p90 <= 10, f"stop→text: median {p50:.1f}s, p90 {p90:.1f}s ({scope})",
                    _latency_hint(cfg or config.load())))

    # Rotated logs are voiceio.log.N with N=1 the newest: read oldest first so
    # each line is attributed to the release whose startup preceded it.
    log_files = sorted(config.LOG_DIR.glob("voiceio.log*"), reverse=True) \
        if config.LOG_DIR.exists() else []
    cutoff = time.strftime("%Y-%m-%d", time.localtime(time.time() - 7 * 86400))
    startup = f"=== voiceio v{__version__} startup ==="
    # [older releases, this release]; a hang's kill also logs "Worker died",
    # so a death right after a timeout is the same incident.
    hangs, crashes = [0, 0], [0, 0]
    current = killed = False
    for path in log_files:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            if "startup ===" in line:
                current = startup in line
            if line[:10] < cutoff:        # log lines start with an ISO date
                continue
            if "Transcription timed out" in line:
                hangs[current] += 1
                killed = True
            elif "Worker died" in line:
                crashes[current] += not killed
                killed = False
    if log_files:
        older = hangs[0] + crashes[0]
        note = f" ({older} more before {__version__})" if older else ""
        out.append((hangs[1] + crashes[1] < 5,
                    f"decoder: {hangs[1]} hangs, {crashes[1]} crashes in the last 7 days "
                    f"on {__version__}{note}",
                    f"stack dumps of hung decodes: {config.LOG_DIR / 'worker.log'}"))

    try:
        from voiceio import logscrub
        if finding := logscrub.doctor_finding():
            out.append(finding)
    except Exception:  # noqa: BLE001 — a diagnostic must not crash doctor
        pass

    try:
        from voiceio.core.bias import BiasProvider
        from voiceio.core.decoders import BiasMode, capabilities_of
        from voiceio.vocabulary import VocabularyLoader
        model = (cfg or config.load()).model
        loader = VocabularyLoader(model)
        total = len(loader.get_all())
        if total:
            caps = capabilities_of(model)
            biasing = len(BiasProvider(loader).vocabulary_hotwords(caps))
            how = (" (every proper noun, no cap)" if caps.bias & BiasMode.UNBOUNDED
                   else "" if caps.bias & BiasMode.HOTWORDS
                   else " (this decoder takes no hotwords)")
            out.append((True, f"vocabulary: {biasing} of {total} terms bias the decoder{how}",
                        "see which: voiceio vocab show"))
    except Exception:  # noqa: BLE001 — a diagnostic must not crash doctor
        pass

    try:
        from voiceio.corrections import CorrectionDict, risky_rules
        risky = len(risky_rules(CorrectionDict().list_all()))
        if risky:
            out.append((False, f"corrections: {risky} rule(s) may rewrite the wrong words",
                        "review them: voiceio corrections audit"))
    except Exception:  # noqa: BLE001
        pass

    try:
        finding = mic_level_finding()
        if finding is not None:
            out.append(finding)
    except Exception:  # noqa: BLE001
        pass

    try:
        from voiceio.learn.clean import clean
        junk = sum(r.removed for r in clean(apply=False))
        if junk:
            out.append((False, f"{junk} test-fixture rows in your history/traces",
                        "voiceio learn clean --apply"))
    except Exception:  # noqa: BLE001
        pass
    return out


def mic_level_finding(run=None, recordings_dir: Path | None = None) -> tuple[bool, str, str] | None:
    """Read-only doctor check for default mic volume and latest recording level."""
    from voiceio import mic_gain

    vol = mic_gain.current_volume(run=run)
    latest = mic_gain.latest_recording_level(recordings_dir=recordings_dir)
    if vol is None and latest is None:
        return None
    parts: list[str] = []
    ok = True
    clipped = False
    if vol is not None:
        if vol > 1.0:
            ok = False
            parts.append(f"{vol:.0%} (software boost clips audio)")
        else:
            parts.append(f"{vol:.0%}")
    if latest is not None:
        peak, clip_ratio = latest
        if clip_ratio >= mic_gain.CLIP_RATIO:
            ok = False
            clipped = True
            parts.append(f"last recording clipped ({clip_ratio * 100:.1f}%, peak {peak:.2f})")
        else:
            parts.append(f"last recording peak {peak:.2f}, clip {clip_ratio * 100:.1f}%")
    hint = ""
    if not ok:
        if vol is not None and vol > 1.0 and not clipped:
            hint = f"lower input gain (e.g. wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 0.70); {mic_gain.PIPEWIRE_BLOCK_AGC_HINT}"
        else:
            hint = mic_gain.PIPEWIRE_BLOCK_AGC_HINT
    return (ok, f"mic input: {', '.join(parts)}", hint)


def format_usage(findings: list[tuple[bool, str, str]]) -> str:
    if not findings:
        return ""
    lines = [f"\n{BOLD}Usage{RESET}"]
    for ok, finding, hint in findings:
        mark = f"{GREEN}✓{RESET}" if ok else f"{YELLOW}!{RESET}"
        lines.append(f"  {mark} {finding}")
        if not ok and hint:
            lines.append(f"      {DIM}{hint}{RESET}")
    return "\n".join(lines)
