"""Non-interactive setup for agents and scripts: answers dict in, exit code out."""
from __future__ import annotations

import os
import subprocess

from voiceio.config import CONFIG_PATH
from voiceio.core.decoders.catalog import default_model
from voiceio.hotkeys import combo
from voiceio.setup import system
from voiceio.setup.configfile import _load_raw_config, _record_cloud_consent, _write_config
from voiceio.setup.hotkey import _setup_gnome_shortcut
from voiceio.setup.languages import normalize_language
from voiceio.setup.speech import (
    _download_model, default_choice, model_choices, model_problem, release_cached_model,
    selftest_engine,
)
from voiceio.setup.steps import _on_fcitx
from voiceio.setup.system import _check_system, has_typing_tool


# ── Non-interactive setup (agents & scripts) ─────────────────────────────

_ALLOWED_ANSWER_KEYS = {
    "model", "language", "hotkey", "backend", "streaming",
    "tts_enabled", "tts_engine", "tts_speed",
    "llm_enabled", "llm_model",
    "cloud_api_key", "cloud_base_url", "cloud_model", "postcorrect_enabled",
    "sound_enabled", "notify_clipboard", "commands_enabled",
    "punctuation_cleanup", "number_conversion", "voice_input_prefix",
    "tray_enabled", "install_service", "download_model", "install_system_deps",
    "retain_audio",
}

_YES_NO = {
    "streaming", "tts_enabled", "llm_enabled", "sound_enabled", "notify_clipboard",
    "commands_enabled", "punctuation_cleanup", "number_conversion", "tray_enabled",
    "install_service", "download_model", "install_system_deps", "retain_audio",
    "postcorrect_enabled",
}


# Where the config keeps each answer that _write_config writes every time.
_IN_CONFIG = {
    "model": ("model", "name"), "language": ("model", "language"),
    "hotkey": ("hotkey", "key"), "backend": ("hotkey", "backend"),
    "streaming": ("output", "streaming"), "method": ("output", "method"),
    "punctuation_cleanup": ("output", "punctuation_cleanup"),
    "number_conversion": ("output", "number_conversion"),
    "voice_input_prefix": ("output", "voice_input_prefix"),
    "commands_enabled": ("commands", "enabled"),
    "sound_enabled": ("feedback", "sound_enabled"),
    "notify_clipboard": ("feedback", "notify_clipboard"),
    "tray_enabled": ("tray", "enabled"),
    "llm_enabled": ("llm", "enabled"), "llm_model": ("llm", "model"),
    "tts_enabled": ("tts", "enabled"), "tts_engine": ("tts", "engine"),
    "tts_speed": ("tts", "speed"),
}


def _configured() -> tuple[dict, set]:
    """What config.toml says already, as answers. Setup leaves alone what it
    isn't told about: an agent that had set a model saw it replaced. A value
    of the wrong kind counts as not set, and so does "auto" (but as a language
    it means: find out which one is spoken). Also: which ones say "auto"."""
    from voiceio.config import _migrate_v1
    raw = _migrate_v1(_load_raw_config())
    found, automatic = {}, set()
    for key, (section, name) in _IN_CONFIG.items():
        table = raw.get(section)
        value = table.get(name) if isinstance(table, dict) else None
        kind = (bool if key in _YES_NO else (int, float) if key == "tts_speed"
                else (str, int) if key == "hotkey" else str)        # `key = 1`
        if isinstance(value, bool) and kind is not bool:
            continue
        if value == "auto" and key != "language":
            automatic.add(key)
        elif isinstance(value, kind) and value != "":
            found[key] = value
    return found, automatic


def _whose_key(key: str, url: str) -> str:
    """Why a cloud key can't be used with this address ("": none given), or ""."""
    from urllib.parse import urlsplit

    from voiceio.llm_api import detect_provider, says_whose
    home = detect_provider(key)[0]
    if not url:
        return "" if says_whose(key) else "whose key is this? Give cloud_base_url too"
    known = ("sk-or-", "sk-ant-", "sk-proj-", "aiapi_")
    if not key.startswith(known):
        return ""       # many companies' keys start with "sk-"
    others = {urlsplit(detect_provider(k)[0]).hostname for k in known}
    given = urlsplit(url).hostname
    return (f"this key belongs to {urlsplit(home).hostname}, not {given}"
            if given in others and given != urlsplit(home).hostname else "")


def _progress(step: str, **fields) -> None:
    """Emit one machine-readable progress line to stdout."""
    parts = " ".join(f"{k}={v}" for k, v in fields.items())
    line = f"[voiceio-setup] step={step}"
    if parts:
        line += " " + parts
    print(line, flush=True)


def _fail(step: str, reason: str, code: int) -> int:
    _progress(step, status="error", reason=repr(reason))
    return code


def run_setup_noninteractive(answers: dict | None = None, *, install_deps: bool = False) -> int:
    """Non-interactive setup for agents/scripts. Returns a process exit code.

    Accepts ``answers`` (any subset of _ALLOWED_ANSWER_KEYS); for the rest, what
    config.toml says already stays, else the recommended default is used. Emits machine-readable ``[voiceio-setup]``
    progress lines and never reads stdin. Exit code 0 = success; non-zero with a
    printed reason otherwise.
    """
    answers = dict(answers or {})
    # Pre-1.0 name of the cloud endpoint answers.
    for key in [k for k in answers if k.startswith("autocorrect_")]:
        answers.setdefault("cloud_" + key.removeprefix("autocorrect_"), answers.pop(key))

    # ── Validate at the boundary ────────────────────────────────────────
    unknown = set(answers) - _ALLOWED_ANSWER_KEYS
    if unknown:
        return _fail("validate", f"unknown answer keys: {sorted(unknown)}", 2)
    # "false" in quotes is true to Python, and would keep recordings, say.
    for key in sorted(_YES_NO & set(answers)):
        if not isinstance(answers[key], bool):
            return _fail("validate", f"{key} must be true or false without quotes, "
                         f"not {answers[key]!r}", 2)
    cloud_key = str(answers.get("cloud_api_key") or "").strip()
    if cloud_key and (problem := _whose_key(cloud_key, str(answers.get("cloud_base_url") or ""))):
        return _fail("validate", problem, 2)
    kept, automatic = _configured()
    asked, answers = answers, kept | answers
    automatic -= set(asked)
    if "language" not in asked and normalize_language(str(answers.get("language", "en"))) is None:
        del answers["language"]         # the file's, by hand: not this run's mistake
    answered = str(answers.get("language", "en")).strip() or "en"
    language = normalize_language(answered)
    if language is None:
        return _fail("validate", f"invalid language '{answered}'; use a Whisper language "
                     "code (en, pl, sv, ...), its English name, or auto", 2)
    choices = model_choices(language)
    valid_models = {m[0] for m in choices}
    default = choices[default_choice(choices)][0]
    model = str(answers.get("model", default))
    if model not in valid_models and (problem := model_problem(model, language)):
        if "model" in asked:
            return _fail("validate", f"invalid model '{model}': {problem}. Choose from "
                         f"{sorted(valid_models)}, or name any other Whisper model, a Hugging "
                         "Face id or a folder", 2)
        _progress("model", name=model, status="replaced", reason=repr(problem), by=default)
        model = default
    if "hotkey" not in asked and combo.problem(combo.normalize(str(answers.get("hotkey", "")))):
        answers.pop("hotkey", None)
    hotkey = combo.normalize(str(answers.get("hotkey", "ctrl+alt+v")).strip())
    if not hotkey:
        return _fail("validate", "hotkey must not be empty", 2)
    if why := combo.problem(hotkey):
        return _fail("validate", f"invalid hotkey '{hotkey}'. {why}", 2)

    from voiceio.install_env import UV_TOOL_INSTALL, running_ephemeral
    if running_ephemeral():
        # The service and IBus launcher would point into uv's cache.
        return _fail("install", "running from a temporary uvx environment that uv may "
                     f"delete; install it with: {UV_TOOL_INSTALL} (or pipx), "
                     "then run voiceio setup again", 3)

    _progress("start", mode="noninteractive", model=model, language=language, hotkey=hotkey)

    from voiceio import platform as plat

    # ── Preflight ───────────────────────────────────────────────────────
    missing = plat.check_system_deps()
    if missing:
        cmd = plat.system_deps_install_cmd(missing)
        _progress("preflight", status="missing", deps=",".join(missing), cmd=repr(cmd))
        if install_deps or answers.get("install_system_deps"):
            argv = plat.privileged_argv(cmd.split())
            if argv is None:
                if not plat.has_privilege_tool():
                    return _fail("preflight", "no sudo, doas or pkexec: run this as root "
                                 f"(e.g. with su), then re-run setup: "
                                 f"{plat.as_root_command(cmd.split())}", 4)
                return _fail("preflight", "no terminal for sudo to ask a password and no "
                             f"pkexec: run it yourself, then re-run setup: {cmd}", 4)
            _progress("preflight", status="installing", cmd=repr(" ".join(argv)))
            try:
                rc = subprocess.run(argv, timeout=600).returncode
            except (FileNotFoundError, subprocess.TimeoutExpired) as e:
                return _fail("preflight", f"installer failed: {e}", 4)
            if rc != 0:
                return _fail("preflight", f"installer exit {rc}", 4)
            missing = plat.check_system_deps()
    if not missing:
        _progress("preflight", status="ok")

    # ── System capability gate ──────────────────────────────────────────
    # Failures here don't abort immediately: setup still writes a valid config
    # (so a later fix — plugging in a mic, installing IBus — needs no re-setup)
    # and then exits with the documented code. Heavy/irreversible steps (model
    # download, service install) are skipped while the system is unusable.
    checks = _check_system()
    from voiceio import macos_launcher
    wants_service = answers.get("install_service", True)
    if checks["is_mac"] and wants_service and macos_launcher.lacks_tools():
        _progress("tools", status="missing", cmd=repr("xcode-select --install"),
                  reason=repr("the background service needs Apple's Command Line Tools"))
    system_error: tuple[str, int] | None = None  # (reason, exit code)
    if not checks["audio"]:
        reason = checks.get("audio_reason") or "no microphone/audio input device found"
        _progress("system", check="audio", status="missing", reason=repr(reason))
        system_error = (reason, 5)
    if checks["is_windows"] or checks["is_mac"]:
        if not checks["pynput"]:
            _progress("system", check="typer", status="missing",
                      reason=repr("no text injection backend (pip install pynput)"))
            system_error = system_error or ("no text injection backend (pip install pynput)", 6)
    else:
        if not has_typing_tool(checks):
            tool = (plat.pkg_install("xdotool") if not checks.get("ibus_in_use", True)
                    else plat.system_deps_install_cmd(["ibus"]))
            reason = f"no text injection backend; install: {tool}"
            _progress("system", check="typer", status="missing", reason=repr(reason))
            system_error = system_error or (reason, 6)

    # ── Backend selection (mirrors interactive path) ────────────────────
    backend = answers.get("backend")
    if not backend:
        if checks["is_windows"] or checks["is_mac"]:
            backend = "auto"
        elif checks["evdev_access"]:
            backend = "evdev"
        elif checks["pynput"] and checks["display"] != "wayland":
            backend = "auto"
        else:
            backend = "socket"
    _progress("backend", value=backend, display=checks["display"])

    # ── Model download ──────────────────────────────────────────────────
    if system_error is not None:
        _progress("model", name=model, status="skipped", reason="'system unusable'")
    elif answers.get("download_model", True):
        _progress("model", name=model, status="downloading")
        # Loaded once, here, in the language of the selftest's clip.
        if not _download_model(model, "en"):
            return _fail("model", f"could not download or load model '{model}'", 7)
        _progress("model", name=model, status="ready")
    else:
        _progress("model", name=model, status="ready")

    from voiceio.tray import probe_availability
    tray_ok, _, _ = probe_availability()
    if "tray_enabled" in answers:
        tray_ok = bool(answers["tray_enabled"])

    cloud_url, cloud_model = str(answers.get("cloud_base_url", "")), str(answers.get("cloud_model", ""))
    if cloud_key:
        from voiceio.llm_api import detect_provider
        _record_cloud_consent()
        # Without an address, the key's own: never one company's key to another.
        url, its_model = detect_provider(cloud_key)
        cloud_url, cloud_model = cloud_url or url, cloud_model or its_model

    # "auto" in the file stays, where it means what was just set up.
    # Without keyboard access only the socket is left; not pinned either, so that
    # access granted later (`doctor --fix`) is used.
    pin = answers.get("backend") or (backend != "socket" and "backend" not in automatic)
    model_said = "auto" if "model" in automatic and default_model(language) == model else model

    # ── Write config (merge-preserving) ─────────────────────────────────
    _write_config(
        model=model_said, language=language, hotkey=hotkey,
        method=str(answers.get("method", "auto")),
        streaming=bool(answers.get("streaming", True)),
        backend=backend if pin else "auto",
        sound_enabled=bool(answers.get("sound_enabled", True)),
        notify_clipboard=bool(answers.get("notify_clipboard", False)),
        tray_enabled=tray_ok,
        commands_enabled=bool(answers.get("commands_enabled", True)),
        punctuation_cleanup=bool(answers.get("punctuation_cleanup", True)),
        number_conversion=bool(answers.get("number_conversion", True)),
        voice_input_prefix=str(answers.get("voice_input_prefix", "")),
        llm_enabled=bool(answers.get("llm_enabled", False)),
        llm_model=str(answers.get("llm_model", "")),
        cloud_api_key=cloud_key,
        cloud_base_url=cloud_url, cloud_model=cloud_model,
        # It sends out what was dictated: a key alone doesn't turn it on.
        postcorrect_enabled=(bool(answers["postcorrect_enabled"])
                             if "postcorrect_enabled" in answers else None),
        # Keeping recordings is the user's call; an agent only sets it if told.
        retain_audio=bool(answers["retain_audio"]) if "retain_audio" in answers else None,
        tts_enabled=bool(answers.get("tts_enabled", True)),
        tts_engine=str(answers.get("tts_engine", "auto")),
        tts_speed=float(answers.get("tts_speed", 1.0)),
        quiet=True,
    )
    _progress("config", status="written", path=str(CONFIG_PATH))

    # ── First-dictation selftest (model + bundled clip; never downloads) ──
    from voiceio.selftest import after_setup
    selftest = after_setup(interactive=False, progress=_progress, build=selftest_engine)
    release_cached_model()   # the daemon loads its own copy
    downloads = bool(answers.get("download_model", True))
    # Downloads off: only a model the selftest loaded offline may be started
    # (or set to start at login); anything else would fetch it on start.
    model_ready = downloads or bool(getattr(selftest, "model_loaded", False))

    # ── IBus engine component (best-effort) ─────────────────────────────
    if (checks["is_linux"] and checks["ibus"] and checks["ibus_gi"]
            and checks.get("ibus_in_use", True) and not _on_fcitx()):
        try:
            from voiceio.ibus import install
            if install.ensure():
                _progress("ibus", status="installed")
        except Exception as e:  # noqa: BLE001 — best-effort, never fatal
            _progress("ibus", status="skipped", reason=repr(str(e)))

    cannot_type = system.typing_problem() if checks["is_linux"] and system_error is None else ""
    if cannot_type:
        _progress("system", check="typer", status="not-working", reason=repr(cannot_type))

    # ── GNOME shortcut for socket backend ───────────────────────────────
    if checks["is_linux"] and backend == "socket":
        desktop = os.environ.get("XDG_CURRENT_DESKTOP", "")
        if "GNOME" in desktop:
            ok = _setup_gnome_shortcut(hotkey)
            _progress("shortcut", status="ok" if ok else "manual", hotkey=hotkey)
        else:
            _progress("shortcut", status="manual", hint="bind 'voiceio toggle' in your WM")

    # ── Autostart service ───────────────────────────────────────────────
    autostart, started, enabled = False, True, True
    then = {}       # what is left for the user to do
    if wants_service and system_error is None and not model_ready:
        # Neither started nor enabled: the daemon would fetch the model.
        _progress("service", status="not-started",
                  reason=repr(f"model '{model}' did not load offline and downloads are off"),
                  run=repr(f"voiceio models use {model} && voiceio doctor --selftest "
                           "&& voiceio service install && voiceio service restart"))
    elif wants_service and system_error is None:
        from voiceio.service import has_systemd, install_service, restart_service
        if checks["is_windows"] or checks["is_mac"] or has_systemd():
            autostart = enabled = install_service()
        _progress("service", status="installed" if autostart else "skipped" if enabled else "failed")
        app_ok = True   # macOS: voiceio.app has what the service needs to start
        if autostart and checks["is_mac"]:
            st = macos_launcher.status()
            app_ok = st is None or st.ok
            macos_launcher.ask_permissions(st)
            if not app_ok:
                _progress("permissions", status="missing", app=repr(str(macos_launcher.APP)),
                          missing=repr(", ".join(p.name for p in st.missing) or st.problem))
                then["then"] = repr("allow voiceio in System Settings, Privacy & Security; "
                                    "then voiceio service restart")
        if autostart and not checks["is_windows"] and app_ok:
            started = restart_service()

    if system_error is not None:
        reason, code = system_error
        return _fail("system", reason, code)
    if checks["is_mac"] and wants_service and model_ready and not autostart:
        first = "run xcode-select --install, then " if macos_launcher.lacks_tools() else ""
        return _fail("service", "the background service isn't installed, so the shortcut does "
                     f"nothing: {first}voiceio service install", 8)

    if cannot_type:     # everything else is in place, so the fix needs no new setup
        return _fail("system", cannot_type, 6)
    if checks["is_linux"] and not enabled:
        return _fail("service", "the background service could not be enabled, so the shortcut does "
                     "nothing; without a systemd user session, start it with: voiceio run", 8)
    if checks["is_linux"] and wants_service and not autostart and model_ready:
        then["then"] = repr("there is no systemd here: start it with voiceio run")
    if autostart and checks["is_linux"]:
        from voiceio.service import starts_at_login
        if not starts_at_login():
            then["then"] = repr("this desktop doesn't start user services at login: add "
                                "'voiceio service start' to its startup commands")

    if not started:
        return _fail("service", "the background service is installed but did not start, so the "
                     "shortcut does nothing; `voiceio doctor` shows why", 8)

    _progress("done", status="ok", hotkey=hotkey, config=str(CONFIG_PATH), **then)
    return 0
