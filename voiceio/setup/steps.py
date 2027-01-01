"""The interactive setup wizard: one function per step over a shared SetupState."""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from voiceio.config import CONFIG_DIR, CONFIG_PATH
from voiceio.hotkeys import combo
from voiceio.setup import speech, system
from voiceio.setup.configfile import _record_cloud_consent, _write_config
from voiceio.setup.extras import _run_advanced_options, _setup_ollama, _tts_demo
from voiceio.setup.hotkey import _setup_gnome_shortcut, _test_hotkey, _wm_bind_lines
from voiceio.setup.speech import (
    OTHER_LANGUAGE, _download_model, _fetch_model, _get_or_load_model, _load_model,
    _streaming_test, default_choice, language_menu, model_choices,
)
from voiceio.setup.languages import language_name, normalize_language
from voiceio.setup.system import (
    _check_system, _preflight_deps, _wait_for_service_ready, has_typing_tool,
)
from voiceio.setup.ui import (
    LOGO, Spinner, _ask, _ask_choice, _ask_yn, _current_note, _index_of,
    _print_check, _print_step, _satisfaction_loop,
)
from voiceio.ui import BOLD, CYAN, DIM, GREEN, RED, RESET, YELLOW

if TYPE_CHECKING:
    from voiceio.config import Config

_TOTAL_STEPS = 6

_HOTKEY_OPTIONS = [
    ("ctrl+alt+v", "Ctrl + Alt + V (recommended)"),
    ("alt+v", "Alt + V"),
    ("ctrl+shift+v", "Ctrl + Shift + V"),
    ("super+v", "Super + V (may not work on Wayland/GNOME)"),
    ("Custom",),
]
# macOS shows voiceio the keys but still sends them to the app: none of these
# types a character or is a common command (Command+V is Paste, Option+V types √).
_MAC_HOTKEY_OPTIONS = [
    ("ctrl+alt+v", "Control + Option + V (recommended)"),
    ("ctrl+alt+d", "Control + Option + D"),
    ("Custom",),
]


@dataclass
class SetupState:
    """Everything the wizard steps hand to each other, plus the final answers."""

    checks: dict = field(default_factory=dict)
    cur: Config | None = None  # existing config when re-running (supplies defaults)
    tray_ok: bool = False
    language: str = ""
    model_name: str = ""
    hotkey: str = ""
    method: str = "auto"
    backend: str = "auto"
    desktop: str = ""
    autostart: bool = False
    # macOS: what voiceio.app still needs before the service can start
    app_missing: str = ""
    mac_tools_missing: bool = False     # so voiceio.app could not be built
    app_permissions: list[str] = field(default_factory=list)    # by name, when that is what
    microphone_not_asked: bool = False
    # What still keeps the first dictation from working, for the last screen
    problems: list[str] = field(default_factory=list)
    login_line: str = ""    # what the user adds to a window manager's startup, if it needs that
    # Optional settings (the current ones, else defaults, unless a step changes them)
    streaming: bool = True
    sound_enabled: bool = True
    notify_clipboard: bool = False
    commands_enabled: bool = True
    punctuation_cleanup: bool = True
    number_conversion: bool = True
    voice_input_prefix: str = ""
    llm_enabled: bool = False
    llm_model: str = ""
    cloud_api_key: str = ""
    cloud_base_url: str = ""
    cloud_model: str = ""
    tts_enabled: bool = True
    tts_engine: str = "auto"
    tts_speed: float = 1.0
    retain_audio: bool | None = None  # None: not asked, leave the config as is

    @property
    def is_rerun(self) -> bool:
        return self.cur is not None

    @property
    def is_win_or_mac(self) -> bool:
        """Windows or macOS (pynput path) rather than Linux."""
        return self.checks["is_windows"] or self.checks["is_mac"]

    def __post_init__(self) -> None:
        """Re-running setup keeps what it doesn't ask about."""
        if (cur := self.cur) is None:
            return
        self.method, self.streaming = cur.output.method, cur.output.streaming
        self.sound_enabled = cur.feedback.sound_enabled
        self.notify_clipboard = cur.feedback.notify_clipboard
        self.commands_enabled = cur.commands.enabled
        self.punctuation_cleanup = cur.output.punctuation_cleanup
        self.number_conversion = cur.output.number_conversion
        self.voice_input_prefix = cur.output.voice_input_prefix
        self.llm_enabled, self.llm_model = cur.llm.enabled, cur.llm.model
        self.tts_enabled, self.tts_engine = cur.tts.enabled, cur.tts.engine
        self.tts_speed = cur.tts.speed

    def config_kwargs(self) -> dict:
        return dict(
            model=self.model_name, language=self.language, hotkey=self.hotkey,
            method=self.method, streaming=self.streaming,
            # "socket" is what is left without keyboard access, not a choice:
            # written down, it would outlive the day access is granted.
            # What the config says already may well be one: that stays.
            backend="auto" if self.backend == "socket" and not (
                self.cur and self.cur.hotkey.backend == "socket") else self.backend,
            sound_enabled=self.sound_enabled, notify_clipboard=self.notify_clipboard,
            tray_enabled=self.cur.tray.enabled if self.cur else self.tray_ok,
            commands_enabled=self.commands_enabled,
            punctuation_cleanup=self.punctuation_cleanup,
            number_conversion=self.number_conversion,
            voice_input_prefix=self.voice_input_prefix,
            llm_enabled=self.llm_enabled, llm_model=self.llm_model,
            cloud_api_key=self.cloud_api_key,
            cloud_base_url=self.cloud_base_url,
            cloud_model=self.cloud_model,
            tts_enabled=self.tts_enabled, tts_engine=self.tts_engine,
            tts_speed=self.tts_speed,
            retain_audio=self.retain_audio,
        )


def run_wizard() -> None:
    _refuse_ephemeral_env()
    state = _welcome()
    _preflight_deps(interactive=True)
    _step_system_check(state)    # 1
    _step_language(state)        # 2
    _step_model(state)           # 3
    _step_hotkey(state)          # 4
    _step_extras(state)          # 5
    _step_finalize(state)        # 6
    from voiceio.selftest import after_setup
    result = after_setup(interactive=True, build=speech.selftest_engine)
    speech.release_cached_model()   # the daemon loads its own copy
    if state.autostart and not state.app_missing:
        if not getattr(result, "model_loaded", True):
            print(f"  {YELLOW}ℹ{RESET}  The model isn't fully downloaded yet: the service downloads it "
                  "when it starts, which can take a few minutes.")
        if not _start_service():
            state.problems.append("The service didn't start.")
    if getattr(result, "failed", None) is not None:
        state.problems.append("The test of the speech model failed.")
    if state.app_missing:
        _print_mac_permissions_panel(state)
    elif state.mac_tools_missing:
        _print_mac_tools_panel(state)
    elif state.problems:
        _print_not_ready_panel(state)
    else:
        _print_ready_panel(state.hotkey, autostart=state.autostart, login_line=state.login_line)


def _refuse_ephemeral_env() -> None:
    """Setup bakes this install's paths into the service, IBus launcher and
    ~/.local/bin; from a uvx environment they would point into uv's cache."""
    from voiceio.install_env import ephemeral_message, running_ephemeral
    if running_ephemeral():
        print(f"\n  {YELLOW}⚠{RESET}  " + ephemeral_message().replace("\n", "\n     "))
        sys.exit(3)


def _welcome() -> SetupState:
    print(LOGO)
    is_rerun = CONFIG_PATH.exists()
    from voiceio.config import load as _load_cfg
    state = SetupState(cur=_load_cfg() if is_rerun else None)
    if is_rerun:
        print(f"  {DIM}Re-running setup — current values are shown as defaults.{RESET}")
    return state


# ── Step 1: System check ─────────────────────────────────────────────────

def _step_system_check(state: SetupState) -> None:
    _print_step(1, _TOTAL_STEPS, "System check")
    state.checks = checks = _check_system()

    if checks["is_windows"]:
        print(f"\n  {YELLOW}⚠  Windows is experimental and untested.{RESET}")
        print(f"  {DIM}voiceio is developed on Linux; this platform may be broken. "
              f"Proceed at your own risk.{RESET}\n")
    elif checks["is_mac"]:
        print(f"\n  {DIM}voiceio on the Mac is newer than on Linux, so you may meet a rough edge.")
        print(f"  If something doesn't work, `voiceio doctor` says what to do.{RESET}\n")

    _print_capability_checks(checks)
    if checks["is_mac"]:
        _offer_mac_tools()
    state.tray_ok = _print_tray_check()
    if state.tray_ok and state.cur is not None and not state.cur.tray.enabled:
        print(f"      {DIM}off in your config; to have it: voiceio config set tray.enabled true{RESET}")
    _ensure_cli_commands()
    _require_mic_and_typer(state)


def _offer_mac_tools() -> None:
    """The last step compiles voiceio.app. Apple's installer for the compiler
    takes minutes: start it now, while there is a model to download too."""
    from voiceio import macos_launcher
    if not macos_launcher.lacks_tools():
        return
    _print_check("Apple's Command Line Tools", False, "voiceio needs them to run in the background")
    if not _ask_yn("Install them now? They are free, from Apple"):
        print(f"      {DIM}To do it later: xcode-select --install{RESET}")
        return
    if not macos_launcher.install_tools():
        print(f"  {YELLOW}⚠{RESET}  That didn't work. Run it yourself: xcode-select --install")
        return
    print(f"  {DIM}Click Install in the window that opens. Setup goes on meanwhile.{RESET}")


def _print_capability_checks(checks: dict) -> None:
    _print_check("Platform", True, checks["display"])
    _print_check("Audio input", checks["audio"],
                 f"{len(checks['audio_devices'])} device(s)" if checks["audio"]
                 else checks.get("audio_reason") or "no devices found")

    if checks["is_windows"] or checks["is_mac"]:
        _print_check("pynput", checks["pynput"],
                     "hotkeys + text injection" if checks["pynput"] else "pip install pynput")
    else:
        from voiceio.platform import pkg_install
        ibus_unused = not checks.get("ibus_in_use", True)
        if ibus_unused:
            _print_check("IBus", False, "not this X11 session's input method "
                         "(XMODIFIERS/QT_IM_MODULE/GTK_IM_MODULE), using xdotool", optional=True)
        elif checks["ibus"] and checks["ibus_gi"]:
            _print_check("IBus", True, "recommended, atomic text insertion")
        elif checks["ibus"]:
            _print_check("IBus", False, f"install bindings: {pkg_install('gir1.2-ibus-1.0')}")
        else:
            _print_check("IBus", False, f"install: {pkg_install('ibus', 'gir1.2-ibus-1.0')}")

        ibus_ok = checks["ibus"] and checks["ibus_gi"]
        if checks["display"] == "wayland" and ibus_ok and _on_desktop("GNOME", "KDE"):
            pass    # fallbacks nobody there needs
        elif checks["display"] == "wayland":
            _print_check("ydotool", checks["ydotool"],
                         "fallback" if checks["ydotool"] else f"optional: {pkg_install('ydotool')}",
                         optional=True)
            _print_check("wtype", checks["wtype"],
                         "fallback" if checks["wtype"] else f"optional: {pkg_install('wtype')}",
                         optional=True)
        elif ibus_unused:
            _print_check("xdotool", checks["xdotool"],
                         "recommended" if checks["xdotool"] else f"install: {pkg_install('xdotool')}")
        else:
            _print_check("xdotool", checks["xdotool"],
                         "fallback" if checks["xdotool"] else f"optional: {pkg_install('xdotool')}",
                         optional=True)

    _print_cuda_check(checks)

    if checks["is_linux"]:
        from voiceio.hotkeys.evdev import NOT_NEEDED_ON_X11
        from voiceio.platform import is_nixos
        from voiceio.hotkeys.evdev import access_hint as evdev_access_hint
        if checks["evdev_access"]:
            _print_check("Keyboard access (evdev)", True, "evdev hotkeys available")
        elif checks.get("evdev_optional"):
            _print_check("Keyboard access (evdev)", False, NOT_NEEDED_ON_X11, optional=True)
        elif _on_desktop("GNOME"):
            _print_check("Keyboard shortcut", True, "GNOME will handle it (set up in the last step)")
        elif checks["display"] == "wayland" and not is_nixos():     # there it goes in the config
            _print_check("Keyboard shortcut", False, "needs one permission: step 4 asks you", optional=True)
        else:
            _print_check("Keyboard access (evdev)", False, evdev_access_hint())


def _on_desktop(*names: str) -> bool:
    """XDG_CURRENT_DESKTOP is a list: "ubuntu:GNOME"."""
    return any(n in os.environ.get("XDG_CURRENT_DESKTOP", "").upper() for n in names)


def _print_cuda_check(checks: dict) -> None:
    missing = checks.get("cuda_missing")
    if missing:  # an NVIDIA GPU, but CTranslate2 can't load its libraries
        from voiceio.platform import cuda_libs_hint
        _print_check("CUDA GPU", False,
                     f"GPU found, but {', '.join(missing)} can't be loaded: will use CPU",
                     optional=True)
        print(f"      {DIM}{cuda_libs_hint(missing)}{RESET}")
    elif problem := checks.get("cuda_device_problem"):
        _print_check("CUDA GPU", False, "will use CPU", optional=True)
        print(f"      {DIM}{problem}{RESET}")
    else:
        _print_check("CUDA GPU", checks["cuda"],
                     "will use GPU" if checks["cuda"] else "will use CPU (still fast)",
                     optional=True)


def _print_tray_check() -> bool:
    from voiceio.tray import probe_availability
    tray_ok, tray_reason, tray_fix_hint = probe_availability()
    if tray_ok:
        _print_check("Tray icon", True, f"{tray_reason}; {tray_fix_hint}" if tray_fix_hint
                     else "system tray indicator available")
    else:
        _print_check("Tray icon", False,
                     tray_fix_hint if tray_fix_hint else tray_reason,
                     optional=True)
    return tray_ok


def _ensure_cli_commands() -> None:
    """Install CLI symlinks to ~/.local/bin/ unless already on PATH."""
    from voiceio.service import (
        _is_pipx_install, install_symlinks, packaged_by, path_hint_needed, symlinks_installed,
    )
    if _is_pipx_install():
        on_path = shutil.which("voiceio") is not None
        _print_check("CLI commands", on_path, "installed via pipx" if on_path else
                     "pipx's folder isn't on PATH yet", optional=True)
        if not on_path:
            print(f"      {DIM}Run: pipx ensurepath   Then open a new terminal.{RESET}")
    elif packaged_by():
        _print_check("CLI commands", True, f"installed by the {packaged_by()} package (/usr/bin)")
    elif not symlinks_installed() or not shutil.which("voiceio"):   # there, but not on PATH
        linked = install_symlinks()
        if linked:
            _print_check("CLI commands", True, f"linked {len(linked)} commands to ~/.local/bin/")
            if path_hint_needed():
                print(f"  {YELLOW}ℹ{RESET}  {DIM}Restart your terminal so 'voiceio' is on PATH{RESET}")
            else:
                print(f"  {DIM}  You can now run 'voiceio' from any terminal{RESET}")
        else:
            _print_check("CLI commands", False, "could not create symlinks in ~/.local/bin/")
    else:
        _print_check("CLI commands", True, "voiceio in PATH")


def _require_mic_and_typer(state: SetupState) -> None:
    """Exit unless there is a microphone and some text injection backend."""
    checks = state.checks
    reason = checks.get("audio_reason", "")
    if not checks["audio"] and reason and "microphone" not in reason:
        print(f"\n  {RED}{reason}{RESET}")  # a missing package, not a missing mic
        sys.exit(1)
    if not checks["audio"]:
        print(f"\n  {RED}No microphone found. Connect one and try again.{RESET}")
        sys.exit(1)

    if state.is_win_or_mac:
        has_typer = checks["pynput"]
        if not has_typer:
            print(f"\n  {RED}No text injection backend available.{RESET}")
            print(f"  {DIM}Install pynput: pip install pynput{RESET}")
            sys.exit(1)
    else:
        if not has_typing_tool(checks):
            from voiceio.platform import pkg_install
            print(f"\n  {RED}No text injection backend available.{RESET}")
            hint = (pkg_install("xdotool") if not checks.get("ibus_in_use", True)
                    else pkg_install("ibus", "gir1.2-ibus-1.0"))
            print(f"  {DIM}Install one: {hint}{RESET}")
            sys.exit(1)


# ── Step 2: Language ─────────────────────────────────────────────────────

def _step_language(state: SetupState) -> None:
    cur = state.cur
    _print_step(2, _TOTAL_STEPS, "Language")
    print(f"  {DIM}Pick your primary language, or auto-detect.{RESET}")
    current = cur.model.language if cur else ""
    _current_note(state.is_rerun, current)
    print()
    current = (normalize_language(current) or "") if current else ""
    menu = language_menu(current)
    default = _index_of(menu, current, 0)
    while True:
        idx = _ask_choice(menu, default=default)
        if menu[idx] != OTHER_LANGUAGE:
            state.language = menu[idx][0]
            return
        typed = _ask_language_code()
        if typed:
            state.language = typed
            return
        default = idx  # empty answer: back to the menu, on "Other"


def _ask_language_code() -> str:
    """A Whisper language code typed by the user (a code or English name, any
    case); "" when they leave it empty to go back to the menu."""
    while True:
        answer = _ask("Language code or name, e.g. sv or Swedish (empty: back to the list)")
        if not answer:
            print()
            return ""
        code = normalize_language(answer)
        if code:
            print(f"  {GREEN}✓{RESET} {language_name(code)} ({code})\n")
            return code
        print(f"  {YELLOW}⚠{RESET}  Whisper doesn't know the language '{answer}'. "
              "Type a code such as pl, sv or fi, or its English name.")


# ── Step 3: Speech recognition model ─────────────────────────────────────

def _pick_model(models: list[tuple[str, str, str]], default: int, language: str) -> int:
    """The index in `models` of the model chosen from the menu; one typed by
    name joins `models` first."""
    while True:
        idx = _ask_choice([*models, speech.OTHER_MODEL], default=default)
        if idx < len(models):
            return idx
        default = len(models)
        name = _ask("Model (empty: back to the list)")
        if not name:
            continue
        if name in (names := [m[0] for m in models]):
            return names.index(name)
        if problem := speech.model_problem(name, language):
            print(f"  {YELLOW}⚠{RESET}  {problem}\n")
            continue
        models.insert(0, (name, "", ""))
        return 0


def _step_model(state: SetupState) -> None:
    cur = state.cur
    _print_step(3, _TOTAL_STEPS, "Speech recognition model")
    print(f"  {DIM}The recommended one suits most people. You can try it, and others, right after,{RESET}")
    print(f"  {DIM}and change it any time: voiceio models use <name>{RESET}")
    _current_note(state.is_rerun, cur.model.name if cur else "")
    print()
    models = model_choices(state.language, offer_install=True)
    # Your own choice stays, also one the menu doesn't know (a fine-tune, a repo).
    kept = cur.model.name if cur and not cur.model.automatic else ""
    if kept and kept not in [m[0] for m in models] and not speech.model_problem(kept, state.language):
        models.insert(0, (kept, "", "the one you have now"))
    model_idx = _pick_model(models, _index_of(models, kept, default_choice(models)), state.language)
    state.model_name = models[model_idx][0]
    if models[model_idx] == speech.PARAKEET_INSTALL_CHOICE and not speech._install_sherpa():
        models = model_choices(state.language)
        model_idx = _index_of(models, "small", default_choice(models))
        state.model_name = models[model_idx][0]

    # Download immediately
    if not _fetch_model(state.model_name):
        sys.exit(1)
    # Quick mic test + satisfaction loop to try different models
    test = _ask_yn("Test it with your microphone?")
    # Loaded once for this setup: in the user's language for that test, else in
    # English for the selftest's clip. A model that can't run is known now.
    if not _load_model(state.model_name, state.language if test else "en"):
        sys.exit(1)

    if test:
        heard = {"it": False}

        def _stt_demo_fn(idx: int) -> bool:
            name = models[idx][0]
            if not _download_model(name, state.language):
                return False
            result = _streaming_test(model=_get_or_load_model(name, state.language),
                                     language=state.language)
            heard["it"] = heard["it"] or bool(result)
            return bool(result)

        selected = _satisfaction_loop(
            options=models,
            demo_fn=_stt_demo_fn,
            prompt="Happy with the transcription quality?",
            default=model_idx,
        )
        if selected is not None:
            state.model_name = models[selected][0]
        if not heard["it"]:
            state.problems.append("The microphone test didn't hear you. Try it again: voiceio doctor --live")


# ── Step 4: Keyboard shortcut + output method ────────────────────────────

def _step_hotkey(state: SetupState) -> None:
    cur = state.cur
    _print_step(4, _TOTAL_STEPS, "Keyboard shortcut")
    print(f"  {DIM}This combo toggles recording on/off.{RESET}")
    _current_note(state.is_rerun, combo.label(cur.hotkey.key) if cur else "")
    print()
    options = _MAC_HOTKEY_OPTIONS if state.checks["is_mac"] else _HOTKEY_OPTIONS
    hk_default = _index_of(options, cur.hotkey.key, 0) if cur else 0
    state.hotkey = _choose_hotkey(options, default=hk_default,
                                  custom_default="control+option+r" if state.checks["is_mac"] else "super+v")
    _select_output_backend(state)


def _choose_hotkey(options: list[tuple], default: int, custom_default: str) -> str:
    hk_idx = _ask_choice(options, default=default)
    if hk_idx < len(options) - 1:
        return options[hk_idx][0]
    mac = options is _MAC_HOTKEY_OPTIONS
    while True:
        typed = combo.normalize(_ask(f"Enter combo (e.g. {'control+option+r' if mac else 'ctrl+shift+r'})",
                                     custom_default))
        if not (why := combo.problem(typed, mac=mac) or _missing_on_this_mac(typed)):
            return typed
        print(f"  {YELLOW}⚠{RESET}  {why}")


def _missing_on_this_mac(shortcut: str) -> str:
    """The layout decides which characters have a key of their own."""
    key = shortcut.split("+")[-1]
    if not combo.is_mac() or len(key) != 1:
        return ""
    from voiceio.typers import macos_keys
    return "" if macos_keys.key_code(key) is not None else (
        f"Your keyboard has no key for '{key}' alone. Pick a letter, a digit or an F key.")


def _select_output_backend(state: SetupState) -> None:
    """Pick the hotkey backend and set up IBus."""
    checks = state.checks
    if state.is_win_or_mac:
        state.backend = "auto"
        label = "pynput" if checks["is_windows"] else "pynput (requires Accessibility permission)"
        print(f"\n  {GREEN}✓{RESET} {DIM}Text injection: {label}{RESET}")
        return

    if not checks.get("ibus_in_use", True):
        label = "xdotool" if checks["xdotool"] else "clipboard"
        print(f"\n  {GREEN}✓{RESET} {DIM}Text injection: {label} "
              f"(IBus isn't this X11 session's input method){RESET}")
    elif _on_fcitx():
        print(f"\n  {GREEN}✓{RESET} {DIM}Text injection: {_types_without_ibus() or 'clipboard'} "
              f"(fcitx5 is your input method){RESET}")
    elif checks["ibus"] and checks["ibus_gi"]:
        from voiceio.ibus import install
        installed = install.ensure()
        if installed and (kde := _kde_needs_ibus()):
            state.problems.append(f"KDE needs one setting: {kde}")
            print(f"\n  {YELLOW}⚠{RESET}  {BOLD}One KDE setting is needed before voiceio can type.{RESET}")
            print(f"     {kde}")
        elif installed and (other := _kde_types_with()):
            print(f"\n  {GREEN}✓{RESET} {DIM}Text injection: {other}{RESET}")
        elif installed:
            print(f"\n  {GREEN}✓{RESET} {DIM}Text injection: IBus (best quality, auto-selected){RESET}")
        else:
            print(f"  {YELLOW}⚠{RESET}  {DIM}Could not install IBus component, will use fallback{RESET}")
    if not state.problems and (why := system.typing_problem()):
        state.problems.append(why)
        print(f"\n  {YELLOW}⚠{RESET}  {why}")

    if checks["evdev_access"]:
        state.backend = "evdev"
    elif checks["pynput"] and checks["display"] != "wayland":
        state.backend = "auto"  # pynput works on X11
    else:
        state.backend = "socket"
        if not _on_desktop("GNOME"):    # there setup makes the shortcut itself
            _offer_keyboard_access(state)


def _on_fcitx() -> bool:
    from voiceio import platform as plat
    return plat._detect_input_method() == "fcitx"


def _kde_needs_ibus() -> str:
    """What to click so KDE hands voiceio the text field, or ""."""
    from voiceio import platform as plat
    from voiceio.health import KDE_IBUS_STEPS, kde_lacks_ibus
    return KDE_IBUS_STEPS if kde_lacks_ibus(plat.detect()) and not _types_without_ibus() else ""


def _kde_types_with() -> str:
    """What types on a KDE that hands IBus nothing."""
    from voiceio import platform as plat
    from voiceio.health import kde_lacks_ibus
    return _types_without_ibus() if kde_lacks_ibus(plat.detect()) else ""


def _types_without_ibus() -> str:
    """The first of fcitx5, ydotool … that works here, or ""."""
    from voiceio import platform as plat
    from voiceio.typers import chain
    return next((name for name, _, probe in chain.resolve(plat.detect())
                 if probe.ok and name not in ("ibus", "clipboard")), "")


def _offer_keyboard_access(state: SetupState) -> None:
    """The udev rule of `doctor --fix`, offered where the shortcut needs it."""
    from voiceio.hotkeys.evdev import EvdevHotkey
    probe = EvdevHotkey().probe()
    if probe.ok or not probe.fix_cmd:
        return
    print(f"\n  {BOLD}Your shortcut needs one permission.{RESET}")
    print(f"  Your desktop doesn't let voiceio hear {BOLD}{state.hotkey}{RESET} yet. voiceio can add a system")
    print("  rule that lets programs you run read the keyboard. It asks for your password once.")
    from voiceio.cli.doctor import _run_privileged
    from voiceio.hotkeys.evdev import UACCESS_RULE_PATH
    print(f"  {DIM}To take it away again: sudo rm {UACCESS_RULE_PATH}, then restart the computer.{RESET}")
    # Shows the command and wants a typed yes: this runs as root.
    ran = _run_privileged("The keyboard rule", probe.fix_cmd, 120)
    if ran is None:
        return
    if ran and EvdevHotkey().probe().ok:
        state.backend = "evdev"
        print(f"  {GREEN}✓{RESET} {DIM}Done: voiceio can hear your shortcut{RESET}")
    else:
        print(f"  {YELLOW}⚠{RESET}  That didn't work. You can try again later: voiceio doctor --fix")


# ── Step 5: Extras ───────────────────────────────────────────────────────

def _step_extras(state: SetupState) -> None:
    """Everything nobody needs in order to dictate, behind one question."""
    _print_step(5, _TOTAL_STEPS, "Extras")
    print(f"  {DIM}voiceio can also read text aloud and tidy your text with AI.{RESET}\n")
    keep = "keep them as they are" if state.is_rerun else "you can run 'voiceio setup' again any time"
    if _ask_choice([("Finish setup", keep), ("Show me the options",)], default=0) != 1:
        return
    _step_tts(state)
    _step_llm(state)
    _step_advanced(state)


def _print_extra(title: str) -> None:
    print(f"\n  {BOLD}{title}{RESET}")


def _step_tts(state: SetupState) -> None:
    _print_extra("Text-to-speech")
    if state.backend == "socket":
        print(f"  {DIM}Select text and run 'voiceio speak' (bind it to a shortcut)"
              f" to hear it spoken.{RESET}")
    else:
        print(f"  {DIM}{combo.read_aloud('ctrl+alt+s')}{RESET}")
    print(f"  {DIM}Engines: piper (offline), edge-tts (cloud), espeak-ng (system).{RESET}")
    if not _tts_engine_installed():
        print(f"  {DIM}None is installed yet: 'Enabled' stays silent until you install one,"
              f" 'Choose engine' installs one now.{RESET}")
    print()
    tts_top_options = [
        ("Enabled", "auto-select best available engine"),
        ("Choose engine", "hear a demo and pick"),
        ("Disabled",),
    ]
    tts_choice = _ask_choice(tts_top_options, default=0)
    state.tts_enabled = tts_choice != 2
    if tts_choice == 0:
        state.tts_engine = "auto"
    elif tts_choice == 1:
        _choose_tts_engine(state)


def _tts_engine_installed() -> bool:
    """Is any auto-selectable TTS engine usable right now? Never raises."""
    try:
        from voiceio.config import TTSConfig
        from voiceio.tts import probe_all
        return any(probe.ok for _, probe in probe_all(TTSConfig()))
    except Exception:  # noqa: BLE001 — a hint only
        return True


def _choose_tts_engine(state: SetupState) -> None:
    # Let user pick an engine first, then demo it
    engine_options = [
        ("piper", "offline, best quality"),
        ("edge-tts", "cloud, free Microsoft TTS"),
        ("espeak", "system package, lightweight"),
    ]
    print(f"\n  {DIM}Pick an engine to hear a demo:{RESET}\n")
    first_pick = _ask_choice(engine_options, default=0)

    selected = _satisfaction_loop(
        options=engine_options,
        demo_fn=lambda idx: _tts_demo(engine_options[idx][0]),
        prompt="Happy with this voice?",
        default=first_pick,
    )
    state.tts_engine = engine_options[selected][0] if selected is not None else "auto"

    print(f"\n  {DIM}Speech speed:{RESET}\n")
    speed_options = [
        ("Normal", "1.0x"),
        ("Slow", "0.8x"),
        ("Fast", "1.3x"),
    ]
    sp_idx = _ask_choice(speed_options, default=0)
    state.tts_speed = [1.0, 0.8, 1.3][sp_idx]


def _step_llm(state: SetupState) -> None:
    _print_extra("LLM & cloud")
    print(f"  {DIM}Use a local LLM to fix grammar and spelling in your dictation.{RESET}")
    print(f"  {DIM}Runs only on the final pass — streaming preview is unaffected.{RESET}")
    _choose_local_llm(state)
    _choose_cloud(state)


def _choose_local_llm(state: SetupState) -> None:
    from voiceio.config import LLMConfig
    from voiceio.llm import OllamaStatus, diagnose_ollama, _has_gpu
    _llm_status, _llm_models = diagnose_ollama(LLMConfig(enabled=True))
    has_gpu = _has_gpu()

    if not has_gpu:
        print(f"  {YELLOW}⚠{RESET}  {DIM}No GPU detected. LLM adds 5-15s latency on CPU — not recommended.{RESET}\n")

    if _llm_status == OllamaStatus.OK:
        print(f"  {GREEN}✓{RESET} {DIM}Ollama detected with {len(_llm_models)} model(s){RESET}\n")
        if has_gpu:
            print(f"  {DIM}Adds ~0.5-2s latency per dictation with GPU.{RESET}\n")
            llm_options = [
                ("Enabled", "use your existing Ollama install"),
                ("Disabled", "skip LLM"),
            ]
        else:
            llm_options = [
                ("Disabled", "recommended without GPU"),
                ("Enabled", "adds 5-15s latency on CPU"),
            ]
    elif _llm_status == OllamaStatus.NOT_INSTALLED:
        if has_gpu:
            size_note = "~800 MB Ollama + ~400 MB model"
            print(f"  {DIM}Adds ~0.5-2s latency per dictation with GPU.{RESET}\n")
            llm_options = [
                ("Install Ollama + model", f"downloads {size_note}"),
                ("Skip for now", "you can enable later with 'voiceio setup'"),
            ]
        else:
            size_note = "~60 MB Ollama + ~400 MB model"
            print(f"  {DIM}Requires Ollama ({size_note}).{RESET}\n")
            llm_options = [
                ("Skip for now", "recommended without GPU"),
                ("Install anyway", f"downloads {size_note}, adds 5-15s latency"),
            ]
    else:
        # Installed but not running, or missing model
        print(f"  {DIM}Ollama is installed. Just needs a model (~400 MB).{RESET}\n")
        if has_gpu:
            llm_options = [
                ("Enabled", "pull a small model"),
                ("Disabled", "skip LLM"),
            ]
        else:
            llm_options = [
                ("Disabled", "recommended without GPU"),
                ("Enabled", "pull a model, adds 5-15s latency on CPU"),
            ]

    llm_choice = _ask_choice(llm_options, default=0)
    # With GPU: enable option is always first (index 0)
    # Without GPU: enable option is always second (index 1)
    if llm_choice == (0 if has_gpu else 1):
        state.llm_model = _setup_ollama(_llm_status, _llm_models)
        state.llm_enabled = bool(state.llm_model)
    else:
        state.llm_enabled = False
        state.llm_model = ""


def _ask_whose_key() -> tuple[str, str, str]:
    """(name, address, model) of the service a key belongs to; no address: skip."""
    from urllib.parse import urlsplit

    from voiceio.llm_api import _is_local, detect_provider
    print("\n  This key doesn't say which service it is from. Whose is it?\n")
    choice = _ask_choice([
        ("Skip", "don't use this key"),
        ("OpenRouter", "openrouter.ai"),
        ("Another service", "type its address (OpenAI-compatible)"),
    ], default=0)
    if choice == 1:
        return "OpenRouter", *detect_provider("sk-or-")
    if choice != 2:
        return "", "", ""
    while address := _ask("Address, like https://api.example.com/v1 (empty to skip)", ""):
        try:
            url = urlsplit(address)
            host = url.hostname or ""
        except ValueError:
            host = ""
        # A key only ever travels encrypted, or stays on this machine.
        if host and (url.scheme == "https" or url.scheme == "http" and _is_local(address)):
            model = _ask("Model, as this service calls it (empty to skip)", "")
            return (host, address.rstrip("/"), model) if model else ("", "", "")
        print(f"  {YELLOW}⚠{RESET}  It must start with https://")
    return "", "", ""


def _choose_cloud(state: SetupState) -> None:
    print(f"\n  {BOLD}Autocorrect{RESET}")
    print(f"  {DIM}The optional cloud pass (postcorrect) uses an LLM to fix misheard words at the end of each dictation.{RESET}\n")
    ac_options = [
        ("Skip", "no cloud API key"),
        ("Enable", "paste an API key (OpenRouter, TrustedRouter, OpenAI, or Anthropic)"),
    ]
    if _ask_choice(ac_options, default=0) != 1:
        return
    api_input = _ask("API key", "")
    if not api_input:
        return

    from voiceio.config import CloudConfig
    from voiceio.llm_api import check_api_key, detect_provider, says_whose
    if says_whose(api_input):
        det_url, det_model = detect_provider(api_input)
        provider_name = "OpenRouter"
        if "trustedrouter.com" in det_url:
            provider_name = "TrustedRouter"
        elif "openai.com" in det_url:
            provider_name = "OpenAI"
        elif "anthropic.com" in det_url:
            provider_name = "Anthropic"
        print(f"  {DIM}Detected: {provider_name}{RESET}")
    else:
        # Never one company's key to another: not even to check it.
        provider_name, det_url, det_model = _ask_whose_key()
        if not det_url:
            print(f"  {DIM}Skipped: the key was not sent or saved.{RESET}")
            return
    cfg_check = CloudConfig(
        api_key=api_input, base_url=det_url, model=det_model,
    )
    if check_api_key(cfg_check):
        print(f"  {GREEN}✓{RESET} API key validated ({provider_name})")
        state.cloud_api_key = api_input
        state.cloud_base_url = det_url
        state.cloud_model = det_model
        _record_cloud_consent()
    else:
        print(f"  {YELLOW}⚠{RESET}  Validation failed. You can set it later in config.toml.")


def _step_advanced(state: SetupState) -> None:
    _print_extra("Advanced options")
    print(f"  {DIM}Sensible defaults are already set. Customize if you want.{RESET}\n")
    advanced_options = [
        ("Skip", "use defaults (recommended)"),
        ("Customize", "feedback, voice commands, punctuation, numbers"),
    ]
    if _ask_choice(advanced_options, default=0) == 1:
        for key, value in _run_advanced_options(state.checks, state.tray_ok).items():
            setattr(state, key, value)


# ── Step 6: Finalize ─────────────────────────────────────────────────────

def _step_finalize(state: SetupState) -> None:
    _print_step(6, _TOTAL_STEPS, "Finalize")
    print(f"  {DIM}voiceio can learn your voice: keep a recording of each dictation on this")
    print(f"  machine (never uploaded) and fine-tune on them with `voiceio learn`.{RESET}")
    state.retain_audio = _ask_yn("Keep recordings so voiceio can learn your voice?",
                                 default=state.cur.data.retain_audio if state.cur else True)
    _write_config(**state.config_kwargs())
    from voiceio import telemetry
    telemetry.offer()
    if state.retain_audio:
        _offer_nightly_learning(state)
    _setup_desktop_shortcut(state)
    _install_autostart(state)
    answered = _verify_hotkey(state)
    if answered is None:
        state.problems.append(f"The shortcut {state.hotkey} wasn't tested: set it up as shown above.")
    elif not answered:
        state.problems.append(f"The shortcut {state.hotkey} didn't answer.")
    # The service starts in run_wizard, after the selftest.


def _offer_nightly_learning(state: SetupState) -> None:
    """The recordings are only worth keeping if something learns from them."""
    from voiceio import service
    if not state.checks["is_linux"] or not service.has_systemd() or service.learn_timer_enabled():
        return
    from voiceio.cli.learn import learns_from_checked, retrain_blocker
    if retrain_blocker():   # it could only transcribe them: not worth a question here
        return
    if learns_from_checked():
        # It needs texts corrected by hand first, and on public voices 25 to 50
        # of them taught Cohere another way of writing, not better hearing.
        return
    print(f"  {DIM}Every week, only while you're away: transcribe new recordings with a bigger model,")
    print(f"  retrain once enough are new, and tell you if the result is better.{RESET}")
    if not _ask_yn("Learn from them every week?", default=True):
        return
    if service.install_learn_timer():
        print(f"  {GREEN}✓{RESET} {DIM}Weekly learning on (voiceio learn schedule off to stop){RESET}")
    else:
        print(f"  {YELLOW}⚠{RESET}  {DIM}Could not enable it; try: voiceio learn schedule on{RESET}")


def _setup_desktop_shortcut(state: SetupState) -> None:
    """Set up DE shortcut if on GNOME + socket backend (Linux only)."""
    if not state.checks["is_linux"]:
        return
    hotkey, backend = state.hotkey, state.backend
    state.desktop = os.environ.get("XDG_CURRENT_DESKTOP", "")
    if "GNOME" in state.desktop and backend == "socket":
        print(f"\n  {CYAN}Setting up GNOME keyboard shortcut...{RESET}")
        if _setup_gnome_shortcut(hotkey):
            print(f"  {GREEN}✓{RESET} Shortcut {BOLD}{hotkey}{RESET} → voiceio toggle configured!")
        else:
            print(f"  {YELLOW}⚠{RESET}  Auto-setup failed. Add manually in Settings → Keyboard → Shortcuts:")
            print("    Command: voiceio toggle")
    elif backend == "socket" and _on_desktop("KDE"):
        print(f"\n  {YELLOW}ℹ{RESET}  Make the shortcut yourself: open System Settings, search for Shortcuts, then")
        print(f"     Add New → Command or Script…  Command: {BOLD}voiceio toggle{RESET}  Shortcut: {BOLD}{hotkey}{RESET}")
        from voiceio.hotkeys.evdev import access_hint
        print(f"     {DIM}Or let voiceio hear it by itself: {access_hint()}{RESET}")
    elif backend == "socket":
        print(f"\n  {YELLOW}ℹ{RESET}  Add a keyboard shortcut in your window manager config:")
        for wm, line in _wm_bind_lines(hotkey):
            print(f"    {DIM}{wm + ':':<15}{RESET} {line}")
        print(f"    {DIM}{'other:':<15}{RESET} bind {BOLD}{hotkey}{RESET} → {BOLD}voiceio toggle{RESET}")
        from voiceio.hotkeys.evdev import access_hint as evdev_access_hint
        print(f"\n    {DIM}Or enable evdev (no WM config needed):{RESET}")
        print(f"    {evdev_access_hint()}")


def _login_line() -> str:
    """What starts voiceio from the config of a window manager that starts no
    services at login."""
    start = f"{_voiceio()} service start"
    if _on_desktop("HYPRLAND"):
        return f"exec-once = {start}"
    return f"exec {start}" if _on_desktop("SWAY", "I3") else start


def _install_autostart(state: SetupState) -> None:
    from voiceio.service import install_service

    if state.checks["is_windows"]:
        with Spinner("Setting up Windows Startup...") as sp:
            if install_service():
                sp.ok("Added to Windows Startup")
                state.autostart = True
            else:
                sp.warn("Could not add to Startup folder")
    elif state.checks["is_mac"]:
        with Spinner("Building voiceio.app and installing the launchd agent...") as sp:
            if install_service():
                sp.ok("launchd agent installed: voiceio starts at login")
                state.autostart = True
            else:
                sp.warn("Could not install the launchd agent")
        if not state.autostart:
            from voiceio import macos_launcher
            state.mac_tools_missing = macos_launcher.lacks_tools()
            if not state.mac_tools_missing:
                state.problems.append("The background service isn't installed. Try: voiceio service install")
        if state.autostart:
            from voiceio import macos_launcher
            status = macos_launcher.status()
            state.app_missing = macos_launcher.missing_text(status)
            if status:
                state.app_permissions = [p.name for p in status.missing]
                state.microphone_not_asked = any(
                    p.name == "Microphone" and p.granted is None for p in status.permissions)
            macos_launcher.ask_permissions(status)
            if state.app_missing:
                print(f"\n  {YELLOW}⚠{RESET}  " + state.app_missing.replace("\n", "\n     "))
    else:
        from voiceio.service import has_systemd, starts_at_login
        if has_systemd():
            with Spinner("Installing systemd service...") as sp:
                if install_service():
                    sp.ok("Systemd service installed and enabled")
                    state.autostart = True
                    state.login_line = "" if starts_at_login() else _login_line()
                else:
                    sp.warn("Could not install service")


def _verify_hotkey(state: SetupState) -> bool | None:
    """Quick hotkey test; on failure, offer one retry with a different combo.
    None: not tested, the user has yet to make it."""
    if state.checks["is_mac"]:
        return True     # macOS lets voiceio.app listen, not this terminal: nothing to learn here
    gnome_socket = "GNOME" in state.desktop and state.backend == "socket"
    if state.backend == "socket" and not gnome_socket:
        # The user's own to make, in the desktop's settings.
        if not _ask_yn("Is the shortcut set up already? Then test it now", default=False):
            return None
        return _test_hotkey(state.hotkey, state.backend)
    print(f"\n  {DIM}Testing hotkey...{RESET}")
    if _test_hotkey(state.hotkey, state.backend):
        return True

    if gnome_socket:
        print(f"\n  {YELLOW}Troubleshooting:{RESET}")
        print(f"  {DIM}• The GNOME shortcut may need a moment to register.{RESET}")
        print(f"  {DIM}• Try: Settings → Keyboard → Custom Shortcuts to verify.{RESET}")
        print(f"  {DIM}• Shortcut command should be: {BOLD}voiceio toggle{RESET}")
    if _ask_yn("Try a different shortcut?"):
        print()
        state.hotkey = _choose_hotkey(_HOTKEY_OPTIONS, default=1, custom_default="ctrl+shift+v")
        _write_config(**state.config_kwargs())
        if gnome_socket:
            _setup_gnome_shortcut(state.hotkey)
        return _test_hotkey(state.hotkey, state.backend)
    return False


def _status_command() -> str:
    return ("systemctl --user status voiceio" if sys.platform == "linux"
            else "voiceio service logs")


def _start_service() -> bool:
    """Start (or restart) the service so it's immediately usable."""
    from voiceio.hotkeys.socket_backend import SOCKET_PATH
    from voiceio.service import restart_service
    SOCKET_PATH.unlink(missing_ok=True)
    if not restart_service():
        print(f"  {YELLOW}⚠{RESET}  The service manager refused to start voiceio. "
              f"See why: {_status_command()}")
        return False

    with Spinner("Waiting for service to start...") as sp:
        if _wait_for_service_ready(timeout=30):
            sp.ok("Service is running!")
            return True
        sp.warn("Timed out — service may still be loading. Check: voiceio service logs")
    return False


# ── Done ─────────────────────────────────────────────────────────────────

_FIRST_SENTENCE = "Hello world, this is my first dictation with voiceio."


def _voiceio() -> str:
    """What to type for `voiceio` in this window: setup may have put it on PATH
    only for the next one."""
    return "voiceio" if shutil.which("voiceio") else "~/.local/bin/voiceio"


def _panel(color: str, *lines: str) -> None:
    rule = f"{color}{'━' * 54}{RESET}"
    print("\n".join(["", rule, *lines, rule, ""]))


def _print_not_ready_panel(state: SetupState) -> None:
    """In place of "You're ready" when something is known not to work."""
    kde = [p for p in state.problems if p.startswith("KDE")]
    _panel(YELLOW,
           f"{BOLD}  Almost there.{RESET}  voiceio is installed, but:", "",
           *(f"  {YELLOW}•{RESET} {p}" for p in state.problems), "",
           *([] if len(kde) == len(state.problems) else
             [f"  Run this: it finds the cause and offers to fix it.  {CYAN}voiceio doctor --fix{RESET}"]),
           *([] if state.autostart else [f"  Start voiceio:  {CYAN}voiceio run{RESET}"]),
           f"  Then open a text editor, press {BOLD}{combo.label(state.hotkey)}{RESET} and speak.")


def _print_mac_tools_panel(state: SetupState) -> None:
    _panel(YELLOW,
           f"{BOLD}  Almost there.{RESET}  voiceio can't run in the background yet:",
           "  that needs Apple's Command Line Tools.", "",
           *(f"  {YELLOW}•{RESET} {p}" for p in state.problems), *([""] if state.problems else []),
           f"  1. Run:  {CYAN}xcode-select --install{RESET}",
           "     and click Install in the window that opens.",
           f"  2. When it has finished, run:  {CYAN}{_voiceio()} service install{RESET}",
           "     It says what macOS still wants you to allow.", "",
           f"  Then open a text editor, press {BOLD}{combo.label(state.hotkey)}{RESET} and speak.")


def _print_mac_permissions_panel(state: SetupState) -> None:
    if not state.app_permissions:       # it couldn't be built or asked
        _panel(YELLOW, f"{BOLD}  Almost ready.{RESET}", "",
               *("  " + line for line in state.app_missing.splitlines()))
        return
    where = " and under ".join(state.app_permissions)
    open_it = ["  1. Open System Settings → Privacy & Security."]
    if set(state.app_permissions) != {"Microphone"}:    # see ask_permissions()
        open_it = ["  1. If macOS asks about voiceio now, click Open System Settings. If not,",
                   "     open it yourself: System Settings → Privacy & Security."]
    _panel(YELLOW,
           f"{BOLD}  Almost ready: macOS needs your OK.{RESET}", "",
           *open_it,
           f"  2. Turn on {BOLD}voiceio{RESET} under {where}.",
           "     Not in the list? Click + and choose voiceio in the Applications folder",
           "     of your home folder.",
           f"  3. Come back here and run:  {CYAN}{_voiceio()} service restart{RESET}", "",
           *(["  The first time you dictate, macOS asks for the microphone: choose Allow."]
             if state.microphone_not_asked else []),
           f"  Then open a text editor, press {BOLD}{combo.label(state.hotkey)}{RESET} and speak.")


def _print_ready_panel(hotkey: str, autostart: bool, login_line: str = "") -> None:
    """The 'you're ready' panel shown after a successful setup."""
    hotkey = combo.label(hotkey)
    from voiceio.config import LOG_DIR, LOG_PATH
    from voiceio.service import _is_pipx_install

    start_hint = (
        "  voiceio is running and will start automatically on login."
        if autostart
        else f"  Start voiceio:\n    {CYAN}voiceio run{RESET}"
    )
    if autostart and login_line:
        start_hint = ("  voiceio is running. Your desktop doesn't start it at login by itself:\n"
                      f"  add this to its startup commands:\n    {CYAN}{login_line}{RESET}")
    from voiceio import telemetry
    sent = ("No telemetry except the anonymous weekly count you allowed."
            if telemetry.ENDPOINT_LIVE and telemetry.setting() is True else "Zero telemetry.")
    path_note = ""
    if not shutil.which("voiceio"):
        first = "Run pipx ensurepath, then restart" if _is_pipx_install() else "Restart"
        path_note = f"  {YELLOW}ℹ{RESET}  {first} your terminal so 'voiceio' is on PATH.\n\n"

    print(f"""
{GREEN}{'━' * 54}{RESET}
{BOLD}  You're ready.{RESET}  {DIM}Speak → text, locally and instantly.{RESET}

{path_note}{start_hint}

  {BOLD}Try it now:{RESET} open a text editor or a chat box, click into it,
  press {BOLD}{hotkey}{RESET}, then say
    {CYAN}"{_FIRST_SENTENCE}"{RESET}
  {DIM}Press {hotkey} again when you're done. The text appears at your cursor.{RESET}

  {DIM}Want the full tour?{RESET}  {CYAN}voiceio demo{RESET}
  {DIM}Other commands:{RESET}     {CYAN}voiceio doctor --live{RESET} · {CYAN}voiceio corrections{RESET} · {CYAN}voiceio history{RESET}

  {DIM}Your data lives in {CONFIG_DIR} and {LOG_DIR} —
  plain local files you own. {sent}{RESET}
  {DIM}Config: {CONFIG_PATH}   Logs: {LOG_PATH}{RESET}
{GREEN}{'━' * 54}{RESET}
""")
