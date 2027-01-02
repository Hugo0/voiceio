"""Tests for setup: config merge, preflight, and non-interactive setup."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import os
import sys

import pytest

import voiceio.config as config
from voiceio.setup import configfile, noninteractive
from voiceio.setup.hotkey import _wm_bind_lines
from voiceio import platform as plat


@pytest.fixture
def cfg_paths(tmp_path, monkeypatch):
    """Point config + setup at a throwaway config.toml."""
    cfg_dir = tmp_path / "config"
    cfg_path = cfg_dir / "config.toml"
    for mod, name, val in [
        (config, "CONFIG_DIR", cfg_dir), (config, "CONFIG_PATH", cfg_path),
        (configfile, "CONFIG_DIR", cfg_dir), (configfile, "CONFIG_PATH", cfg_path),
        (noninteractive, "CONFIG_PATH", cfg_path),
    ]:
        monkeypatch.setattr(mod, name, val)
    return cfg_path


# ── Config merge preserves keys / secrets ────────────────────────────────

def test_write_config_preserves_secret_when_no_new_key(cfg_paths):
    cfg_paths.parent.mkdir(parents=True)
    cfg_paths.write_text(
        '[autocorrect]\napi_key = "SECRET"\nmodel = "custom/model"\n'
        '[audio]\ndevice = "hw:1"\n'
        '[unknown]\nkept = 7\n'
    )
    configfile._write_config(
        model="base", language="es", hotkey="alt+v", method="auto",
        streaming=True, backend="evdev", quiet=True,
    )
    raw = configfile._load_raw_config()
    # Wizard-owned keys updated
    assert raw["model"]["name"] == "base"
    assert raw["model"]["language"] == "es"
    assert raw["hotkey"]["key"] == "alt+v"
    # Secret + hand-edited + unknown keys preserved verbatim
    assert raw["cloud"]["api_key"] == "SECRET"
    assert raw["cloud"]["model"] == "custom/model"
    assert raw["audio"]["device"] == "hw:1"
    assert raw["unknown"]["kept"] == 7


def test_write_config_sets_api_key_when_provided(cfg_paths):
    configfile._write_config(
        model="small", language="en", hotkey="ctrl+alt+v", method="auto",
        streaming=True, backend="evdev",
        cloud_api_key="NEWKEY", cloud_base_url="https://x/api",
        cloud_model="m/n", quiet=True,
    )
    raw = configfile._load_raw_config()
    assert raw["cloud"]["api_key"] == "NEWKEY"
    assert raw["cloud"]["base_url"] == "https://x/api"


@pytest.mark.parametrize("key,name,url", [
    ("sk-or-abc", "OpenRouter", "https://openrouter.ai/api/v1"),
    ("sk-tr-abc", "TrustedRouter", "https://api.trustedrouter.com/v1"),
    ("sk-proj-abc", "OpenAI", "https://api.openai.com/v1"),
    ("sk-ant-abc", "Anthropic", "https://api.anthropic.com/v1"),
    ("aiapi_abc", "AI API (aiapi.network)", "https://api.aiapi.network/v1"),
])
def test_wizard_sends_a_pasted_key_to_its_own_provider(cfg_paths, monkeypatch, capsys, key, name, url):
    from voiceio import llm_api
    from voiceio.setup import steps
    checked = []
    monkeypatch.setattr(steps, "_ask_choice", lambda options, default=0: 1)
    monkeypatch.setattr(steps, "_ask", lambda *a, **k: key)
    monkeypatch.setattr(steps, "_record_cloud_consent", lambda: None)
    monkeypatch.setattr(llm_api, "check_api_key", lambda cfg: checked.append(cfg) or True)
    state = steps.SetupState(checks={})
    steps._choose_cloud(state)
    assert [(c.api_key, c.base_url) for c in checked] == [(key, url)]
    assert (state.cloud_api_key, state.cloud_base_url) == (key, url)
    assert state.config_kwargs()["postcorrect_enabled"] is True
    assert f"Detected: {name}" in capsys.readouterr().out


@pytest.mark.parametrize("choices,typed,sent_to", [
    ([1, 0], ["gsk_abc"], None),                                        # skip
    ([1, 1], ["gsk_abc"], ("https://openrouter.ai/api/v1", "google/gemini-2.5-flash-lite")),
    ([1, 2], ["gsk_abc", "https://api.example.com/v1/", "some-model"],
     ("https://api.example.com/v1", "some-model")),
    ([1, 2], ["gsk_abc", "http://api.example.com/v1", "https://[broken", "api.example.com", ""], None),
    ([1, 2], ["gsk_abc", "http://localhost:4000/v1", "m"], ("http://localhost:4000/v1", "m")),
    ([1, 2], ["gsk_abc", "https://api.example.com/v1", ""], None),      # no model
])
def test_wizard_asks_whose_key_it_is_before_sending_it(cfg_paths, monkeypatch, choices, typed, sent_to):
    """A key without a known start went to OpenRouter, whoever it belonged to."""
    from voiceio import llm_api
    from voiceio.setup import steps
    checked, consent = [], []
    choices, typed = iter(choices), iter(typed)
    monkeypatch.setattr(steps, "_ask_choice", lambda options, default=0: next(choices))
    monkeypatch.setattr(steps, "_ask", lambda *a, **k: next(typed))
    monkeypatch.setattr(steps, "_record_cloud_consent", lambda: consent.append(1))
    monkeypatch.setattr(llm_api, "check_api_key", lambda cfg: checked.append(cfg) or True)
    state = steps.SetupState(checks={})
    steps._choose_cloud(state)
    assert [(c.base_url, c.model) for c in checked] == ([sent_to] if sent_to else [])
    assert (state.cloud_base_url, state.cloud_model) == (sent_to or ("", ""))
    assert state.cloud_api_key == ("gsk_abc" if sent_to else "")
    assert state.config_kwargs()["postcorrect_enabled"] is (True if sent_to else None)
    assert len(consent) == (1 if sent_to else 0)
    assert next(typed, None) is None and next(choices, None) is None


@pytest.mark.parametrize("key,url", [
    ("sk-or-abc", "https://openrouter.ai/api/v1"),
    ("sk-tr-abc", "https://api.trustedrouter.com/v1"),
    ("sk-ant-abc", "https://api.anthropic.com/v1"),
    ("aiapi_abc", "https://api.aiapi.network/v1"),
    ("other", "https://openrouter.ai/api/v1"),
])
def test_write_config_finds_the_endpoint_of_a_key_given_alone(cfg_paths, key, url):
    configfile._write_config(
        model="small", language="en", hotkey="ctrl+alt+v", method="auto",
        streaming=True, backend="evdev", cloud_api_key=key, quiet=True,
    )
    assert configfile._load_raw_config()["cloud"]["base_url"] == url


@pytest.mark.parametrize("before,said,after", [
    (None, None, None), (None, True, True), (True, None, True), (True, False, False),
])
def test_correction_is_switched_only_when_the_user_was_asked(cfg_paths, before, said, after):
    """Setup saved the key and left the correction off."""
    if before is not None:
        cfg_paths.parent.mkdir(parents=True, exist_ok=True)
        cfg_paths.write_text(f"[postcorrect]\nenabled = {str(before).lower()}\n")
    configfile._write_config(
        model="small", language="en", hotkey="ctrl+alt+v", method="auto",
        streaming=True, backend="evdev", postcorrect_enabled=said, quiet=True,
    )
    assert configfile._load_raw_config().get("postcorrect", {}).get("enabled") is after


def test_write_config_roundtrips_through_loader(cfg_paths):
    configfile._write_config(
        model="tiny", language="fr", hotkey="ctrl+shift+v", method="auto",
        streaming=False, backend="socket", voice_input_prefix="[voice]",
        quiet=True,
    )
    loaded = config.load(cfg_paths)
    assert loaded.model.name == "tiny"
    assert loaded.output.streaming is False
    assert loaded.output.voice_input_prefix == "[voice]"


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions only")
def test_write_config_restricts_permissions(cfg_paths):
    configfile._write_config(
        model="small", language="en", hotkey="ctrl+alt+v", method="auto",
        streaming=True, backend="evdev", quiet=True,
    )
    assert oct(os.stat(cfg_paths).st_mode)[-3:] == "600"


# ── TOML serializer round-trips ──────────────────────────────────────────

def test_dump_toml_types():
    out = configfile._dump_toml({
        "s": {"str": "hi", "b": True, "i": 3, "f": 1.5, "lst": ["a", "b"]},
    })
    import tomllib
    parsed = tomllib.loads(out)
    assert parsed["s"] == {"str": "hi", "b": True, "i": 3, "f": 1.5, "lst": ["a", "b"]}


def test_dump_toml_escapes_quotes():
    out = configfile._dump_toml({"s": {"k": 'a"b\\c'}})
    import tomllib
    assert tomllib.loads(out)["s"]["k"] == 'a"b\\c'


# ── Preflight: package lists per distro + missing detection ──────────────

@pytest.mark.parametrize("mgr,expected", [
    ("apt", "sudo apt install build-essential python3-dev portaudio19-dev ibus gir1.2-ibus-1.0 python3-gi"),
    ("dnf", "sudo dnf install gcc gcc-c++ make python3-devel portaudio-devel ibus ibus-libs python3-gobject"),
    ("pacman", "sudo pacman -S base-devel portaudio ibus python-gobject"),
    ("emerge", "sudo emerge --ask sys-devel/gcc media-libs/portaudio app-i18n/ibus dev-python/pygobject"),
])
def test_system_deps_install_cmd_per_distro(mgr, expected):
    with patch("voiceio.platform._detect_pkg_manager", return_value=mgr):
        assert plat.system_deps_install_cmd(["compiler", "portaudio", "ibus"]) == expected


def test_system_deps_install_cmd_subset():
    with patch("voiceio.platform._detect_pkg_manager", return_value="apt"):
        assert plat.system_deps_install_cmd(["portaudio"]) == "sudo apt install portaudio19-dev"


def test_check_system_deps_reports_missing():
    with patch("voiceio.platform._detect_os", return_value="linux"), \
         patch.dict(plat._DEP_PROBES, {
             "compiler": lambda: True,
             "portaudio": lambda: False,
             "ibus": lambda: False,
         }):
        assert plat.check_system_deps() == ["portaudio", "ibus"]


def test_gentoo_hints_use_atoms():
    with patch("voiceio.platform._detect_pkg_manager", return_value="emerge"):
        assert plat.pkg_install("gir1.2-ibus-1.0", "python3-gi") == \
            "sudo emerge --ask app-i18n/ibus dev-python/pygobject"
        assert plat.pkg_install("xdotool", "xclip") == "sudo emerge --ask x11-misc/xdotool x11-misc/xclip"
        assert plat.pkg_install("wtype") == "sudo emerge --ask gui-apps/wtype"
        assert plat.pkg_install("ydotool") == "sudo emerge --ask ydotool"  # emerge resolves it


def test_gentoo_is_detected_by_emerge(monkeypatch):
    plat._detect_pkg_manager.cache_clear()
    monkeypatch.setattr(plat, "is_nixos", lambda: False)
    monkeypatch.setattr(plat.shutil, "which", lambda b: "/usr/bin/emerge" if b == "emerge" else None)
    try:
        assert plat._detect_pkg_manager() == "emerge"
    finally:
        plat._detect_pkg_manager.cache_clear()


def test_missing_sounddevice_is_not_missing_portaudio(monkeypatch):
    """`uvx python-voiceio` (no [desktop]) has no sounddevice: that is the
    extra, not the system library, when the library is installed."""
    import builtins
    real_import = builtins.__import__

    def no_sounddevice(name, *a, **k):
        if name == "sounddevice":
            raise ImportError("No module named 'sounddevice'")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_sounddevice)
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)

    monkeypatch.setattr(plat, "_portaudio_lib_present", lambda: True)
    assert plat._probe_portaudio()
    problem = plat.audio_problem()
    assert "sounddevice is not installed" in problem and "[desktop,sherpa]" in problem
    assert "PortAudio" not in problem
    monkeypatch.setattr(plat, "_portaudio_lib_present", lambda: False)
    assert not plat._probe_portaudio()  # both missing: still list the system dep


def test_portaudio_library_missing_is_a_system_dep(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_lib(name, *a, **k):
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_lib)
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setattr(plat, "_detect_pkg_manager", lambda: "emerge")
    assert not plat._probe_portaudio()
    assert plat.audio_problem() == ("PortAudio library not found — install: "
                                    "sudo emerge --ask media-libs/portaudio")


def test_desktop_hint_under_uvx_names_the_extra(monkeypatch, tmp_path):
    cache = tmp_path / "uv"
    (cache / "archive-v0" / "h").mkdir(parents=True)
    monkeypatch.setenv("UV_CACHE_DIR", str(cache))
    monkeypatch.setattr(sys, "prefix", str(cache / "archive-v0" / "h"))
    hint = plat.desktop_dep_hint("sounddevice")
    assert "uvx 'python-voiceio[desktop,sherpa]'" in hint and "uv tool install" in hint


def test_check_system_deps_empty_on_non_linux():
    with patch("voiceio.platform._detect_os", return_value="darwin"):
        assert plat.check_system_deps() == []


# ── Non-interactive setup ────────────────────────────────────────────────

_LINUX_CHECKS = {
    "is_windows": False, "is_mac": False, "is_linux": True,
    "display": "wayland", "audio": True, "audio_devices": [object()],
    "pynput": False, "xdotool": True, "xclip": False, "ydotool": False,
    "wtype": False, "ibus": False, "ibus_gi": False, "cuda": False,
    "evdev_access": True,
}


def _patch_noninteractive(monkeypatch):
    """Mock the heavy/side-effecting steps of non-interactive setup."""
    monkeypatch.setattr(noninteractive, "_check_system", lambda: dict(_LINUX_CHECKS))
    monkeypatch.setattr(noninteractive, "_download_model", lambda name, language=None: True)
    monkeypatch.setattr("voiceio.tray.probe_availability", lambda: (False, "", ""))
    monkeypatch.setattr("voiceio.platform.check_system_deps", lambda: [])
    monkeypatch.setattr("voiceio.service.has_systemd", lambda: False)
    monkeypatch.setattr("voiceio.service.install_service", lambda: False)
    # Loads a real model (10 s) where one is on disk; test_selftest.py covers it.
    monkeypatch.setattr("voiceio.selftest.after_setup", lambda **kw: _selftest_result(True, True))


def test_noninteractive_defaults_no_tty(cfg_paths, monkeypatch, capsys):
    _patch_noninteractive(monkeypatch)
    code = noninteractive.run_setup_noninteractive({})
    assert code == 0
    out = capsys.readouterr().out
    assert "[voiceio-setup] step=done status=ok" in out
    loaded = config.load(cfg_paths)
    assert loaded.model.name == "small"       # default
    assert loaded.hotkey.key == "ctrl+alt+v"  # default
    assert loaded.hotkey.backend == "evdev"   # from evdev_access


@pytest.mark.parametrize("starts, code", [(True, 0), (False, 8)])
def test_noninteractive_is_only_done_when_the_service_runs(cfg_paths, monkeypatch, capsys, starts, code):
    _patch_noninteractive(monkeypatch)
    monkeypatch.setattr("voiceio.service.has_systemd", lambda: True)
    monkeypatch.setattr("voiceio.service.install_service", lambda: True)
    monkeypatch.setattr("voiceio.service.restart_service", lambda: starts)
    assert noninteractive.run_setup_noninteractive({}) == code
    assert ("step=done status=ok" in capsys.readouterr().out) is starts


def test_noninteractive_answers_applied(cfg_paths, monkeypatch):
    _patch_noninteractive(monkeypatch)
    code = noninteractive.run_setup_noninteractive({
        "model": "base", "language": "de", "hotkey": "alt+v",
        "tts_enabled": False, "voice_input_prefix": "[v]",
    })
    assert code == 0
    loaded = config.load(cfg_paths)
    assert loaded.model.name == "base"
    assert loaded.model.language == "de"
    assert loaded.hotkey.key == "alt+v"
    assert loaded.tts.enabled is False
    assert loaded.output.voice_input_prefix == "[v]"


def test_noninteractive_installs_and_starts_the_launch_agent_on_mac(cfg_paths, monkeypatch, capsys):
    _patch_noninteractive(monkeypatch)
    mac = dict(_LINUX_CHECKS, is_mac=True, is_linux=False, display="darwin", pynput=True)
    monkeypatch.setattr(noninteractive, "_check_system", lambda: mac)
    calls = []
    monkeypatch.setattr("voiceio.service.install_service", lambda: calls.append("install") or True)
    monkeypatch.setattr("voiceio.service.restart_service", lambda: calls.append("restart") or True)
    assert noninteractive.run_setup_noninteractive({}) == 0
    assert calls == ["install", "restart"]
    assert "step=service status=installed" in capsys.readouterr().out


@pytest.mark.parametrize("installed", [True, False])
def test_wizard_installs_the_launch_agent_on_mac(monkeypatch, capsys, installed):
    from voiceio.setup import steps
    monkeypatch.setattr("voiceio.service.install_service", lambda: installed)
    monkeypatch.setattr("voiceio.service.has_systemd", lambda: pytest.fail("asked for systemd"))
    state = steps.SetupState()
    state.checks = {"is_windows": False, "is_mac": True, "is_linux": False}
    steps._install_autostart(state)
    assert state.autostart is installed
    out = capsys.readouterr().out
    assert ("launchd agent installed" if installed else "Could not install the launchd agent") in out


def _app_missing_accessibility(monkeypatch):
    from voiceio import macos_launcher
    from voiceio.macos_launcher import LauncherStatus, Permission
    monkeypatch.setattr(macos_launcher, "status", lambda: LauncherStatus(
        permissions=[Permission("Accessibility", False), Permission("Input Monitoring", True),
                     Permission("Microphone", None)]))


def _selftest_result(model_ok, transcribe_ok=None):
    from voiceio.selftest import Result, Stage
    stages = [] if model_ok == "crash" else [Stage("model", model_ok, "x")]
    if transcribe_ok is not None:
        stages.append(Stage("transcribe", transcribe_ok, "x"))
    return Result(stages, skipped="not downloaded" if model_ok is None else "")


@pytest.mark.parametrize("selftest, started", [
    (lambda: _selftest_result(True, True), True),
    (lambda: _selftest_result(True, False), True),   # loaded offline: no fetch
    (lambda: _selftest_result(False), False),        # e.g. a missing processor file
    (lambda: _selftest_result(None), False),         # skipped: not on disk
    (lambda: _selftest_result("crash"), False),
    (lambda: None, False),
])
def test_noninteractive_without_downloads_needs_an_offline_load_to_start(
        cfg_paths, monkeypatch, capsys, selftest, started):
    """review: download_model=false starts (and enables at login) the daemon
    only after the selftest loaded the model offline."""
    _patch_noninteractive(monkeypatch)
    monkeypatch.setattr(noninteractive, "_download_model", lambda *a, **k: pytest.fail("downloaded"))
    monkeypatch.setattr("voiceio.service.has_systemd", lambda: True)
    calls = []
    monkeypatch.setattr("voiceio.service.install_service",
                        lambda: calls.append("install") or True)
    monkeypatch.setattr("voiceio.service.restart_service", lambda: calls.append("restart") or True)
    result = selftest()
    monkeypatch.setattr("voiceio.selftest.after_setup", lambda **kw: result)
    assert noninteractive.run_setup_noninteractive({"download_model": False}) == 0
    out = capsys.readouterr().out
    assert calls == (["install", "restart"] if started else [])
    if not started:
        assert "step=service status=not-started" in out
        assert "voiceio models use small" in out and "voiceio service install" in out


def test_noninteractive_with_downloads_still_starts_the_service(cfg_paths, monkeypatch):
    _patch_noninteractive(monkeypatch)
    monkeypatch.setattr("voiceio.service.has_systemd", lambda: True)
    monkeypatch.setattr("voiceio.service.install_service", lambda: True)
    calls = []
    monkeypatch.setattr("voiceio.service.restart_service", lambda: calls.append("restart") or True)
    monkeypatch.setattr("voiceio.selftest.model_downloaded",
                        lambda name: pytest.fail("checked the cache"))
    monkeypatch.setattr("voiceio.selftest.after_setup", lambda **kw: None)
    assert noninteractive.run_setup_noninteractive({}) == 0
    assert calls == ["restart"]


def test_noninteractive_on_mac_waits_for_the_app_permissions(cfg_paths, monkeypatch, capsys):
    _patch_noninteractive(monkeypatch)
    mac = dict(_LINUX_CHECKS, is_mac=True, is_linux=False, display="darwin", pynput=True)
    monkeypatch.setattr(noninteractive, "_check_system", lambda: mac)
    monkeypatch.setattr("voiceio.service.install_service", lambda: True)
    monkeypatch.setattr("voiceio.service.restart_service", lambda: pytest.fail("started"))
    _app_missing_accessibility(monkeypatch)
    assert noninteractive.run_setup_noninteractive({}) == 0
    assert "step=permissions status=missing" in capsys.readouterr().out


def test_wizard_on_mac_lists_the_app_permissions_and_does_not_start(monkeypatch, capsys):
    from voiceio.setup import steps
    monkeypatch.setattr("voiceio.service.install_service", lambda: True)
    _app_missing_accessibility(monkeypatch)
    state = steps.SetupState()
    state.checks = {"is_windows": False, "is_mac": True, "is_linux": False}
    steps._install_autostart(state)
    assert state.autostart and "Accessibility" in state.app_missing
    out = capsys.readouterr().out
    assert "Privacy_Accessibility" in out and "voiceio service restart" in out


def test_noninteractive_rejects_unknown_key(cfg_paths, monkeypatch, capsys):
    _patch_noninteractive(monkeypatch)
    code = noninteractive.run_setup_noninteractive({"bogus": 1})
    assert code == 2
    assert "unknown answer keys" in capsys.readouterr().out


@pytest.mark.parametrize("key", sorted(noninteractive._YES_NO))
@pytest.mark.parametrize("value", ["false", "no", 0, None])
def test_a_yes_or_no_answer_must_be_a_real_boolean(monkeypatch, capsys, key, value):
    """bool("false") is True: "retain_audio": "false" kept every recording."""
    monkeypatch.setattr(noninteractive, "_write_config", lambda **k: pytest.fail("wrote"))
    assert noninteractive.run_setup_noninteractive({key: value}) == 2
    assert f"{key} must be true or false" in capsys.readouterr().out


def test_noninteractive_rejects_invalid_model(cfg_paths, monkeypatch, capsys):
    _patch_noninteractive(monkeypatch)
    code = noninteractive.run_setup_noninteractive({"model": "gigantic"})
    assert code == 2
    assert "invalid model" in capsys.readouterr().out


def test_noninteractive_fails_without_microphone(cfg_paths, monkeypatch, capsys):
    _patch_noninteractive(monkeypatch)
    no_audio = dict(_LINUX_CHECKS, audio=False, audio_devices=[])
    monkeypatch.setattr(noninteractive, "_check_system", lambda: no_audio)
    code = noninteractive.run_setup_noninteractive({})
    assert code == 5
    assert "microphone" in capsys.readouterr().out


def test_noninteractive_headless_writes_config_and_skips_heavy_steps(
        cfg_paths, monkeypatch, capsys):
    """Unusable system (no mic, no typer) still gets a valid config, the
    documented exit code, and no model download / service install."""
    _patch_noninteractive(monkeypatch)
    headless = dict(_LINUX_CHECKS, audio=False, audio_devices=[], xdotool=False)
    monkeypatch.setattr(noninteractive, "_check_system", lambda: headless)
    monkeypatch.setattr(noninteractive, "_download_model",
                        lambda name, language=None: pytest.fail("model download must be skipped"))
    code = noninteractive.run_setup_noninteractive({})
    assert code == 5  # first failure (audio) wins
    out = capsys.readouterr().out
    assert "step=config status=written" in out
    assert "step=model" in out and "status=skipped" in out
    loaded = config.load(cfg_paths)
    assert loaded.model.name == "small"
    assert loaded.hotkey.key == "ctrl+alt+v"


def test_noninteractive_fails_on_model_download(cfg_paths, monkeypatch, capsys):
    _patch_noninteractive(monkeypatch)
    monkeypatch.setattr(noninteractive, "_download_model", lambda name, language=None: False)
    code = noninteractive.run_setup_noninteractive({})
    assert code == 7
    assert "download" in capsys.readouterr().out.lower()


@pytest.mark.parametrize("hotkey,lua,hypr,sway", [
    ("ctrl+alt+v", 'hl.bind("CTRL + ALT + V", hl.dsp.exec_cmd("voiceio toggle"))',
     "bind = CTRL ALT, V, exec, voiceio toggle",
     "bindsym Ctrl+Alt+v exec voiceio toggle"),
    ("super+shift+d", 'hl.bind("SUPER + SHIFT + D", hl.dsp.exec_cmd("voiceio toggle"))',
     "bind = SUPER SHIFT, D, exec, voiceio toggle",
     "bindsym Mod4+Shift+d exec voiceio toggle"),
])
def test_wm_bind_lines_use_chosen_hotkey(hotkey, lua, hypr, sway):
    assert dict(_wm_bind_lines(hotkey)) == {
        "hyprland.lua": lua, "hyprland.conf": hypr, "i3/sway": sway}


def test_write_config_with_api_key_records_consent_and_is_private(tmp_path, monkeypatch):
    """Regression: wizard called record_consent() positionally → TypeError."""
    import stat
    import voiceio.consent as consent
    monkeypatch.setattr(configfile, "CONFIG_PATH", config.CONFIG_PATH)
    configfile._write_config(
        model="small", language="en", hotkey="ctrl+alt+v", method="auto",
        streaming=True, backend="auto", cloud_api_key="sk-test", quiet=True,
    )
    configfile._record_cloud_consent()
    assert consent.has_cloud_consent()
    assert stat.S_IMODE(config.CONFIG_PATH.stat().st_mode) == 0o600


def test_retention_is_written_only_when_asked(cfg_paths):
    from voiceio import config
    kw = dict(model="small", language="en", hotkey="ctrl+alt+v", method="auto",
              streaming=True, backend="auto", quiet=True)
    configfile._write_config(**kw)
    assert "retain_audio" not in configfile._load_raw_config().get("data", {})
    assert config.load(cfg_paths).data.retain_audio is False      # off unless chosen
    configfile._write_config(**kw, retain_audio=True)
    assert config.load(cfg_paths).data.retain_audio is True


def test_setup_asks_about_recordings_but_does_not_offer_training(monkeypatch):
    """On public voices, weekly training did not make a model hear better."""
    from voiceio import service, telemetry
    from voiceio.setup import steps
    asked = []
    monkeypatch.setattr(steps, "_ask_yn", lambda q, default=True: asked.append(q) or True)
    monkeypatch.setattr(service, "install_learn_timer", lambda: pytest.fail("switched on"))
    monkeypatch.setattr(telemetry, "offer", lambda: None)
    for name in ("_write_config", "_setup_desktop_shortcut", "_install_autostart"):
        monkeypatch.setattr(steps, name, lambda *a, **kw: None)
    monkeypatch.setattr(steps, "_verify_hotkey", lambda state: True)
    monkeypatch.setattr(steps.SetupState, "config_kwargs", lambda self: {})
    state = steps.SetupState(checks={"is_linux": True})
    steps._step_finalize(state)
    assert asked == ["Keep recordings of your dictations?"] and state.retain_audio is True


@pytest.mark.parametrize("kind,said", [
    ("pipx", "pipx install --force"), ("uv-tool", "uv tool install --force"),
    ("deb", "can't add them"), ("aur", "can't add them"), ("source", "pip install")])
def test_the_training_hint_fits_the_install(monkeypatch, kind, said):
    from voiceio.cli import upgrade
    from voiceio.learn import train
    monkeypatch.setattr(upgrade, "detect_install",
                        lambda: upgrade.InstallMethod(kind, None, ""))
    assert said in train.train_hint()


# ── root commands with no terminal (agent, launcher, GUI) ────────────

def _tools(monkeypatch, *names):
    """Only these privilege tools are on PATH; not running as root."""
    monkeypatch.setattr(plat, "_is_root", lambda: False)
    monkeypatch.setattr(plat.shutil, "which",
                        lambda name: f"/usr/bin/{name}" if name in names else None)


def _no_terminal(monkeypatch, *, sudo_cached=False, pkexec=True, display=True,
                 sudo=True, doas=False, doas_cached=False):
    monkeypatch.setattr(plat, "_has_tty", lambda: False)
    monkeypatch.setattr(plat, "_sudo_without_password", lambda: sudo_cached)
    monkeypatch.setattr(plat, "_doas_without_password", lambda: doas_cached)
    _tools(monkeypatch, *[n for n, on in (("sudo", sudo), ("doas", doas),
                                          ("pkexec", pkexec)) if on])
    monkeypatch.delenv("DISPLAY", raising=False)
    if display:
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    else:
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)


def test_privileged_argv_unchanged_with_a_terminal(monkeypatch):
    monkeypatch.setattr(plat, "_has_tty", lambda: True)
    _tools(monkeypatch, "sudo", "doas", "pkexec")
    argv = ["sudo", "apt", "install", "ibus"]
    assert plat.privileged_argv(argv) == argv


def test_privileged_argv_leaves_unprivileged_commands_alone(monkeypatch):
    _no_terminal(monkeypatch, pkexec=False)
    assert plat.privileged_argv(["brew", "install", "x"]) == ["brew", "install", "x"]


def test_privileged_argv_uses_pkexec_without_a_terminal(monkeypatch):
    _no_terminal(monkeypatch)
    assert plat.privileged_argv(["sudo", "apt", "install", "ibus", "gcc"]) == [
        "pkexec", "apt", "install", "-y", "ibus", "gcc"]
    assert plat.privileged_argv(["sudo", "pacman", "-S", "ibus"]) == [
        "pkexec", "pacman", "-S", "--noconfirm", "ibus"]


def test_privileged_argv_runs_shell_scripts_with_inner_sudo_under_pkexec(monkeypatch):
    _no_terminal(monkeypatch)
    script = ["sh", "-c", "printf x | sudo tee /etc/udev/rules.d/r > /dev/null"]
    assert plat.privileged_argv(script) == ["pkexec", *script]


def test_privileged_argv_drops_emerge_ask_without_a_terminal(monkeypatch):
    _no_terminal(monkeypatch)
    assert plat.privileged_argv(["sudo", "emerge", "--ask", "media-libs/portaudio"]) == [
        "pkexec", "emerge", "media-libs/portaudio"]
    monkeypatch.setattr(plat, "_has_tty", lambda: True)
    assert plat.privileged_argv(["sudo", "emerge", "--ask", "x"]) == ["sudo", "emerge", "--ask", "x"]
    _tools(monkeypatch, "doas")
    assert plat.privileged_argv(["sudo", "emerge", "--ask", "x"]) == ["doas", "emerge", "--ask", "x"]


def test_privileged_argv_prefers_cached_sudo(monkeypatch):
    _no_terminal(monkeypatch, sudo_cached=True)
    assert plat.privileged_argv(["sudo", "apt", "install", "x"]) == [
        "sudo", "-n", "apt", "install", "-y", "x"]


def test_privileged_argv_uses_doas_with_a_terminal_when_no_sudo(monkeypatch):
    monkeypatch.setattr(plat, "_has_tty", lambda: True)
    _tools(monkeypatch, "doas", "pkexec")
    assert plat.privileged_argv(["sudo", "apt", "install", "x"]) == ["doas", "apt", "install", "x"]
    _tools(monkeypatch, "sudo", "doas")
    assert plat.privileged_argv(["sudo", "apt", "install", "x"]) == ["sudo", "apt", "install", "x"]


def test_privileged_argv_runs_the_udev_fix_under_doas(monkeypatch):
    from voiceio.hotkeys.evdev import uaccess_install_cmd
    monkeypatch.setattr(plat, "_has_tty", lambda: True)
    _tools(monkeypatch, "doas")
    cmd = uaccess_install_cmd()
    argv = plat.privileged_argv(cmd)
    assert argv == ["doas", *cmd[1:]]
    assert "sudo" not in " ".join(argv)   # the script itself never calls sudo


def test_privileged_argv_without_terminal_order_is_sudo_doas_pkexec(monkeypatch):
    argv = ["sudo", "apt", "install", "x"]
    _no_terminal(monkeypatch, sudo_cached=True, doas=True, doas_cached=True)
    assert plat.privileged_argv(argv) == ["sudo", "-n", "apt", "install", "-y", "x"]
    _no_terminal(monkeypatch, sudo_cached=False, doas=True, doas_cached=True)
    assert plat.privileged_argv(argv) == ["doas", "-n", "apt", "install", "-y", "x"]
    _no_terminal(monkeypatch, sudo=False, doas=True, doas_cached=True)
    assert plat.privileged_argv(argv) == ["doas", "-n", "apt", "install", "-y", "x"]
    _no_terminal(monkeypatch, doas=True, doas_cached=False)
    assert plat.privileged_argv(argv) == ["pkexec", "apt", "install", "-y", "x"]


def test_privileged_argv_as_root_drops_sudo(monkeypatch):
    _tools(monkeypatch)
    monkeypatch.setattr(plat, "_is_root", lambda: True)
    assert plat.privileged_argv(["sudo", "udevadm", "trigger"]) == ["udevadm", "trigger"]


def test_privileged_argv_none_without_any_tool(monkeypatch, capsys):
    from voiceio.cli import doctor
    from voiceio.hotkeys.evdev import uaccess_install_cmd
    monkeypatch.setattr(plat, "_has_tty", lambda: True)
    _tools(monkeypatch)
    cmd = uaccess_install_cmd()
    assert plat.privileged_argv(cmd) is None
    msg = plat.privilege_unavailable_message(cmd)
    assert "as root" in msg and "su" in msg
    assert "sudo" not in msg.split("\n", 1)[1]   # the command to paste in a root shell
    assert "mkdir -p /etc/udev/rules.d" in msg
    # doctor --fix prints that instead of running anything
    ran = []
    monkeypatch.setattr("subprocess.run", lambda *a, **k: ran.append(a))
    monkeypatch.setattr(doctor, "_confirm_privileged", lambda d, c: True)
    assert doctor._run_privileged("Fix evdev", cmd, 5) is False
    assert ran == [] and "as root" in capsys.readouterr().out


def test_as_root_command_strips_sudo():
    assert plat.as_root_command(["sudo", "emerge", "--ask", "x"]) == "emerge --ask x"
    assert plat.as_root_command(["sh", "-c", "a | sudo tee f && sudo -n b"]) == "sh -c 'a | tee f && b'"


@pytest.mark.parametrize("pkexec,display", [(False, True), (True, False)])
def test_privileged_argv_gives_up_without_pkexec_or_desktop(monkeypatch, pkexec, display):
    _no_terminal(monkeypatch, pkexec=pkexec, display=display)
    assert plat.privileged_argv(["sudo", "apt", "install", "x"]) is None


def test_noninteractive_install_deps_without_terminal_prints_command(cfg_paths, monkeypatch, capsys):
    _patch_noninteractive(monkeypatch)
    monkeypatch.setattr("voiceio.platform.check_system_deps", lambda: ["portaudio"])
    monkeypatch.setattr(plat, "system_deps_install_cmd", lambda keys: "sudo apt install libportaudio2")
    monkeypatch.setattr(plat, "privileged_argv", lambda argv: None)
    ran = []
    monkeypatch.setattr(noninteractive.subprocess, "run", lambda *a, **k: ran.append(a))
    code = noninteractive.run_setup_noninteractive({}, install_deps=True)
    assert code == 4
    assert ran == []
    assert "sudo apt install libportaudio2" in capsys.readouterr().out


def test_noninteractive_install_deps_runs_pkexec_argv(cfg_paths, monkeypatch):
    _patch_noninteractive(monkeypatch)
    state = {"missing": ["portaudio"]}
    monkeypatch.setattr("voiceio.platform.check_system_deps", lambda: state["missing"])
    monkeypatch.setattr(plat, "system_deps_install_cmd", lambda keys: "sudo apt install libportaudio2")
    _no_terminal(monkeypatch)
    ran = []

    class _Done:
        returncode = 0

    def fake_run(argv, **kw):
        ran.append(argv)
        state["missing"] = []
        return _Done()

    monkeypatch.setattr(noninteractive.subprocess, "run", fake_run)
    assert noninteractive.run_setup_noninteractive({}, install_deps=True) == 0
    assert ran == [["pkexec", "apt", "install", "-y", "libportaudio2"]]


def test_doctor_privileged_fix_asks_first_and_never_runs_when_declined(monkeypatch):
    from voiceio.cli import doctor
    ran = []
    monkeypatch.setattr("subprocess.run", lambda *a, **k: ran.append(a))
    monkeypatch.setattr(doctor, "_confirm_privileged", lambda d, c: False)
    assert doctor._run_privileged("Fix x", ["sudo", "true"], 5) is None
    assert ran == []


def test_doctor_privileged_fix_without_terminal_prints_command(monkeypatch, capsys):
    from voiceio.cli import doctor
    ran = []
    monkeypatch.setattr("subprocess.run", lambda *a, **k: ran.append(a))
    monkeypatch.setattr(doctor, "_confirm_privileged", lambda d, c: True)
    monkeypatch.setattr(plat, "privileged_argv", lambda argv: None)
    assert doctor._run_privileged("Fix x", ["sudo", "udevadm", "trigger"], 5) is False
    assert ran == []
    assert "sudo udevadm trigger" in capsys.readouterr().out


def test_wizard_names_the_missing_extra_not_a_missing_mic(capsys):
    from voiceio.setup import steps
    state = steps.SetupState()
    state.checks = {"audio": False, "audio_devices": [], "is_windows": False, "is_mac": False,
                    "audio_reason": plat.desktop_dep_hint("sounddevice")}
    with pytest.raises(SystemExit):
        steps._require_mic_and_typer(state)
    out = capsys.readouterr().out
    assert "sounddevice is not installed" in out and "No microphone" not in out


def test_probe_ibus_not_needed_on_x11_without_ibus_im(monkeypatch):
    for var in ("XMODIFIERS", "GTK_IM_MODULE", "QT_IM_MODULE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(plat, "_detect_display_server", lambda: "x11")
    monkeypatch.setattr(plat, "_detect_desktop", lambda: "kde")
    with patch("shutil.which", return_value=None):
        assert plat._probe_ibus() is True
        monkeypatch.setenv("XMODIFIERS", "@im=ibus")
        assert plat._probe_ibus() is False


def test_setup_recommends_xdotool_on_x11_without_ibus_im(monkeypatch, capsys):
    from voiceio.setup import steps
    checks = dict(_LINUX_CHECKS, display="x11", ibus=True, ibus_gi=True, ibus_in_use=False)
    ensure = MagicMock()
    monkeypatch.setattr("voiceio.ibus.install.ensure", ensure)
    steps._print_capability_checks(checks)
    steps._select_output_backend(steps.SetupState(checks=checks))
    out = capsys.readouterr().out
    assert "not this X11 session's input method" in out
    assert "xdotool  " in out and "recommended" in out
    assert "Text injection: xdotool" in out
    ensure.assert_not_called()


def test_noninteractive_skips_ibus_install_when_unused(cfg_paths, monkeypatch, capsys):
    _patch_noninteractive(monkeypatch)
    checks = dict(_LINUX_CHECKS, display="x11", ibus=True, ibus_gi=True, ibus_in_use=False)
    monkeypatch.setattr(noninteractive, "_check_system", lambda: dict(checks))
    ensure = MagicMock(return_value=True)
    monkeypatch.setattr("voiceio.ibus.install.ensure", ensure)
    assert noninteractive.run_setup_noninteractive({}) == 0
    ensure.assert_not_called()


# ── Language step ────────────────────────────────────────────────────────

from voiceio.setup import languages, speech, steps  # noqa: E402


def test_language_table_matches_faster_whisper():
    tokenizer = pytest.importorskip("faster_whisper.tokenizer")
    assert set(languages.WHISPER_LANGUAGES) == set(tokenizer._LANGUAGE_CODES)


def test_language_menu_shape():
    codes = [c for c, _ in speech.LANGUAGES]
    assert codes[0] == "en" and codes[-2:] == ["other", "auto"]
    for code in ("it", "nl", "pl", "ru", "uk", "ko"):
        assert code in codes
    assert all(c in languages.WHISPER_LANGUAGES for c in codes[:-2])
    assert len(codes) <= 16


@pytest.mark.parametrize("typed,code", [
    ("pl", "pl"), ("PL", "pl"), (" Sv ", "sv"), ("polish", "pl"), ("Swedish", "sv"),
    ("haitian creole", "ht"), ("farsi", "fa"), ("yue", "yue"), ("auto", "auto"),
    ("xx", None), ("", None), ("klingon", None),
])
def test_normalize_language(typed, code):
    assert languages.normalize_language(typed) == code


@pytest.fixture
def lang_wizard(monkeypatch):
    """Run `_step_language` with scripted menu picks and typed answers."""
    monkeypatch.setattr(steps, "_print_step", lambda *a: None)

    def run(picks, typed=(), current=""):
        picks, typed, shown = list(picks), list(typed), []

        def ask_choice(options, default=0):
            shown.append((list(options), default))
            pick = picks.pop(0)
            return default if pick is None else pick  # None: Enter
        monkeypatch.setattr(steps, "_ask_choice", ask_choice)
        monkeypatch.setattr(steps, "_ask", lambda *a, **k: typed.pop(0))
        cur = config.Config() if current else None
        if cur:
            cur.model.language = current
        state = steps.SetupState(cur=cur)
        steps._step_language(state)
        return state.language, shown
    return run


def _other_index(options=None):
    return (options or speech.LANGUAGES).index(speech.OTHER_LANGUAGE)


def test_language_menu_pick(lang_wizard):
    lang, shown = lang_wizard([speech.LANGUAGES.index(("pl", "Polish"))])
    assert lang == "pl"
    assert shown[0][1] == 0  # English by default


def test_language_other_accepts_a_typed_code(lang_wizard, capsys):
    lang, _ = lang_wizard([_other_index()], typed=["klingon", "SV"])
    assert lang == "sv"
    out = capsys.readouterr().out
    assert "doesn't know the language 'klingon'" in out
    assert "Swedish (sv)" in out


def test_language_other_empty_goes_back_to_the_menu(lang_wizard):
    lang, shown = lang_wizard([_other_index(), 0], typed=[""])
    assert lang == "en"
    assert len(shown) == 2 and shown[1][1] == _other_index()


@pytest.mark.parametrize("current", ["pl", "sv", "fi", "PL"])
def test_language_rerun_keeps_the_configured_language(lang_wizard, capsys, current):
    _, shown = lang_wizard([0], current=current)
    options, default = shown[0]
    assert options[default][0] == current.lower()
    assert options[-2:] == [speech.OTHER_LANGUAGE, speech.AUTO_LANGUAGE]
    assert f"(current: {current})" in capsys.readouterr().out


def test_language_rerun_keeps_its_language_on_enter(lang_wizard):
    lang, _ = lang_wizard([None], current="sv")
    assert lang == "sv"


@pytest.mark.parametrize("language", ["pl", "sv", "ko", "auto"])
def test_non_english_never_defaults_to_english_only_parakeet(language):
    choices = speech.model_choices(language, offer_install=True)
    assert choices[speech.default_choice(choices)][0] != speech.PARAKEET_CHOICE[0]


@pytest.mark.parametrize("answer,stored", [("pl", "pl"), ("SV", "sv"), ("polish", "pl"),
                                           ("auto", "auto")])
def test_noninteractive_accepts_any_whisper_language(cfg_paths, monkeypatch, answer, stored):
    _patch_noninteractive(monkeypatch)
    assert noninteractive.run_setup_noninteractive({"language": answer}) == 0
    loaded = config.load(cfg_paths)
    assert loaded.model.language == stored
    assert loaded.model.name == "small"


def test_noninteractive_rejects_unknown_language(cfg_paths, monkeypatch, capsys):
    _patch_noninteractive(monkeypatch)
    assert noninteractive.run_setup_noninteractive({"language": "klingon"}) == 2
    assert "invalid language 'klingon'" in capsys.readouterr().out


def test_wizard_model_load_honours_configured_device(cfg_paths, monkeypatch):
    """The setup wizard must build sherpa/cohere decoders with the user's
    [model] settings, not a bare default ModelConfig (device="auto" → GPU)."""
    cfg_paths.parent.mkdir(parents=True, exist_ok=True)
    cfg_paths.write_text(
        '[model]\nname = "cohere-transcribe-2.0-nano"\n'
        'device = "cpu"\ncompute_type = "bf16"\n'
    )
    monkeypatch.setattr(speech, "_loaded", None)
    captured = {}

    def fake_build(model_cfg, lanes=None):
        captured["cfg"] = model_cfg
        return MagicMock()

    monkeypatch.setattr("voiceio.core.decoders.build_decoder", fake_build)
    speech._get_or_load_model()
    assert captured["cfg"].name == "cohere-transcribe-2.0-nano"
    assert captured["cfg"].device == "cpu"
    assert captured["cfg"].compute_type == "bf16"


def test_wizard_model_load_uses_wizard_language(cfg_paths, monkeypatch):
    """Sherpa/cohere decoders fix their language at build time; the wizard's
    step-2 choice, not the saved config's, must reach the mic test."""
    cfg_paths.parent.mkdir(parents=True, exist_ok=True)
    cfg_paths.write_text(
        '[model]\nname = "cohere-transcribe-2.0-nano"\nlanguage = "ja"\ndevice = "cpu"\n'
    )
    monkeypatch.setattr(speech, "_loaded", None)
    captured = {}

    def fake_build(model_cfg, lanes=None):
        captured["cfg"] = model_cfg
        return MagicMock()

    monkeypatch.setattr("voiceio.core.decoders.build_decoder", fake_build)
    speech._get_or_load_model("cohere-transcribe-2.0-nano", language="en")
    assert captured["cfg"].language == "en"
    assert captured["cfg"].device == "cpu"


def test_wizard_model_download_survives_malformed_config(cfg_paths, monkeypatch):
    """An explicitly chosen model must reach the download even when the
    existing config.toml is malformed, so _write_config can repair it."""
    cfg_paths.parent.mkdir(parents=True, exist_ok=True)
    cfg_paths.write_text("[model\nname = ???")
    monkeypatch.setattr(speech, "_loaded", None)
    monkeypatch.setattr("voiceio.selftest.model_downloaded", lambda name: True)
    loaded = {}

    def fake_build(model_cfg, lanes=None):
        loaded["name"] = model_cfg.name
        return MagicMock()

    monkeypatch.setattr("voiceio.core.decoders.build_decoder", fake_build)
    assert speech._download_model("small") is True
    assert loaded["name"] == "small"


def test_wizard_model_cache_rebuilds_for_another_language(cfg_paths, monkeypatch):
    """A sherpa/cohere build is fixed to one language: asking for the same
    model in another language must rebuild it, not reuse the cached one."""
    monkeypatch.setattr(speech, "_loaded", None)
    built = []

    def fake_build(model_cfg, lanes=None):
        built.append(model_cfg.language)
        return MagicMock()

    monkeypatch.setattr("voiceio.core.decoders.build_decoder", fake_build)
    first = speech._get_or_load_model("cohere-transcribe-2.0-nano", language="en")
    assert speech._get_or_load_model("cohere-transcribe-2.0-nano", language="en") is first
    speech._get_or_load_model("cohere-transcribe-2.0-nano", language="ja")
    assert built == ["en", "ja"]


# ── the model you already have ───────────────────────────────────────────

@pytest.mark.parametrize("said, answers, stored", [
    ("large-v3", {}, "large-v3"),               # not on the menu, but a real one
    ("some/whisper-ct2", {}, "some/whisper-ct2"),
    ("large-v3", {"model": "tiny"}, "tiny"),    # told otherwise
    ("auto", {}, "auto"),
    ("gigantic", {}, "small"),                  # nothing could run it
    ("large-v3", {"model": "medium"}, "medium"),
])
def test_noninteractive_keeps_the_configured_model(cfg_paths, monkeypatch, said, answers, stored):
    """An agent had set a model; setup put the recommended one in its place."""
    pytest.importorskip("faster_whisper")
    _patch_noninteractive(monkeypatch)
    cfg_paths.parent.mkdir(parents=True, exist_ok=True)
    cfg_paths.write_text(f'[model]\nname = "{said}"\n')
    assert noninteractive.run_setup_noninteractive(answers) == 0
    assert configfile._load_raw_config()["model"]["name"] == stored


def test_noninteractive_leaves_alone_what_it_is_not_told(cfg_paths, monkeypatch):
    _patch_noninteractive(monkeypatch)
    cfg_paths.parent.mkdir(parents=True, exist_ok=True)
    cfg_paths.write_text('[model]\nlanguage = "auto"\n[hotkey]\nkey = "ctrl+shift+d"\n'
                         '[output]\nmethod = "ydotool"\nstreaming = false\n'
                         '[tts]\nenabled = false\nspeed = 1.5\n[tray]\nenabled = true\n')
    assert noninteractive.run_setup_noninteractive({"sound_enabled": False}) == 0
    raw = configfile._load_raw_config()
    assert raw["model"]["language"] == "auto" and raw["hotkey"]["key"] == "ctrl+shift+d"
    assert raw["output"]["method"] == "ydotool" and raw["output"]["streaming"] is False
    assert raw["tts"]["enabled"] is False and raw["tts"]["speed"] == 1.5
    assert raw["tray"]["enabled"] is True and raw["feedback"]["sound_enabled"] is False


@pytest.mark.parametrize("key, kept", [('"f24"', "f24"), ("1", "1"), ('"nokey"', "ctrl+alt+v")])
def test_noninteractive_keeps_any_shortcut_that_works(cfg_paths, monkeypatch, key, kept):
    monkeypatch.setattr(sys, "platform", "linux")
    _patch_noninteractive(monkeypatch)
    cfg_paths.parent.mkdir(parents=True, exist_ok=True)
    cfg_paths.write_text(f"[hotkey]\nkey = {key}\n")
    assert noninteractive.run_setup_noninteractive({}) == 0
    assert configfile._load_raw_config()["hotkey"]["key"] == kept


def test_noninteractive_keeps_what_is_chosen_automatically(cfg_paths, monkeypatch):
    _patch_noninteractive(monkeypatch)
    said = {"model": "auto", "backend": "auto"}
    checks = noninteractive._check_system()
    monkeypatch.setattr(noninteractive, "_check_system", lambda: {
        **checks, "is_linux": True, "is_mac": False, "is_windows": False, "evdev_access": True})
    monkeypatch.setattr(noninteractive, "has_typing_tool", lambda checks: True)
    monkeypatch.setattr(noninteractive, "model_choices", lambda language: [("small", "", "")])
    monkeypatch.setattr(noninteractive, "default_choice", lambda choices: 0)
    monkeypatch.setattr(noninteractive, "default_model", lambda language: "small")
    for text, model, backend in (
            ('[model]\nname = "auto"\n[hotkey]\nbackend = "auto"\n', said["model"], said["backend"]),
            ("", "small", "evdev")):
        cfg_paths.parent.mkdir(parents=True, exist_ok=True)
        cfg_paths.write_text(text)
        assert noninteractive.run_setup_noninteractive({}) == 0
        raw = configfile._load_raw_config()
        assert (raw["model"]["name"], raw["hotkey"]["backend"]) == (model, backend)


@pytest.mark.parametrize("typed, code", [
    ("pt-BR", "pt"), ("en_US", "en"), ("Portuguese", "pt"), ("no way", None), ("xx-YY", None)])
def test_a_regional_language_is_its_language(typed, code):
    from voiceio.setup.languages import normalize_language
    assert normalize_language(typed) == code


@pytest.mark.parametrize("answers, why", [
    ({"cloud_api_key": "gsk_abc"}, "cloud_base_url"),
    ({"cloud_api_key": "sk-ant-abc", "cloud_base_url": "https://api.openai.com/v1"}, "api.anthropic.com"),
    ({"cloud_api_key": "sk-or-abc", "cloud_base_url": "https://api.anthropic.com/v1"}, "openrouter.ai"),
    ({"cloud_api_key": "sk-proj-abc", "cloud_base_url": "https://api.aiapi.network/v1"}, "api.openai.com"),
    ({"cloud_api_key": "aiapi_abc", "cloud_base_url": "https://openrouter.ai/api/v1"}, "api.aiapi.network"),
])
def test_noninteractive_gives_no_company_the_key_of_another(cfg_paths, monkeypatch, capsys, answers, why):
    _patch_noninteractive(monkeypatch)
    assert noninteractive.run_setup_noninteractive(answers) == 2
    out = capsys.readouterr().out
    assert why in out and answers["cloud_api_key"] not in out and not cfg_paths.exists()


def test_noninteractive_replaces_settings_that_can_not_work(cfg_paths, monkeypatch):
    _patch_noninteractive(monkeypatch)
    cfg_paths.parent.mkdir(parents=True, exist_ok=True)
    cfg_paths.write_text('[model]\nlanguage = "klingon"\n[hotkey]\nkey = "ctrl+nokey"\n'
                         '[output]\nstreaming = "no"\n')
    assert noninteractive.run_setup_noninteractive({}) == 0
    raw = configfile._load_raw_config()
    assert raw["model"]["language"] == "en" and raw["hotkey"]["key"] == "ctrl+alt+v"
    assert raw["output"]["streaming"] is True


@pytest.mark.parametrize("name, ok", [
    ("large-v3", True), ("tiny.en", True), ("some/repo", True), ("larg-v3", False),
    ("/no/such/folder", False), ("~nosuchuser/x", False), ("sherpa:nothing-here", False),
    ("", False), (__file__, False), ("whispercpp:", False), ("whispercpp:localhost", False),
    ("whispercpp:http://localhost:8080", True), ("sherpa:./mine", True),
])
def test_a_typo_is_told_from_a_model(monkeypatch, tmp_path, name, ok):
    pytest.importorskip("faster_whisper")
    from voiceio.core.decoders import fetch
    monkeypatch.setattr("voiceio.core.decoders.check_runtime", lambda name: None)
    monkeypatch.setattr(fetch, "models_dir", lambda: tmp_path)
    (tmp_path / "mine").mkdir()
    assert (speech.model_problem(name, "en") == "") is ok


def test_an_english_model_is_no_choice_for_another_language():
    pytest.importorskip("faster_whisper")
    assert "English" in speech.model_problem("tiny.en", "de")


@pytest.fixture
def model_wizard(monkeypatch):
    """_step_model without its downloads; the model chosen and the menus shown."""
    pytest.importorskip("faster_whisper")
    from voiceio.setup import steps

    def run(picks, typed=(), current=None):
        picks, typed, shown = list(picks), list(typed), []

        def ask_choice(options, default=0):
            shown.append((list(options), default))
            pick = picks.pop(0)
            return default if pick is None else pick
        monkeypatch.setattr(steps, "_ask_choice", ask_choice)
        monkeypatch.setattr(steps, "_ask", lambda *a, **k: typed.pop(0))
        monkeypatch.setattr(steps, "_ask_yn", lambda *a, **k: False)
        monkeypatch.setattr(steps, "_fetch_model", lambda name: True)
        monkeypatch.setattr(steps, "_load_model", lambda name, language: True)
        monkeypatch.setattr(speech, "_install_sherpa", lambda: True)    # never pip, in a test
        cur = config.Config(model=config.ModelConfig(name=current)) if current else None
        state = steps.SetupState(cur=cur, language="en")
        steps._step_model(state)
        return state.model_name, shown
    return run


def test_the_wizard_keeps_a_model_its_menu_does_not_know(model_wizard):
    name, shown = model_wizard([None], current="large-v3")
    assert name == "large-v3"
    assert shown[0][0][-1] == speech.OTHER_MODEL


def test_the_wizard_recommends_when_nothing_was_chosen(model_wizard):
    choices = speech.model_choices("en", offer_install=True)
    name, shown = model_wizard([None], current="auto")
    assert shown[0][0][:-1] == choices and shown[0][1] == speech.default_choice(choices)


def test_the_wizard_takes_a_model_by_name(model_wizard, capsys):
    last = len(speech.model_choices("en", offer_install=True))
    name, shown = model_wizard([last, last, last], typed=["larg-v3", "", "large-v3"])
    assert name == "large-v3" and len(shown) == 3
    assert "doesn't know a model called 'larg-v3'" in capsys.readouterr().out
    assert model_wizard([last], typed=["base"])[0] == "base"        # one of the menu's own


@pytest.mark.parametrize("key, given, url", [
    ("sk-ant-abc", "", "https://api.anthropic.com/v1"),
    ("sk-proj-abc", "", "https://api.openai.com/v1"),
    ("sk-or-abc", "", "https://openrouter.ai/api/v1"),
    ("sk-proj-abc", "http://localhost:4000/v1", "http://localhost:4000/v1"),
])
def test_noninteractive_sends_a_key_to_its_own_provider(cfg_paths, monkeypatch, key, given, url):
    """Without an address every key went to OpenRouter."""
    _patch_noninteractive(monkeypatch)
    monkeypatch.setattr(noninteractive, "_record_cloud_consent", lambda: None)
    answers = {"cloud_api_key": key} | ({"cloud_base_url": given} if given else {})
    assert noninteractive.run_setup_noninteractive(answers) == 0
    assert configfile._load_raw_config()["cloud"]["base_url"] == url
    # It sends out what was dictated, so a key alone doesn't turn it on.
    assert "postcorrect" not in configfile._load_raw_config()
    assert noninteractive.run_setup_noninteractive(answers | {"postcorrect_enabled": True}) == 0
    assert configfile._load_raw_config()["postcorrect"]["enabled"] is True
