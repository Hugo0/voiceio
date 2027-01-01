"""Tests for health report generation."""
from __future__ import annotations

import sys
from unittest.mock import patch, MagicMock

import pytest

from voiceio.health import check_health, format_report
from voiceio.backends import ProbeResult
from voiceio.platform import Platform


def test_health_report_structure(monkeypatch):
    p = Platform(os="linux", display_server="wayland", desktop="gnome",
                 has_ydotool=True, has_input_group=True)

    def mock_hotkey_resolve(platform):
        return [("evdev", MagicMock(), ProbeResult(ok=True))]

    def mock_typer_resolve(platform):
        return [("ydotool", MagicMock(), ProbeResult(ok=True))]

    # setitem, not patch.dict: patch.dict would also unload pystray when the
    # block ends, and its macOS backend cannot register its classes twice.
    monkeypatch.setitem(sys.modules, "sounddevice", MagicMock())
    with patch("voiceio.health.hotkey_chain.resolve", mock_hotkey_resolve), \
         patch("voiceio.health.typer_chain.resolve", mock_typer_resolve):
        report = check_health(p)

    assert report.platform == p
    assert len(report.hotkey_backends) == 1
    assert report.hotkey_backends[0].ok is True
    assert len(report.typer_backends) == 1


def test_health_report_format(monkeypatch):
    p = Platform(os="linux", display_server="wayland", desktop="gnome")

    def mock_hotkey_resolve(platform):
        return [
            ("evdev", MagicMock(), ProbeResult(ok=True)),
            ("socket", MagicMock(), ProbeResult(ok=True)),
        ]

    def mock_typer_resolve(platform):
        return [
            ("ydotool", MagicMock(), ProbeResult(ok=False, reason="not installed", fix_hint="sudo apt install ydotool")),
            ("clipboard", MagicMock(), ProbeResult(ok=True)),
        ]

    monkeypatch.setitem(sys.modules, "sounddevice", MagicMock())
    with patch("voiceio.health.hotkey_chain.resolve", mock_hotkey_resolve), \
         patch("voiceio.health.typer_chain.resolve", mock_typer_resolve):
        report = check_health(p)

    text = format_report(report)
    assert "wayland" in text
    assert "✓" in text and "evdev" in text
    assert "✗" in text and "ydotool" in text
    assert "install ydotool" in text
    assert "clipboard" in text
    assert "◀ active" in text


def test_all_ok_property():
    p = Platform(os="linux", display_server="x11", desktop="unknown")
    from voiceio.health import HealthReport, BackendStatus
    report = HealthReport(
        platform=p,
        hotkey_backends=[BackendStatus(name="pynput", ok=True)],
        typer_backends=[BackendStatus(name="xdotool", ok=True)],
        audio_ok=True,
    )
    assert report.all_ok is True

    report.audio_ok = False
    assert report.all_ok is False


def test_usage_latency_judges_the_current_release(monkeypatch):
    import json

    from voiceio import __version__, config
    from voiceio.health import usage_findings
    config.HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"text": "x", "latency": {"finalize_total": 20.0}, "v": "0.9.11"}] * 30 \
        + [{"text": "x", "latency": {"finalize_total": 2.0}, "v": __version__}] * 12
    config.HISTORY_PATH.write_text("".join(json.dumps(r) + "\n" for r in rows))
    finding = next(f for ok, f, _ in usage_findings(config.Config()) if f.startswith("stop→text"))
    assert "median 2.0s" in finding and f"on {__version__}" in finding


def test_usage_decoder_counts_incidents_on_the_current_release(tmp_path, monkeypatch):
    import time

    from voiceio import __version__, config
    from voiceio.health import usage_findings
    day = time.strftime("%Y-%m-%d")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    (config.LOG_DIR / "voiceio.log.1").write_text(
        f"{day} 01:00 voiceio INFO === voiceio v0.9.11 startup ===\n"
        f"{day} 01:01 voiceio.core.decoders.faster_whisper WARNING Transcription timed out after 30s, killing worker\n"
        f"{day} 01:01 voiceio.core.decoders.faster_whisper WARNING Worker died, restarting (attempt 1/3)\n")
    (config.LOG_DIR / "voiceio.log").write_text(
        f"{day} 02:00 voiceio INFO === voiceio v{__version__} startup ===\n"
        f"{day} 02:05 voiceio.core.decoders.faster_whisper WARNING Worker died, restarting (attempt 1/3)\n")
    ok, finding = next((ok, f) for ok, f, _ in usage_findings(config.Config())
                       if f.startswith("decoder"))
    assert ok
    assert finding.startswith(f"decoder: 0 hangs, 1 crashes in the last 7 days on {__version__}")
    assert f"(1 more before {__version__})" in finding


VOCAB = ["Kalshi", "HyperNEAT", "Hetzner", "kubectl", "pgvector", "a/b Test", "Kalshi"]


def _vocab_finding(cfg) -> str:
    from voiceio.health import usage_findings
    return next(f for _, f, _ in usage_findings(cfg) if f.startswith("vocabulary:"))


def _vocab_cfg(tmp_path, name: str):
    from voiceio import config
    vocab = tmp_path / "vocabulary.txt"
    vocab.write_text("\n".join(VOCAB) + "\n")
    cfg = config.Config()
    cfg.model.name = name
    cfg.model.vocabulary_file = str(vocab)
    return cfg


def test_usage_vocabulary_counts_every_proper_noun_for_parakeet(tmp_path, monkeypatch, caplog):
    """sherpa-onnx takes every proper noun, uncapped: no Whisper budget, and
    no Whisper tokenizer lookup for a model that has none."""
    from test_sherpa import FIXED

    from voiceio import tokens
    from voiceio.core.decoders import sherpa
    monkeypatch.setattr(sherpa, "features", lambda: FIXED)
    monkeypatch.setattr(tokens, "fit_prefix", lambda *a: pytest.fail("Whisper budget"))
    monkeypatch.setattr(tokens, "count_tokens", lambda *a: pytest.fail("Whisper tokens"))
    run = tmp_path / "run" / "sherpa"
    run.mkdir(parents=True)
    # Kalshi, HyperNEAT, Hetzner: lowercase jargon, the "/" term and the
    # duplicate never reach the decoder.
    assert _vocab_finding(_vocab_cfg(tmp_path, f"sherpa:{run}")) == \
        "vocabulary: 3 of 7 terms bias the decoder (every proper noun, no cap)"
    assert "No tokenizer" not in caplog.text


def test_usage_vocabulary_parakeet_without_beam_search_biases_nothing(tmp_path, monkeypatch):
    from voiceio.core.decoders import catalog, sherpa
    from voiceio.core.decoders.sherpa import SherpaFeatures
    monkeypatch.setattr(sherpa, "features", lambda: SherpaFeatures(True, False, False))
    assert _vocab_finding(_vocab_cfg(tmp_path, catalog.PARAKEET)) == \
        "vocabulary: 0 of 7 terms bias the decoder (this decoder takes no hotwords)"


def test_usage_vocabulary_whisper_keeps_the_token_budget(tmp_path):
    from voiceio.tokens import HOTWORDS_TOKEN_BUDGET
    from voiceio.vocabulary import VocabularyLoader
    cfg = _vocab_cfg(tmp_path, "small")
    biasing = len(VocabularyLoader(cfg.model).get_selected(token_budget=HOTWORDS_TOKEN_BUDGET))
    assert _vocab_finding(cfg) == f"vocabulary: {biasing} of 7 terms bias the decoder"
    # whisper.cpp only takes a prompt; the vocabulary is not in it.
    assert _vocab_finding(_vocab_cfg(tmp_path, "whispercpp:http://127.0.0.1:8080")) == \
        "vocabulary: 0 of 7 terms bias the decoder (this decoder takes no hotwords)"


def test_learning_status_and_tips(monkeypatch):
    from voiceio import config, service
    from voiceio.health import _accuracy_tips, _learning_status
    from voiceio.learn.store import learn_dir
    monkeypatch.setattr(service, "learn_timer_enabled", lambda: False)
    cfg = config.Config()
    st = _learning_status(cfg)
    assert st["Voice model"] == "stock (small)" and st["Recordings"].startswith("off")
    assert any("retain_audio true" in t for t in _accuracy_tips(st))

    cfg.data.retain_audio = True
    cfg.model.name = str(learn_dir() / "models" / "v0001-small-x" / "ct2")
    st = _learning_status(cfg)
    assert st["Voice model"] == "fine-tuned on you (v0001-small-x)"
    assert st["Recordings"].startswith("on (") and st["Scheduled learning"] == "off"
    assert not any("learn schedule" in t for t in _accuracy_tips(st))

    cfg.model.name = "cohere-transcribe-2.0-nano"
    st = _learning_status(cfg)
    assert st["Voice model"] == (
        "stock (cohere-transcribe-2.0-nano) — fine-tune with "
        "`voiceio learn train --base cohere-transcribe-2.0-nano`"
    )
    cfg.data.retain_audio = False
    assert _learning_status(cfg)["Voice model"] == "stock (cohere-transcribe-2.0-nano)"

    cfg.data.retain_audio = True
    cfg.model.name = f"cohere:{learn_dir() / 'models' / 'v0008-cohere-x' / 'cohere'}"
    assert _learning_status(cfg)["Voice model"] == "fine-tuned on you (v0008-cohere-x)"


def test_silent_ibus_engine_is_not_a_warning_while_voiceio_is_stopped():
    from voiceio.health import HealthReport, IBusStatus
    p = Platform(os="linux", display_server="wayland", desktop="kde")
    ib = IBusStatus(component_installed=True, daemon_running=True, voiceio_running=False)
    text = format_report(HealthReport(platform=p, ibus_checks=ib))
    line = next(ln for ln in text.splitlines() if "Engine answers" in ln)
    assert "⚠" not in line and "isn't running" in line
    ib.voiceio_running = True
    line = next(ln for ln in format_report(HealthReport(platform=p, ibus_checks=ib)).splitlines()
                if "Engine answers" in ln)
    assert "⚠" in line and "service restart" in line


def test_check_ibus_asks_about_voiceio_only_when_the_engine_is_silent():
    from voiceio import health
    with patch("voiceio.ibus.install.component_installed", return_value=True), \
         patch("voiceio.ibus.install.daemon_running", return_value=True), \
         patch("voiceio.ibus.ping_engine", return_value=False), \
         patch("voiceio.pidlock.daemon_alive", return_value=False) as alive:
        assert health._check_ibus().voiceio_running is False
        with patch("voiceio.ibus.ping_engine", return_value=True):
            alive.reset_mock()
            assert health._check_ibus().voiceio_running is True
            alive.assert_not_called()


def test_kde_wayland_without_ibus_input_method_warns(tmp_path):
    from voiceio.health import _kde_input_method_warning
    kde = Platform(os="linux", display_server="wayland", desktop="kde")
    rc = tmp_path / "kwinrc"
    rc.write_text("[Wayland]\nInputMethod[$e]=/usr/share/applications/com.github.maliit.keyboard.desktop\n")
    assert "Virtual Keyboard" in _kde_input_method_warning(kde, rc)
    rc.write_text("[Wayland]\nInputMethod[$e]=/usr/share/applications/org.freedesktop.IBus.Panel.Wayland.Gtk3.desktop\n")
    assert _kde_input_method_warning(kde, rc) == ""
    assert "Virtual Keyboard" in _kde_input_method_warning(kde, tmp_path / "missing")
    gnome = Platform(os="linux", display_server="wayland", desktop="gnome")
    assert _kde_input_method_warning(gnome, tmp_path / "missing") == ""


@pytest.mark.parametrize("var", ["XDG_CONFIG_HOME", "XDG_CONFIG_DIRS"])
def test_kde_settings_are_read_where_kde_has_them(tmp_path, monkeypatch, var):
    from voiceio.health import kde_lacks_ibus
    kde = Platform(os="linux", display_server="wayland", desktop="kde")
    monkeypatch.setenv("XDG_CONFIG_DIRS", str(tmp_path / "none"))
    assert kde_lacks_ibus(kde)
    monkeypatch.setenv(var, str(tmp_path))
    (tmp_path / "kwinrc").write_text("[Wayland]\nInputMethod=/usr/share/applications/org.freedesktop.IBus.desktop\n")
    assert not kde_lacks_ibus(kde)
