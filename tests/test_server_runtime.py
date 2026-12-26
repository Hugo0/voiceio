"""What the phone server's runtime loads, decodes and keeps (reading 4 of
26 December 2026)."""
from __future__ import annotations

import json
import shutil
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fakes import FakeDecoder

from voiceio import config, retention
from voiceio.core.bias import BiasProvider
from voiceio.core.decoders.base import BiasMode, Capabilities
from voiceio.server import runtime
from voiceio.server.config import ServerConfig
from voiceio.server.runtime import ServerRuntime


@pytest.fixture
def start(monkeypatch):
    """A runtime with this config.toml and environment, and a scripted decoder."""
    built = []

    def go(toml="", **env):
        path = config.CONFIG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(toml)
        for name, value in env.items():
            monkeypatch.setenv(f"VOICE_{name}", value)
        decoder = FakeDecoder()

        def build(cfg, *a, **k):
            built.append((cfg.name, cfg.device, cfg.language))
            return decoder
        monkeypatch.setattr("voiceio.core.decoders.build_decoder", build)
        server = ServerRuntime(ServerConfig.from_env())
        return server, built[-1], decoder
    return go


@pytest.mark.parametrize("toml, env, device", [
    ("", {}, "auto"), ('[model]\ndevice = "cpu"', {}, "cpu"), ('[model]\ndevice = "cpu"', {"DEVICE": "cuda"}, "cuda"),
])
def test_the_device_is_the_configs_and_auto_stays_auto(start, monkeypatch, toml, env, device):
    """An explicit "cuda" never falls back to the CPU."""
    monkeypatch.setattr(runtime, "resolve_device", lambda d: "cuda" if d == "auto" else d)
    server, built, decoder = start(toml, **env)
    assert built[1] == device
    assert server.device == ("cpu" if device == "cpu" else "cuda")
    decoder.fell_back = True
    assert server.device == "cpu"


@pytest.mark.parametrize("toml, env, name", [
    ("", {"LANGUAGE": "es"}, "default for es"), ('[model]\nname = "small"', {"LANGUAGE": "es"}, "small"),
    ("", {"LANGUAGE": "es", "MODEL": "tiny"}, "tiny"), ('[model]\nname = "small"', {"MODEL": "auto"}, "default for en"),
])
def test_an_automatic_model_fits_the_servers_language(start, monkeypatch, toml, env, name):
    monkeypatch.setattr("voiceio.core.decoders.catalog.default_model", lambda language="en": f"default for {language}")
    assert start(toml, **env)[1][0] == name


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")
def test_a_long_upload_is_not_decoded_whole():
    audio = np.zeros(16000 * 60, np.int16)
    assert len(runtime.decode_audio(runtime.wav_bytes(audio, 16000), 5.0)) == 6 * 16000
    assert len(runtime.decode_audio(runtime.wav_bytes(audio, 16000))) == 60 * 16000


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")
def test_it_is_refused(start):
    server, _, _ = start("", MAX_SECS="5")
    with pytest.raises(runtime.AudioTooLong, match="limit of 5 s"):
        server.transcribe(runtime.wav_bytes(np.zeros(16000 * 60, np.int16), 16000))


def test_a_failed_decode_is_kept_as_partial(start):
    server, _, _ = start("[data]\nretain_audio = true\nmin_free_gb = 0")
    server.commit(np.ones(16000, np.float32), "Only the first", "only the first", True)
    server.commit(np.ones(16000, np.float32), "All of it", "all of it")
    first, second = map(json.loads, config.HISTORY_PATH.read_text().splitlines()[-2:])
    assert first["partial"] is True and "partial" not in second


def test_dictations_that_end_together_are_all_kept(start, monkeypatch):
    server, _, _ = start("[data]\nretain_audio = true\nmin_free_gb = 0")
    inside, most = [], []
    commit = server.engine.commit

    def watched(*args, **kw):
        inside.append(1)
        most.append(len(inside))
        commit(*args, **kw)
        inside.pop()
    monkeypatch.setattr(server.engine, "commit", watched)
    threads = [threading.Thread(target=server.commit, args=(np.ones(1600, np.float32), f"text {i}", "")) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert max(most) == 1 and len(most) == 8


def test_two_recordings_of_the_same_millisecond_have_two_names():
    cfg = config.DataConfig(retain_audio=True, min_free_gb=0)
    names = [retention.save_audio(np.full(1600, level, np.float32), 1_790_000_000.123, cfg) for level in (0.1, 0.2)]
    assert len(set(names)) == 2 and all((retention.RECORDINGS_DIR / n).exists() for n in names)


def test_corrections_keep_to_whispers_budget_too():
    from voiceio.tokens import count_tokens
    provider = BiasProvider.__new__(BiasProvider)
    provider._vocab = SimpleNamespace(model_name="small", get_selected=lambda token_budget: ["Zyrkon"] * 5,
                                      get_all=lambda: ["Zyrkon"] * 5)
    provider._rare_correction_targets = lambda: [f"Quuxotronik{i}" for i in range(200)]
    whisper = Capabilities(bias=BiasMode.HOTWORDS, max_bias_tokens=120)
    words = provider._hotwords(whisper)
    assert words.startswith("Zyrkon") and "Quuxotronik0" in words and count_tokens(words, "small") <= 120
    assert "Quuxotronik199" in provider._hotwords(Capabilities(bias=BiasMode.UNBOUNDED))


@pytest.mark.parametrize("then, now", [(False, True), (True, False), (True, True)])
def test_a_recording_is_kept_only_if_allowed_then_and_now(start, then, now):
    server, _, _ = start(f"[data]\nretain_audio = {str(now).lower()}\n")
    server.commit(np.ones(16000, np.float32), "Some words.", "some words", False, then)
    assert bool(list(retention.RECORDINGS_DIR.glob("*.wav"))) is (then and now)
