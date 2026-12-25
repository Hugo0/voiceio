"""Setup loads the speech model once: the download step, the microphone test
and the selftest share it, and it is gone before the daemon loads its own."""
from __future__ import annotations

import signal
import subprocess
import sys

import pytest

from voiceio import selftest
from voiceio.core.decoders.base import Bias, Capabilities, DecodeError, DecodeResult
from voiceio.setup import noninteractive, speech, steps
from test_setup import _LINUX_CHECKS, cfg_paths  # noqa: F401 — fixture

PARAKEET = "parakeet-tdt-0.6b-v3"


class _Decoder:
    """Hears the selftest's clip, like a real one told it is in English."""

    capabilities = Capabilities()

    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log

    def decode(self, audio, *, final=False, bias=Bias()):
        assert ("close", self.cfg.language) not in self.log, "decoded after close"
        told = self.cfg.language if not self.cfg.name.startswith("parakeet") else "en"
        return DecodeResult(selftest.EXPECTED if told == "en" else "Adiós")

    def close(self):
        self.log.append(("close", self.cfg.language))


@pytest.fixture
def log(cfg_paths, monkeypatch):  # noqa: F811
    """What setup loaded, closed and started, in order."""
    events: list[tuple] = []

    def build(cfg, lanes=None):
        if cfg.device == "cuda":
            events.append(("failed", cfg.device))
            raise DecodeError("no CUDA")
        events.append(("load", cfg.language))
        return _Decoder(cfg, events)
    monkeypatch.setattr("voiceio.core.decoders.build_decoder", build)
    monkeypatch.setattr(selftest, "model_downloaded", lambda name: True)
    monkeypatch.setattr(selftest, "_download", lambda name: pytest.fail("downloaded"))
    monkeypatch.setattr(speech, "_loaded", None)
    monkeypatch.setattr(noninteractive, "_check_system", lambda: dict(_LINUX_CHECKS))
    monkeypatch.setattr("voiceio.tray.probe_availability", lambda: (False, "", ""))
    monkeypatch.setattr("voiceio.platform.check_system_deps", lambda: [])
    monkeypatch.setattr("voiceio.service.has_systemd", lambda: True)
    monkeypatch.setattr("voiceio.service.install_service", lambda: True)
    monkeypatch.setattr("voiceio.service.restart_service", lambda: events.append(("daemon",)) or True)
    return events


@pytest.mark.parametrize("language", ["en", "es"])
def test_noninteractive_loads_once_and_frees_it_before_the_daemon(log, capsys, language):
    assert noninteractive.run_setup_noninteractive({"model": "small", "language": language}) == 0
    assert [e[0] for e in log if e[0] != "close"] == ["load", "daemon"]
    assert log[-2:] == [("close", "en"), ("daemon",)]
    assert f"voiceio heard: \"{selftest.EXPECTED}\"" in capsys.readouterr().out


def test_a_model_that_does_not_load_ends_noninteractive_setup(log, monkeypatch, capsys):
    """A corrupt copy, a runtime too old for it, no memory: nothing is installed."""
    def build(cfg, lanes=None):
        raise DecodeError("weights are damaged")
    monkeypatch.setattr("voiceio.core.decoders.build_decoder", build)
    assert noninteractive.run_setup_noninteractive({"model": "small"}) == 7
    out = capsys.readouterr().out
    assert "weights are damaged" in out and "Fix:" in out
    assert log == [] and "step=config" not in out


def test_a_failed_download_ends_noninteractive_setup(log, monkeypatch, capsys):
    def offline(name, progress=None):
        raise OSError("network unreachable")
    monkeypatch.setattr(selftest, "model_downloaded", lambda name: False)
    monkeypatch.setattr(selftest, "_download", offline)
    assert noninteractive.run_setup_noninteractive({"model": "small"}) == 7
    assert "didn't download" in capsys.readouterr().out
    assert log == []


def test_settings_this_machine_cannot_run_do_not_end_setup(log, cfg_paths, capsys):  # noqa: F811
    """device = "cuda" with no usable GPU: the config is still written, and the
    selftest, on the user's own settings, names the problem."""
    cfg_paths.parent.mkdir(parents=True, exist_ok=True)
    cfg_paths.write_text('[model]\nname = "small"\ndevice = "cuda"\n')
    assert noninteractive.run_setup_noninteractive({"model": "small"}) == 0
    assert log == [("failed", "cuda"), ("load", "en"), ("close", "en"), ("failed", "cuda"),
                   ("daemon",)]
    assert "Selftest failed at the model stage" in capsys.readouterr().out


@pytest.mark.parametrize("model, language, mic, loads", [
    ("small", "en", True, ["en"]),
    ("small", "en", False, ["en"]),
    ("small", "es", False, ["en"]),
    (PARAKEET, "es", True, ["es"]),           # Parakeet isn't told the language
    ("small", "es", True, ["es", "en"]),      # Whisper is, for as long as it runs
])
def test_the_wizard_loads_once(log, monkeypatch, model, language, mic, loads):
    monkeypatch.setattr(steps, "_print_step", lambda *a: None)
    monkeypatch.setattr(steps, "model_choices", lambda *a, **k: [(model, "", "")])
    monkeypatch.setattr(steps, "_ask_choice", lambda options, default=0: 0)
    monkeypatch.setattr(steps, "_ask_yn", lambda *a, **k: mic)
    monkeypatch.setattr("voiceio.setup.ui._ask_yn", lambda *a, **k: True)
    heard = []
    monkeypatch.setattr(steps, "_streaming_test", lambda model, language: heard.append(model) or "x")
    state = steps.SetupState(language=language, checks=dict(_LINUX_CHECKS))
    steps._step_model(state)
    assert len(heard) == mic
    steps._write_config(**state.config_kwargs())
    result = selftest.after_setup(interactive=True, build=speech.selftest_engine)
    speech.release_cached_model()
    assert result.passed
    assert [e[1] for e in log if e[0] == "load"] == loads
    assert log[-1][0] == "close"


def test_the_wizard_does_not_try_a_missing_gpu_again_and_again(log, cfg_paths):  # noqa: F811
    """The microphone test runs on the CPU fallback, loaded once; the selftest
    still tries the user's own setting, to report it."""
    cfg_paths.parent.mkdir(parents=True, exist_ok=True)
    cfg_paths.write_text('[model]\nname = "small"\ndevice = "cuda"\n')
    assert speech._load_model("small", "en")
    assert speech._download_model("small", "en")
    speech._get_or_load_model("small", "en")
    assert log == [("failed", "cuda"), ("load", "en")]
    from voiceio import config
    with pytest.raises(DecodeError, match="no CUDA"):
        speech.selftest_engine(config.load())
    assert log[2:] == [("close", "en"), ("failed", "cuda")]


def test_only_one_model_is_in_memory(log, monkeypatch):
    # After the close: glibc keeps the pages an in-process model freed.
    monkeypatch.setattr("voiceio.memory.give_back", lambda: log.append(("give back",)))
    speech._get_or_load_model("small", "en")
    speech._get_or_load_model("base", "en")
    assert [e[0] for e in log] == ["load", "close", "give back", "load"]


@pytest.mark.skipif(not hasattr(signal, "pthread_sigmask"), reason="POSIX signals")
def test_ctrl_c_in_the_microphone_test_does_not_reach_the_model(monkeypatch):
    """Ctrl-C ends the test; the terminal sends it to Whisper's process too."""
    show = "import signal; print(signal.SIGINT in signal.pthread_sigmask(signal.SIG_BLOCK, []))"
    monkeypatch.setattr("voiceio.core.decoders.build_decoder",
                        lambda cfg: subprocess.check_output([sys.executable, "-c", show], text=True))
    assert speech._build(object()).strip() == "True"
    assert signal.SIGINT not in signal.pthread_sigmask(signal.SIG_BLOCK, [])


@pytest.mark.parametrize("files, complete", [
    (["config.json", "tokenizer.json", "vocabulary.txt"], False),   # the big one is cut
    (["config.json", "model.bin"], False),
    (["config.json", "model.bin", "vocabulary.json"], True),
])
def test_a_cut_whisper_download_is_not_on_disk(monkeypatch, tmp_path, files, complete):
    """Its snapshot directory is there, so the hub's own lookup can find it."""
    utils = pytest.importorskip("faster_whisper.utils")
    for f in files:
        (tmp_path / f).write_text("x")
    monkeypatch.setattr(utils, "download_model", lambda name, local_files_only: str(tmp_path))
    assert selftest.model_downloaded("small") is complete
