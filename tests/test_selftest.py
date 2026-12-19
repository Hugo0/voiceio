"""`voiceio doctor --selftest`: stage lines, the match, exit codes, the report."""
from __future__ import annotations

import argparse

import pytest

from fakes import FakeDecoder
from voiceio import selftest
from voiceio.backends import ProbeResult
from voiceio.config import Config
from voiceio.core.decoders.base import DecodeError
from voiceio.core.engine import Engine
from voiceio.platform import Platform


def _cfg(name="small", language="de"):
    cfg = Config()
    cfg.model.name = name
    cfg.model.language = language
    return cfg


def _builder(text=None, error=None, load_error=None):
    """An Engine factory over a FakeDecoder scripted to say `text`."""
    dec = FakeDecoder()
    if error is not None:
        dec.transcribe.side_effect = error
    else:
        dec.transcribe.return_value = text

    def build(cfg):
        if load_error is not None:
            raise load_error
        build.cfg = cfg
        return Engine.from_config(cfg, decoder=dec, prefix=False)
    build.decoder = dec
    return build


@pytest.fixture
def on_disk(monkeypatch):
    monkeypatch.setattr(selftest, "model_downloaded", lambda name: True)


# ── the clip and the match ──

def test_bundled_clip_is_short_16k_mono():
    audio = selftest.load_sample()
    assert 3 * 16000 <= len(audio) <= 6 * 16000
    assert audio.dtype.name == "float32" and 0.05 < abs(audio).max() <= 1.0
    assert selftest.SAMPLE.stat().st_size < 200_000
    assert (selftest.SAMPLE.parent / "selftest-en.txt").read_text().count("CC BY 4.0")


def test_attribution_names_the_expected_sentence():
    note = (selftest.SAMPLE.parent / "selftest-en.txt").read_text()
    assert selftest.EXPECTED in note


@pytest.mark.parametrize("heard, ok", [
    ("I also offered to help your brother to escape, but he would not go.", True),
    ("i also offered to help your brother escape but he would not go", True),   # case, punct, one word
    ("I also offered to help you're brother to escape, but he wouldn't go.", True),
    ("Also offered to help your brother.", False),
    ("Thank you for watching.", False),
    ("", False),
    # Right words drowned in a hallucinated tail.
    ("I also offered to help your brother to escape, but he would not go. " * 3, False),
])
def test_overlap_threshold(heard, ok):
    assert (selftest.overlap(selftest.EXPECTED, heard) >= selftest.MIN_OVERLAP) is ok


def test_normalise_drops_punctuation_and_case():
    assert selftest.normalise("Hello, World!  well-known") == ["hello", "world", "well", "known"]


# ── stages ──

def test_pass_prints_one_line_per_stage_and_heard(on_disk):
    lines = []
    build = _builder("I also offered to help your brother to escape, but he would not go.")
    r = selftest.run(_cfg(), typers=False, out=lines.append, build=build)
    assert r.passed and r.failed is None
    assert lines[0].startswith("✓ model — small loaded")
    assert lines[1].startswith('✓ transcribe — heard: "I also offered')
    # The clip is English: the decode runs as English whatever the user speaks.
    assert build.cfg.model.language == "en" and build.cfg.model.decode_lanes == 1
    build.decoder.close.assert_called()


def test_transcript_mismatch_fails_naming_the_stage_and_fix(on_disk):
    lines = []
    r = selftest.run(_cfg(), typers=False, out=lines.append, build=_builder("Thank you."))
    assert not r.passed and r.failed.name == "transcribe"
    assert lines[1].startswith('✗ transcribe — heard: "Thank you."')
    assert "expected" in lines[1] and lines[1].endswith("voiceio models use small")


def test_user_corrections_neither_score_nor_reach_the_report(on_disk, monkeypatch):
    """review #1: a personal correction rewrites the pipeline's text; the
    selftest scores the decoder's raw words and the report carries none."""
    from voiceio.config import CORRECTIONS_PATH
    from voiceio.corrections import CorrectionDict
    CorrectionDict(CORRECTIONS_PATH).add("your brother", "my secret project codename zeta")
    build = _builder("I also offered to help your brother to escape, but he would not go.")
    eng = build(_cfg())
    t = eng.transcribe(selftest.load_sample())
    assert "zeta" in t.text   # the rule is live in this engine's pipeline
    r = selftest.run(_cfg(), typers=False, out=lambda _l: None, build=build)
    assert r.passed and "zeta" not in r.heard
    # And a failing run's report line holds no transcript at all.
    bad = _builder("Thank you your brother.")
    r = selftest.run(_cfg(), typers=False, out=lambda _l: None, build=bad)
    line = selftest.report_line(r)
    assert line.startswith("FAILED at transcribe: ") and "%" in line
    assert "Thank" not in line and "brother" not in line and "zeta" not in line


def test_report_line_never_falls_back_to_a_transcript():
    r = selftest.Result([selftest.Stage("model", True, ""),
                         selftest.Stage("transcribe", False, 'heard: "private words" (5%)')])
    assert "private" not in selftest.report_line(r)


def test_malformed_clip_is_a_stage_failure(tmp_path, monkeypatch):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF\x00\x00\x00\x00WAVEjunk")
    monkeypatch.setattr(selftest, "SAMPLE", bad)
    monkeypatch.setattr(selftest.load_sample, "__defaults__", (bad,))
    stage, heard = selftest.check_transcribe(object())
    assert stage.ok is False and "unreadable" in stage.detail and heard is None


def test_decode_error_fails_transcribe(on_disk):
    r = selftest.run(_cfg(), typers=False, out=lambda _l: None,
                     build=_builder(error=DecodeError("worker died")))
    assert r.failed.name == "transcribe" and "worker died" in r.failed.detail
    assert r.failed.fix == selftest.REPORT_CMD


def test_model_load_failure_names_model_stage_and_pip_fix(on_disk):
    lines = []
    err = DecodeError("sherpa-onnx not installed: pip install 'python-voiceio[sherpa]'")
    r = selftest.run(_cfg("parakeet-tdt-0.6b-v2"), typers=False, out=lines.append,
                     build=_builder(load_error=err))
    assert r.failed.name == "model"
    assert lines[0].startswith("✗ model — 'parakeet-tdt-0.6b-v2' did not load")
    assert lines[0].endswith("pip install 'python-voiceio[sherpa]'")
    assert lines[1].startswith("✗ transcribe — skipped: no model")


def test_missing_model_downloads_after_printing_its_size(monkeypatch):
    monkeypatch.setattr(selftest, "model_downloaded", lambda name: False)
    got = []
    monkeypatch.setattr(selftest, "_download", got.append)
    lines = []
    r = selftest.run(_cfg("small"), typers=False, out=lines.append,
                     build=_builder("I also offered to help your brother to escape but he would not go"))
    assert got == ["small"]
    assert "downloading model 'small' (500 MB)" in lines[0]
    assert r.passed


def test_download_failure_is_a_model_failure(monkeypatch):
    monkeypatch.setattr(selftest, "model_downloaded", lambda name: False)

    def boom(name):
        raise OSError("network unreachable")
    monkeypatch.setattr(selftest, "_download", boom)
    r = selftest.run(_cfg(), typers=False, out=lambda _l: None, build=_builder("x"))
    assert r.failed.name == "model" and "network unreachable" in r.failed.detail


def test_no_download_skips_instead(monkeypatch):
    monkeypatch.setattr(selftest, "model_downloaded", lambda name: False)
    monkeypatch.setattr(selftest, "_download", lambda name: pytest.fail("downloaded"))
    r = selftest.run(_cfg(), download=False, typers=False, out=lambda _l: None,
                     build=_builder("x"))
    assert not r.passed and r.failed is None and "not downloaded" in r.skipped


def test_no_download_skips_a_model_it_cannot_tell_is_cached(monkeypatch):
    """review #4: unknown cache state + downloads off must not load (a load
    would fetch it)."""
    monkeypatch.setattr(selftest, "model_downloaded", lambda name: None)
    r = selftest.run(_cfg("cohere:some/repo"), download=False, typers=False,
                     out=lambda _l: None, build=lambda cfg: pytest.fail("loaded"))
    assert r.skipped and "may not be downloaded" in r.skipped


def test_unsupported_runtime_fails_before_any_download(monkeypatch):
    """review #9: the runtime check runs before a 500+ MB fetch."""
    from voiceio.core.decoders import sherpa
    from voiceio.core.decoders.sherpa import SherpaFeatures
    monkeypatch.setattr(sherpa, "features", lambda: SherpaFeatures(True, True, False))
    monkeypatch.setattr(selftest, "model_downloaded", lambda name: False)
    monkeypatch.setattr(selftest, "_download", lambda name: pytest.fail("downloaded"))
    r = selftest.run(_cfg("cohere-transcribe-2.0-nano-onnx"), typers=False,
                     out=lambda _l: None, build=lambda cfg: pytest.fail("loaded"))
    assert r.failed.name == "model" and "can't run here" in r.failed.detail
    assert r.failed.fix.startswith("pip install -U")


def test_repair_hint_is_runtime_specific():
    assert "voiceio models download parakeet-tdt-0.6b-v2" in selftest._repair_hint(
        "parakeet-tdt-0.6b-v2")
    assert "huggingface" in selftest._repair_hint("small")
    assert "re-downloads" not in selftest._fix_for(RuntimeError("bad file"), "small")


def test_model_size_labels():
    assert selftest.model_size("tiny.en") == "75 MB"
    assert selftest.model_size("parakeet-tdt-0.6b-v2") == "482 MB"
    assert selftest.model_size("/some/fine-tune") == ""


# ── typers: honest, never a ✓ ──

def _linux(display="x11"):
    return Platform(os="linux", display_server=display, desktop="unknown")


def test_available_typer_is_not_verified_not_a_check():
    resolve = lambda: [("xdotool", object(), ProbeResult(ok=True)),  # noqa: E731
                       ("ydotool", None, ProbeResult(ok=False, reason="not installed",
                                                     fix_hint="sudo apt install ydotool"))]
    stages = selftest.check_typers(Config(), _linux(), resolve)
    lines = [s.line() for s in stages]
    assert lines[0] == "– type (xdotool) — available; injection not verified here " \
                       "(needs a focused window)"
    assert lines[1] == "✗ type (ydotool) — not installed — sudo apt install ydotool"
    assert not any(line.startswith("✓") for line in lines)


def test_no_typer_available_is_a_failure_line():
    resolve = lambda: [("wtype", None, ProbeResult(ok=False, reason="no wtype"))]  # noqa: E731
    stages = selftest.check_typers(Config(), _linux("wayland"), resolve)
    assert stages[-1].line() == "✗ type — no backend can type in this session — voiceio doctor --fix"


def test_headless_session_skips_typers():
    stages = selftest.check_typers(Config(), _linux("unknown"),
                                   lambda: pytest.fail("probed"))
    assert len(stages) == 1 and stages[0].ok is None and "no desktop session" in stages[0].detail


def test_typer_failures_do_not_fail_the_selftest(on_disk, monkeypatch):
    monkeypatch.setattr(selftest, "check_typers",
                        lambda cfg: [selftest.Stage("type", False, "nothing", "fix")])
    r = selftest.run(_cfg(), out=lambda _l: None,
                     build=_builder("I also offered to help your brother to escape but he would not go"))
    assert r.passed


# ── doctor --selftest exit codes ──

def _args(**kw):
    base = dict(selftest=True, report=False, yes=False, comment="")
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.mark.parametrize("passed, code", [(True, 0), (False, 1)])
def test_doctor_selftest_exit_code(monkeypatch, capsys, passed, code):
    from voiceio.cli import doctor
    stages = [selftest.Stage("model", True, "ok"),
              selftest.Stage("transcribe", passed, "heard")]
    monkeypatch.setattr(selftest, "run", lambda: selftest.Result(stages, "heard"))
    monkeypatch.setattr("voiceio.report._interactive", lambda: False)
    monkeypatch.setattr("voiceio.health.check_health", lambda: pytest.fail("full doctor ran"))
    with pytest.raises(SystemExit) as e:
        doctor._cmd_doctor(_args())
    assert e.value.code == code
    out = capsys.readouterr().out
    if not passed:
        assert "Failed stage: transcribe" in out
        assert f"To report this: {selftest.REPORT_CMD}" in out


@pytest.mark.parametrize("flag", ["fix", "live"])
def test_doctor_selftest_refuses_flags_it_would_drop(monkeypatch, capsys, flag):
    from voiceio.cli import doctor
    monkeypatch.setattr(selftest, "run", lambda: pytest.fail("ran"))
    with pytest.raises(SystemExit) as e:
        doctor._cmd_doctor(_args(**{flag: True}))
    assert e.value.code == 2 and f"--{flag}" in capsys.readouterr().err


def test_doctor_selftest_honours_check_update(monkeypatch, capsys):
    from voiceio.cli import doctor
    stages = [selftest.Stage("model", True, "ok"), selftest.Stage("transcribe", True, "ok")]
    monkeypatch.setattr(selftest, "run", lambda: selftest.Result(stages))
    checked = []
    monkeypatch.setattr("voiceio.cli.upgrade.check_for_update", lambda: checked.append(1))
    with pytest.raises(SystemExit) as e:
        doctor._cmd_doctor(_args(check_update=True))
    assert e.value.code == 0 and checked == [1]


def test_doctor_registers_selftest_flag():
    from voiceio.cli import doctor
    parser = argparse.ArgumentParser()
    doctor.register(parser.add_subparsers())
    assert parser.parse_args(["doctor", "--selftest"]).selftest is True


# ── failure capture: asked, default No, prefilled ──

def _failed():
    return selftest.Result([selftest.Stage("model", True, "small loaded"),
                            selftest.Stage("transcribe", False, 'heard: "Thank you." (8%); '
                                           'expected "x"', "fix",
                                           public="8% of the words (needs 70%); too few words")],
                           "Thank you.")


def test_offer_defaults_to_no(monkeypatch):
    monkeypatch.setattr("voiceio.report._interactive", lambda: True)
    monkeypatch.setattr("voiceio.report._ask", lambda prompt: "")
    monkeypatch.setattr(selftest, "share_report", lambda *a, **k: pytest.fail("shared"))
    selftest.offer_report(_failed())


def test_offer_never_asks_after_a_pass(monkeypatch):
    passed = selftest.Result([selftest.Stage("model", True, ""),
                              selftest.Stage("transcribe", True, "")])
    monkeypatch.setattr("voiceio.report._ask", lambda prompt: pytest.fail("asked"))
    selftest.offer_report(passed)


def test_yes_shares_through_report_flow(monkeypatch):
    shown = []
    monkeypatch.setattr("voiceio.report._interactive", lambda: True)
    monkeypatch.setattr("voiceio.report._ask", lambda prompt: "y")
    monkeypatch.setattr("voiceio.report.ask_details", lambda: ("set up a new laptop", "no"))
    monkeypatch.setattr("voiceio.report.share", lambda text, yes=False: shown.append(text) or False)
    selftest.offer_report(_failed())
    text = shown[0]
    assert "selftest: FAILED at transcribe: 8% of the words (needs 70%); too few words" in text
    assert "Thank you" not in text and "expected" not in text
    assert "system: " in text and "backends: " in text and "model: " in text
    assert "comment: set up a new laptop" in text


def test_report_prefill_survives_a_broken_health_probe(monkeypatch):
    shown = []
    monkeypatch.setattr("voiceio.health.check_health", lambda: (_ for _ in ()).throw(OSError("pa")))
    monkeypatch.setattr("voiceio.report.share", lambda text, yes=False: shown.append(text) or True)
    assert selftest.share_report(_failed(), yes=True)
    assert "selftest: FAILED at transcribe" in shown[0]


# ── setup ──

def test_after_setup_prints_what_it_heard(monkeypatch, capsys):
    r = selftest.Result([selftest.Stage("model", True, ""), selftest.Stage("transcribe", True, "")],
                        "I also offered to help")
    monkeypatch.setattr(selftest, "run", lambda **kw: r)
    events = []
    selftest.after_setup(interactive=False, progress=lambda step, **kw: events.append((step, kw)))
    assert 'voiceio heard: "I also offered to help"' in capsys.readouterr().out
    assert events == [("selftest", {"status": "ok", "heard": "'I also offered to help'"})]


def test_after_setup_failure_noninteractive_prints_hint(monkeypatch, capsys):
    monkeypatch.setattr(selftest, "run", lambda **kw: _failed())
    events = []
    selftest.after_setup(interactive=False, progress=lambda step, **kw: events.append(kw))
    out = capsys.readouterr().out
    assert "Selftest failed at the transcribe stage" in out
    assert selftest.REPORT_CMD in out
    assert events[0]["status"] == "error" and events[0]["stage"] == "transcribe"


def test_after_setup_skips_without_downloading(monkeypatch, capsys):
    monkeypatch.setattr(selftest, "model_downloaded", lambda name: False)
    monkeypatch.setattr(selftest, "_download", lambda name: pytest.fail("downloaded"))
    r = selftest.after_setup(interactive=False)
    assert r.skipped
    assert "Selftest skipped" in capsys.readouterr().out


def test_after_setup_never_raises(monkeypatch, capsys):
    def crash(**kw):
        raise RuntimeError("boom")
    monkeypatch.setattr(selftest, "run", crash)
    r = selftest.after_setup(interactive=False)
    assert not r.passed and "boom" in capsys.readouterr().out


def test_bare_yes_never_posts_without_report_flag(monkeypatch):
    """security M1: `doctor --selftest -y` must not post with no question."""
    from voiceio import selftest
    calls = []
    monkeypatch.setattr(selftest, "share_report", lambda r, **kw: calls.append(kw))
    monkeypatch.setattr("voiceio.report._interactive", lambda: False)
    failed = selftest.Result(stages=[selftest.Stage("model", False, "boom")])
    selftest.offer_report(failed, yes=True, force=False)
    assert calls == []
    selftest.offer_report(failed, yes=True, force=True)
    assert calls == [{"yes": True, "comment": ""}]


def test_selftest_report_line_hides_paths_and_escapes():
    from voiceio.report import _clean_answer, _scrub_paths
    line = "FAILED at model: cannot load /opt/models/my-finetune/model.bin \x1b[31mred"
    out = _clean_answer(_scrub_paths(line))
    assert "/opt/models" not in out and "<local path>" in out and "\x1b" not in out
    assert out.endswith("red")
    assert "https://voiceio.dev/install.sh" in _scrub_paths("see https://voiceio.dev/install.sh")


# ── second review: the public line, partial caches, odd inputs ──

def test_a_decode_error_never_reaches_the_report_line(on_disk):
    """The exception text stays local; the report gets the stage and its class."""
    r = selftest.run(_cfg(), typers=False, out=lambda _l: None,
                     build=_builder(error=DecodeError('unexpected token in "sample text"')))
    assert "sample text" in r.failed.detail
    line = selftest.report_line(r)
    assert line == "FAILED at transcribe: decode failed (DecodeError)"


def test_a_model_load_error_never_reaches_the_report_line(on_disk):
    err = OSError("cannot open /home/someone/private-run/model.bin")
    r = selftest.run(_cfg("cohere:/home/someone/private-run"), typers=False,
                     out=lambda _l: None, build=_builder(load_error=err))
    assert selftest.report_line(r) == "FAILED at model: model did not load (OSError)"


def test_a_failed_stage_without_public_text_shares_no_detail():
    r = selftest.Result([selftest.Stage("model", False, "secret detail /home/x")])
    assert selftest.report_line(r) == "FAILED at model: no details shared"


def test_skipped_report_line_names_no_model_path(monkeypatch):
    monkeypatch.setattr(selftest, "model_downloaded", lambda name: False)
    r = selftest.run(_cfg("cohere:/home/someone/run"), download=False, typers=False,
                     out=lambda _l: None, build=_builder("x"))
    assert selftest.report_line(r) == "not run (model not downloaded yet)"


def test_a_no_download_build_loads_local_files_only(monkeypatch):
    from voiceio.core import decoders
    seen = []
    monkeypatch.setattr(selftest, "model_downloaded", lambda name: True)

    def build(cfg):
        seen.append(decoders._LOCAL_ONLY)
        raise OSError("not cached")
    selftest.run(_cfg(), download=False, typers=False, out=lambda _l: None, build=build)
    selftest.run(_cfg(), download=True, typers=False, out=lambda _l: None, build=build)
    assert seen == [True, False] and decoders._LOCAL_ONLY is False


def _snapshot(tmp_path, files):
    d = tmp_path / "snap"
    d.mkdir()
    for name, text in files.items():
        (d / name).write_text(text)
    return d


_PROC = {"preprocessor_config.json": "{}", "tokenizer.json": "{}"}


@pytest.mark.parametrize("files, complete", [
    ({}, False),
    ({"config.json": "{}"}, False),
    ({"config.json": "{}", "model.safetensors": "w"}, False),   # no processor
    ({"config.json": "{}", "model.safetensors": "w", **_PROC}, True),
    ({"config.json": "{}", "model.safetensors": "w", "processor_config.json": "{}",
      "tokenizer.model": "t"}, True),
    ({"config.json": "{}", "model.safetensors": "w", "tokenizer.json": "{}"}, False),
    ({"config.json": "{}", "model.safetensors": "w", "preprocessor_config.json": "{}"}, False),
    ({"config.json": "{}", **_PROC, "model.safetensors.index.json":
      '{"weight_map": {"a": "model-00001.safetensors", "b": "model-00002.safetensors"}}',
      "model-00001.safetensors": "w"}, False),
    ({"config.json": "{}", **_PROC, "model.safetensors.index.json":
      '{"weight_map": {"a": "model-00001.safetensors"}}', "model-00001.safetensors": "w"}, True),
])
def test_a_partial_hf_snapshot_is_not_cached(monkeypatch, tmp_path, files, complete):
    """review: a cut download leaves a snapshot dir without its weights."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    snap = _snapshot(tmp_path, files)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    assert selftest._hf_cached("cohere-transcribe-2.0-nano") is complete


def test_a_local_lora_adapter_needs_its_base_cached(monkeypatch, tmp_path):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    adapter = tmp_path / "run" / "cohere"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text('{"base_model_name_or_path": "Org/base"}')

    def missing(*a, **k):
        raise OSError("not cached")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", missing)
    assert selftest._hf_cached(f"cohere:{adapter}") is False
    snap = _snapshot(tmp_path, {"config.json": "{}", "model.safetensors": "w", **_PROC})
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    assert selftest._hf_cached(f"cohere:{adapter}") is True


def test_an_oversized_wav_chunk_is_a_stage_failure(tmp_path, monkeypatch):
    """wave raises RuntimeError on a chunk longer than the file."""
    import struct
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF" + struct.pack("<I", 12) + b"WAVE" + b"JUNK" + struct.pack("<I", 99))
    monkeypatch.setattr(selftest.load_sample, "__defaults__", (bad,))
    stage, heard = selftest.check_transcribe(object())
    assert stage.ok is False and "unreadable" in stage.detail and heard is None


def test_an_unknown_home_in_a_model_path_never_crashes_the_check():
    name = "cohere:~missing_voiceio_example_user/run"
    hint = selftest._fix_for(RuntimeError("Could not determine home directory."), name)
    assert "doesn't exist" in hint and "huggingface" not in hint
    r = selftest.run(_cfg(name), typers=False, out=lambda _l: None,
                     build=_builder(load_error=RuntimeError("Could not determine home directory.")))
    assert r.failed is not None and r.failed.name == "model"
    assert "huggingface" not in r.failed.fix
