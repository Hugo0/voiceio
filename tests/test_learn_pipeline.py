"""The personalization pipeline end to end, with fake models."""
from __future__ import annotations

import json

import pytest
import wave

import numpy as np

from fakes import FakeDecoder
from voiceio import config
from voiceio.learn import augment, evaluate, metrics, review, store, train
from voiceio.learn.store import Segment


def _clip(name: str, secs: float, raw: str, text: str | None = None) -> None:
    config.RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    with wave.open(str(config.RECORDINGS_DIR / name), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.sin(np.arange(int(secs * 16000)) / 9) * 8000).astype(np.int16).tobytes())
    config.HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.HISTORY_PATH, "a") as f:
        f.write(json.dumps({"ts": 1.0, "text": text or raw, "raw": raw,
                            "duration": secs, "audio": name}) + "\n")


def test_clips_skip_missing_audio_and_strip_prefix():
    _clip("a.wav", 2, "hello kalchi", "[voice] Hello Kalshi")
    with open(config.HISTORY_PATH, "a") as f:
        f.write(json.dumps({"text": "no audio", "audio": "gone.wav"}) + "\n")
    clips = list(store.clips())
    assert [c.audio for c in clips] == ["a.wav"]
    assert clips[0].final == "Hello Kalshi"


def test_human_label_wins_over_later_teacher_label():
    store.add_label("a.wav", [Segment(0, 1, "human text")], "human")
    store.add_label("a.wav", [Segment(0, 1, "teacher text")], "teacher:x")
    assert store.load_labels()["a.wav"].text == "human text"


def test_windows_respect_whisper_limit():
    segs = tuple(Segment(i * 5, i * 5 + 4.5, f"s{i}") for i in range(12))  # 60s
    ws = store.windows(segs)
    assert all(w.end - w.start <= store.MAX_WINDOW_SECS for w in ws)
    assert " ".join(w.text for w in ws) == " ".join(s.text for s in segs)


def test_split_is_deterministic():
    assert store.split_of("x.wav") == store.split_of("x.wav")
    splits = {store.split_of(f"{i}.wav") for i in range(200)}
    assert splits == {"train", "dev", "test"}


def test_build_review_eval_export_flow(tmp_path):
    names = [f"{i:03d}.wav" for i in range(60)]
    for n in names:
        _clip(n, 3, "we use kalchi daily")
        store.add_label(n, [Segment(0, 3, "we use Kalshi daily")], "teacher:fake")

    items = review.queue(list(store.clips()), store.load_labels(), ["Kalshi"])
    assert items and items[0].reason.startswith("vocabulary")
    answers = iter(["We use Kalshi daily."] + [""] * 100)
    saved = review.run(items[:2], ask=lambda it: next(answers),
                       save=lambda clip, segs: store.add_label(clip.audio, segs, "human"))
    assert saved == 2

    ds = store.build_dataset()
    manifest = json.loads((ds / "manifest.json").read_text())
    assert sum(manifest["counts"].values()) == 60
    assert manifest["counts"]["test"] > 0

    dec = FakeDecoder()
    dec.transcribe.return_value = "we use kalchi daily"
    res = evaluate.evaluate(dec, ds, terms=["Kalshi"])
    assert res.clips == manifest["counts"]["test"]
    assert res.term_recall == 0.0 and res.wer > 0
    dec.transcribe.return_value = "We use Kalshi daily"
    assert evaluate.evaluate(dec, ds, terms=["Kalshi"]).term_recall == 1.0

    # Streaming replays through the dictation path and times stop→text.
    res = evaluate.evaluate(dec, ds, terms=["Kalshi"], limit=2, streaming=True, speed=100)
    assert res.mode == "streaming" and res.clips == 2 and res.failures == 0
    assert res.term_recall == 1.0 and len(res.waits) == 2
    assert "stop→text" in res.summary()

    counts = train.export(ds, tmp_path / "export")
    assert counts["train"] == manifest["counts"]["train"]
    row = json.loads((tmp_path / "export" / "train.jsonl").read_text().splitlines()[0])
    with wave.open(str(tmp_path / "export" / row["audio"])) as w:
        assert w.getframerate() == 16000 and w.getnframes() == 3 * 16000


class _FakeTTS:
    name = "fake"

    def synthesize(self, text, voice, speed):
        return (np.zeros(22050) + 100).astype(np.int16), 22050


def test_augment_caps_synthetic_share():
    n = augment.synthesize(["Kalshi", "HyperNEAT"], _FakeTTS(), per_term=5)
    assert n == 10
    rows = augment.rows(max_share=0.3, real_rows=7)
    assert len(rows) == 3  # 3 / (7 + 3) = 30%
    assert all("Kalshi" in r["text"] or "HyperNEAT" in r["text"] for r in rows)


def test_learn_jobs_reexec_into_an_idle_scope(monkeypatch):
    import sys

    from voiceio.cli import learn
    monkeypatch.delenv("VOICEIO_IDLE_SCOPE")
    monkeypatch.setattr(learn, "_in_constrained_cgroup", lambda: False)
    monkeypatch.setattr(learn, "_idle_scope_available", lambda: True)
    monkeypatch.setattr(sys, "orig_argv", ["python3", "-m", "voiceio", "learn", "label"])
    calls = []

    def fake_exec(file, argv):
        calls.append(argv)
        raise SystemExit  # execvp never returns

    monkeypatch.setattr(learn.os, "execvp", fake_exec)
    with pytest.raises(SystemExit):
        learn._yield_cpu()
    argv = calls[0]
    assert "CPUWeight=idle" in argv
    assert argv[argv.index("--") + 1:] == [sys.executable, "-m", "voiceio", "learn", "label"]
    assert learn.os.environ["VOICEIO_IDLE_SCOPE"] == "1"  # the child won't loop


def test_learn_jobs_stay_in_constrained_cgroup(tmp_path, monkeypatch):
    """A job already under MemoryMax/CPUQuota/CPUWeight=idle must not escape its cgroup."""
    from voiceio.cli import learn
    proc = tmp_path / "cgroup"
    proc.write_text("0::/user.slice/capped.service\n", encoding="utf-8")
    cg = tmp_path / "sys" / "user.slice" / "capped.service"
    cg.mkdir(parents=True)
    (cg / "cpu.idle").write_text("0\n", encoding="utf-8")
    (cg / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    (cg / "memory.max").write_text("max\n", encoding="utf-8")
    assert not learn._in_constrained_cgroup(proc, tmp_path / "sys")

    (cg / "memory.max").write_text("12884901888\n", encoding="utf-8")
    assert learn._in_constrained_cgroup(proc, tmp_path / "sys")

    monkeypatch.delenv("VOICEIO_IDLE_SCOPE")
    monkeypatch.setattr(learn, "_in_constrained_cgroup", lambda: True)
    monkeypatch.setattr(learn, "_idle_scope_available", lambda: True)
    monkeypatch.setattr(learn.os, "execvp", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("escaped cgroup")))
    learn._yield_cpu()


def test_promotion_requires_a_winning_eval():
    base = {"wer": 0.10, "term_recall": 0.40, "repetitions": 0, "clips": 44}
    better = {"wer": 0.101, "term_recall": 0.70, "repetitions": 0, "clips": 44}   # vocab win
    worse = {"wer": 0.13, "term_recall": 0.70, "repetitions": 0, "clips": 44}
    assert evaluate.promotion_verdict(better, base)[0]
    assert not evaluate.promotion_verdict(worse, base)[0]
    assert not evaluate.promotion_verdict({**better, "repetitions": 2}, base)[0]
    assert not evaluate.promotion_verdict({**better, "term_recall": 0.40}, base)[0]   # WER lost for nothing
    assert evaluate.promotion_verdict(base, base)[0]


def test_no_promotion_without_evidence():
    """A crashed decode scores 0% WER; an empty test split scores nothing."""
    base = {"wer": 0.10, "term_recall": 0.40, "repetitions": 0, "clips": 44}
    perfect = {"wer": 0.0, "term_recall": 1.0, "repetitions": 0}
    assert not evaluate.promotion_verdict({**perfect, "clips": 44, "failures": 3}, base)[0]
    assert not evaluate.promotion_verdict({**perfect, "clips": 40}, base)[0]      # other clips
    assert not evaluate.promotion_verdict({**perfect, "clips": 2}, {**base, "clips": 2})[0]


def test_latest_finds_runs_at_the_configured_beam():
    runs = store.learn_dir() / "runs"
    runs.mkdir(parents=True)
    for i, (dec, wer) in enumerate([("faster-whisper:small", 5), ("faster-whisper:small@beam2+draft", 2)]):
        (runs / f"eval-2026010{i}.json").write_text(json.dumps(
            {"decoder": dec, "dataset": "v0001", "wer": wer, "metrics": metrics.METRICS_VERSION}))
    assert evaluate.latest("small", "v0001")["wer"] == 5
    assert evaluate.latest("small", "v0001", beam=2)["wer"] == 2
    assert evaluate.latest("small", "v0001", beam=1) is None


def test_latest_eval_matches_model_dataset_and_mode():
    runs = store.learn_dir() / "runs"
    runs.mkdir(parents=True)
    for i, (dec, ds, mode) in enumerate([("faster-whisper:small", "v0001", "offline"),
                                         ("faster-whisper:small+draft", "v0001", "streaming"),
                                         ("faster-whisper:small", "v0002", "offline")]):
        (runs / f"eval-2026010{i}.json").write_text(json.dumps(
            {"decoder": dec, "dataset": ds, "mode": mode, "wer": i,
             "metrics": metrics.METRICS_VERSION}))
    (runs / "eval-20260109.json").write_text(json.dumps(   # newer, but stale scoring
        {"decoder": "faster-whisper:small", "dataset": "v0001", "wer": 9}))
    assert evaluate.latest("small", "v0001")["wer"] == 0
    assert evaluate.latest("small", "v0001", mode="streaming")["wer"] == 1
    assert evaluate.latest("medium", "v0001") is None


def test_build_drops_suspect_teacher_segments_but_trusts_humans():
    _clip("t.wav", 20, "x")
    store.add_label("t.wav", [Segment(0, 5, "ship the Kalshi bot"),
                              Segment(5, 6, "Thank you."),              # filler over silence
                              Segment(6, 7, "one two three four five six seven eight")],  # 8 w/s
                    "teacher:fake")
    _clip("h.wav", 6, "x")
    store.add_label("h.wav", [Segment(0, 5, "ship it"), Segment(5, 6, "Thank you.")], "human")
    dropped: dict[str, int] = {}
    kept = store._train_windows(store.load_labels()["t.wav"], dropped)
    assert [store._merge(g).text for g in kept] == ["ship the Kalshi bot"]
    assert dropped == {"filler hallucination": 1, "too many words for the audio": 1}
    teacher = store.Label("t.wav", (Segment(0, 5, "ship the Kalshi bot"),
                                    Segment(5, 6, "Thank you.")), "teacher:fake", 0)
    assert [store._merge(g).text for g in store._train_windows(teacher, {})] \
        == ["ship the Kalshi bot"]
    # A dropped segment between good ones splits the window: its audio (maybe
    # real speech) must never sit inside a window whose text omits it.
    mid = store.Label("m.wav", (Segment(0, 5, "hello there"),
                                Segment(5, 6, "one two three four five six seven eight"),
                                Segment(6, 10, "I am fine")), "teacher:fake", 0)
    groups = store._train_windows(mid, {})
    assert [(g[0].start, g[-1].end) for g in groups] == [(0, 5), (6, 10)]
    human = store._train_windows(store.load_labels()["h.wav"], {})
    assert [store._merge(g).text for g in human] == ["ship it Thank you."]


def test_lr_schedule_warms_up_then_decays_to_zero():
    f = train.lr_schedule(100)
    assert f(0) == 0.1 and f(9) == 1.0
    assert f(10) == 1.0 and 0.0 < f(55) < 1.0 and f(100) == 0.0


def test_pipeline_audit_attributes_changes_to_stages():
    from voiceio.core.pipeline import Pipeline, StageResult
    from voiceio.learn.store import Clip, Label

    class Swap:
        name, final_only = "swap", False

        def __init__(self, a, b):
            self.a, self.b = a, b

        def __call__(self, text, ctx):
            return StageResult(text.replace(self.a, self.b))

    clips = [Clip("a.wav", 0, 3, raw="we use kalchi", final="we used Kalshi!!"),
             Clip("b.wav", 0, 3, raw="no one knows", final="no one knows")]
    labels = {c.audio: Label(c.audio, (Segment(0, 3, ref),), "teacher:x", 0)
              for c, ref in zip(clips, ["we use Kalshi", "no one knows"])}
    pipeline = Pipeline([Swap("kalchi", "Kalshi"), Swap("one", "1")])
    audit = evaluate.pipeline_audit(clips, labels, pipeline)
    fix, harm = audit.stages
    assert (audit.clips, audit.raw_errors) == (2, 1)
    assert (fix.changed, fix.better, fix.worse) == (1, 1, 0)
    assert (harm.changed, harm.better, harm.worse) == (1, 0, 1)
    c = audit.committed  # vs. the local result: "used" is worse; "one" (not "1") better
    assert (c.changed, c.better, c.worse) == (2, 1, 1)
    assert "decoder output" in audit.summary()


def test_maintain_waits_for_enough_new_clips(monkeypatch, capsys):
    import argparse

    from voiceio.cli import learn as cli
    for i in range(6):
        _clip(f"{i}.wav", 3, "x")
        store.add_label(f"{i}.wav", [Segment(0, 3, "hello there")], "teacher:fake")
    ds = store.build_dataset()
    assert store.dataset_clips(ds) == {f"{i}.wav" for i in range(6)}
    _clip("new.wav", 3, "x")
    store.add_label("new.wav", [Segment(0, 3, "a new one")], "teacher:fake")

    monkeypatch.setattr(cli, "cmd_label", lambda args: None)
    monkeypatch.setattr(train, "missing_train_deps", lambda: [])
    monkeypatch.setattr(cli, "_train", lambda *a, **k: pytest.fail("must not retrain"))
    cli.cmd_maintain(argparse.Namespace(min_new=5, base="small", epochs=1))
    assert "1 new labeled clips since v0001" in capsys.readouterr().out


def test_maintain_without_train_extra_labels_and_exits_cleanly(monkeypatch, capsys):
    """A nightly timer must not fail every night, or spend an eval, over an
    optional install."""
    import argparse

    from voiceio.cli import learn as cli
    labeled = []
    monkeypatch.setattr(cli, "cmd_label", lambda args: labeled.append(True))
    monkeypatch.setattr(train, "missing_train_deps", lambda: ["torch", "peft"])
    monkeypatch.setattr(store, "build_dataset", lambda: pytest.fail("must not build"))
    monkeypatch.setattr(cli, "_run_eval", lambda *a, **k: pytest.fail("must not eval"))
    cli.cmd_maintain(argparse.Namespace(min_new=5, base="small", epochs=1))
    assert labeled and "python-voiceio[train]" in capsys.readouterr().out


def test_dev_mix_is_stable_per_row():
    assert train._row_draws("a.wav") == train._row_draws("a.wav")
    assert train._row_draws("a.wav") != train._row_draws("b.wav")
    assert all(0 <= x < 1 for x in train._row_draws("c.wav"))


def test_clip_without_windows_is_not_new_forever():
    _clip("long.wav", 40, "x")
    store.add_label("long.wav", [Segment(0, 40, "one very long segment")], "teacher:fake")
    ds = store.build_dataset()           # >28s segment: no windows, still considered
    assert "long.wav" in store.dataset_clips(ds)


def test_status_shows_scores_and_suggests_a_winning_run(capsys):
    import argparse

    from voiceio.cli import learn as cli
    _clip("s.wav", 3, "x")
    store.add_label("s.wav", [Segment(0, 3, "hi")], "teacher:fake")
    ds = store.build_dataset()
    run = store.learn_dir() / "models" / "v0001-small-x"
    (run / "ct2").mkdir(parents=True)
    runs = store.learn_dir() / "runs"
    runs.mkdir()
    for i, (dec, wer, rec) in enumerate([("faster-whisper:small", 0.10, 0.5),
                                         (f"faster-whisper:{run / 'ct2'}", 0.08, 0.8)]):
        (runs / f"eval-2026010{i}.json").write_text(json.dumps({
            "decoder": dec, "dataset": ds.name, "mode": "offline", "wer": wer,
            "term_recall": rec, "repetitions": 0, "clips": 5, "gold": 0,
            "metrics": metrics.METRICS_VERSION}))
    cli.cmd_status(argparse.Namespace())
    out = capsys.readouterr().out
    assert "small (active)" in out and "WER 8.0%" in out
    assert "next: voiceio learn promote v0001-small-x" in out


def test_status_never_suggests_whisper_over_another_decoder(capsys):
    import argparse

    from voiceio import config
    from voiceio.cli import learn as cli
    config.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CONFIG_PATH.write_text('[model]\nname = "parakeet-tdt-0.6b-v2"\n')
    _clip("s.wav", 3, "x")
    store.add_label("s.wav", [Segment(0, 3, "hi")], "teacher:fake")
    ds = store.build_dataset()
    run = store.learn_dir() / "models" / "v0001-small-x"
    (run / "ct2").mkdir(parents=True)
    runs = store.learn_dir() / "runs"
    runs.mkdir()
    for i, (dec, wer, rec) in enumerate([("sherpa:parakeet-tdt-0.6b-v2", 0.10, 0.5),
                                         (f"faster-whisper:{run / 'ct2'}", 0.08, 0.8)]):
        (runs / f"eval-2026010{i}.json").write_text(json.dumps({
            "decoder": dec, "dataset": ds.name, "mode": "offline", "wer": wer,
            "term_recall": rec, "repetitions": 0, "clips": 5, "gold": 0,
            "metrics": metrics.METRICS_VERSION}))
    cli.cmd_status(argparse.Namespace())
    out = capsys.readouterr().out
    assert "parakeet-tdt-0.6b-v2 (active)" in out and "WER 10.0%" in out
    assert "next: voiceio learn promote" not in out


def test_paired_comparison_reports_direction_and_uncertainty():
    clips = [f"{i}.wav" for i in range(20)]
    cur = {"per_clip": [{"file": f, "wer": 0.10} for f in clips]}
    clearly_better = {"per_clip": [{"file": f, "wer": 0.05} for f in clips]}
    p = evaluate.paired(clearly_better, cur)
    assert (p["better"], p["worse"], p["clips"]) == (20, 0, 20) and p["hi"] < 0
    mixed = {"per_clip": [{"file": f, "wer": 0.10 + (0.05 if i % 2 else -0.05)}
                          for i, f in enumerate(clips)]}
    p = evaluate.paired(mixed, cur)
    assert p["lo"] < 0 < p["hi"]
    base = {"wer": 0.1, "term_recall": 0.5, "repetitions": 0}
    _, table = evaluate.promotion_verdict({**base, **mixed}, {**base, **cur})
    assert "may be luck" in table
    assert evaluate.paired({"per_clip": []}, cur) is None


def test_wait_summary_p90_never_exceeds_max():
    r = evaluate.EvalResult("d", "test", waits=[2.54, 4.63, 3.45, 3.10, 6.83, 3.07])
    s = r.wait_summary()
    p90 = float(s.split("p90 ")[1].split("s")[0])
    assert p90 <= 6.83


def test_maintain_auto_promote_switches_restarts_and_says_how_to_undo(monkeypatch):
    import argparse

    from voiceio import feedback, service
    from voiceio.cli import learn as cli
    from voiceio.learn import evaluate
    for i in range(3):
        _clip(f"{i}.wav", 3, "x")
        store.add_label(f"{i}.wav", [Segment(0, 3, "hello there")], "teacher:fake")
    run = store.learn_dir() / "models" / "v0001-small-x"
    calls = []
    monkeypatch.setattr(cli, "cmd_label", lambda a: None)
    monkeypatch.setattr(cli, "_announce_learning", lambda min_new: None)
    monkeypatch.setattr(train, "missing_train_deps", lambda: [])
    monkeypatch.setattr(cli, "_run_eval", lambda *a, **k: evaluate.EvalResult("fake", "v0001"))
    monkeypatch.setattr(cli, "_train", lambda *a, **k: run)
    monkeypatch.setattr(evaluate, "promotion_verdict", lambda c, b: (True, "table"))
    monkeypatch.setattr(cli, "_promote", lambda run, force: calls.append(("promote", run)))
    monkeypatch.setattr(evaluate, "not_sure_enough", lambda c, b: "")
    monkeypatch.setattr(cli, "_dictation_is_back", lambda: True)
    monkeypatch.setattr(service, "is_installed", lambda: True)
    monkeypatch.setattr(service, "restart_when_idle", lambda: calls.append(("restart",)) or True)
    monkeypatch.setattr(feedback, "notify", lambda t, b, urgent=False: calls.append(("notify", b)))

    cli.cmd_maintain(argparse.Namespace(min_new=1, base="small", epochs=1, auto_promote=True))
    assert calls[:2] == [("promote", "v0001-small-x"), ("restart",)]
    assert "voiceio learn rollback" in calls[2][1]

    # The gate's own re-check refuses: no restart, no "switched" notification,
    # and no crash (the nightly unit must not fail).
    calls.clear()

    def refuse(run, force):
        raise SystemExit("evaluate both models first")
    monkeypatch.setattr(cli, "_promote", refuse)
    cli.cmd_maintain(argparse.Namespace(min_new=1, base="small", epochs=1, auto_promote=True))
    assert calls == []


def _spec_and_name(runtime: str, run, decoding: str = "") -> tuple[str, str]:
    """A fine-tune's `[model] name`, and what its real decoder calls itself."""
    from voiceio.core.decoders.sherpa import GREEDY, features
    if runtime == "ct2":
        return str(run / "ct2"), f"faster-whisper:{run / 'ct2'}"
    if runtime == "cohere":
        return f"cohere:{run / 'cohere'}", run.name
    greedy = decoding == GREEDY or not (decoding or features().length_reward)
    return f"sherpa:{run / 'sherpa'}", f"sherpa:{run.name}" + (f"@{GREEDY}" if greedy else "")


def _run_dir(parent, name: str, runtime: str):
    d = parent / name / runtime
    d.mkdir(parents=True)
    for f in ("model.bin", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx",
              "tokens.txt", "adapter_config.json"):
        (d / f).write_text("x")
    return parent / name


def _real_gate(monkeypatch, texts: dict[str, str]) -> list[str]:
    """Maintenance with only the models faked: `texts` says what each decoder
    (by its own name) hears in every clip. Returns the names that decoded."""
    from voiceio import feedback, service
    from voiceio.cli import learn as cli
    from voiceio.core import decoders
    by_split: dict[str, list[str]] = {"train": [], "dev": [], "test": []}
    for i in range(400):
        by_split[store.split_of(f"{i}.wav")].append(f"{i}.wav")
    for name in [n for split in by_split.values() for n in split[:32]]:
        _clip(name, 3, "x")
        store.add_label(name, [Segment(0, 3, "hello there my friend")], "teacher:fake")
    names = {model: name for model, name in texts}
    used = []

    def build(cfg, lanes=None):
        dec = FakeDecoder()
        dec.name = names[cfg.name]
        dec.transcribe.return_value = texts[cfg.name, dec.name]
        used.append(cfg.name)
        return dec
    monkeypatch.setattr(decoders, "build_decoder", build)
    monkeypatch.setattr(cli, "cmd_label", lambda a: None)
    monkeypatch.setattr(cli, "_announce_learning", lambda min_new: None)
    monkeypatch.setattr(cli, "_missing_train_deps", lambda base: ([], ""))
    monkeypatch.setattr(cli, "_retrain_base", lambda c: "small")
    monkeypatch.setattr(service, "is_installed", lambda: False)
    monkeypatch.setattr(service, "restart_when_idle", lambda: True)
    monkeypatch.setattr(feedback, "notify", lambda *a, **k: None)
    return used


_RIGHT, _WRONG, _WORSE = "hello there my friend", "hello there my fiend", "hollow bear"


@pytest.mark.parametrize("runtime, decoding", [
    ("ct2", ""), ("sherpa", ""), ("sherpa", "greedy_search"), ("sherpa", "modified_beam_search"),
    ("cohere", "")])
@pytest.mark.parametrize("heard, wins", [(_RIGHT, True), (_WORSE, False)])
def test_maintain_judges_a_fresh_fine_tune_by_the_real_gate(
        monkeypatch, tmp_path, runtime, decoding, heard, wins):
    """Fine-tune against fine-tune, in folders of the same name: evaluation,
    verdict and promotion are real. From 2026-10-10 on the verdict never saw how
    many clips a fresh run had, so no scheduled retrain could win; and neither a
    Cohere nor a greedy Parakeet run's saved scores were found again."""
    import argparse

    from voiceio.cli import learn as cli
    old, old_name = _spec_and_name(runtime, _run_dir(tmp_path / "elsewhere", "v0001-x", runtime), decoding)
    run = store.learn_dir() / "models" / "v0001-x"
    new, new_name = _spec_and_name(runtime, run, decoding)
    used = _real_gate(monkeypatch, {(old, old_name): _WRONG, (new, new_name): heard})
    monkeypatch.setattr(cli, "_train", lambda ds, **k: _run_dir(run.parent, run.name, runtime))
    config.set_value("model", "name", old)
    if decoding:
        config.set_value("model", "decoding", decoding)

    cli.cmd_maintain(argparse.Namespace(min_new=1, base="small", epochs=1, auto_promote=True))
    assert used == [old, new]               # each decoded: no score passed on by name
    assert config.load().model.name == (new if wins else old)


def test_only_complete_comparable_scores_can_promote(monkeypatch):
    import argparse

    from voiceio.cli import learn as cli
    run = _run_dir(store.learn_dir() / "models", "v0001-x", "ct2")
    new, new_name = _spec_and_name("ct2", run)
    used = _real_gate(monkeypatch, {("small", "faster-whisper:small"): _WRONG, (new, new_name): _RIGHT})
    ds = store.build_dataset()
    cli._run_eval(None, ds)
    cli._run_eval(new, ds, limit=5)         # `learn eval --limit`: shown, not trusted
    assert evaluate.latest(new, ds.name)["clips"] == 5 < len(store.read_split(ds, "test"))
    with pytest.raises(SystemExit, match="all the test clips"):
        cli.cmd_promote(argparse.Namespace(run=run.name, force=False))
    cli._run_eval(new, ds)
    cli.cmd_promote(argparse.Namespace(run=run.name, force=False))
    assert config.load().model.name == new and used == ["small", new, new]


def test_scores_from_another_dataset_of_the_same_name_do_not_count():
    for name in ("a.wav", "b.wav"):
        _clip(name, 3, "x")
        store.add_label(name, [Segment(0, 3, "hi")], "teacher:fake")
    ds = store.build_dataset()
    clip = next(c.path for c in store.clips() if c.audio == "a.wav")
    (ds / "test.jsonl").write_text(json.dumps({"file_name": str(clip), "text": "hi"}) + "\n")
    res = evaluate.EvalResult("faster-whisper:small", ds.name, clips=1, per_clip=[{"file": "b.wav"}])
    evaluate.save(res, "small")
    assert evaluate.latest("small", ds.name) and not evaluate.latest("small", ds.name, complete=True)
    evaluate.save(evaluate.EvalResult("faster-whisper:small", ds.name, clips=1,
                                      per_clip=[{"file": "a.wav"}]), "small")
    assert evaluate.latest("small", ds.name, complete=True)


def test_a_failed_decode_gets_one_more_try_and_never_blocks_learning(monkeypatch):
    import argparse

    from voiceio.cli import learn as cli
    run = store.learn_dir() / "models" / "v0001-x"
    new, new_name = _spec_and_name("ct2", run)
    _real_gate(monkeypatch, {("small", "faster-whisper:small"): _WRONG, (new, new_name): _RIGHT})
    monkeypatch.setattr(cli, "_train", lambda ds, **k: _run_dir(run.parent, run.name, "ct2"))
    monkeypatch.setattr(cli, "_finished_run", lambda ds, base: run if run.exists() else None)
    real, broken = cli._run_eval, [True, True, False]

    def flaky(model, ds):
        res = real(model, ds)
        if model and broken.pop(0):     # the fine-tune fails one clip
            res.failures = 1
            for path in sorted((store.learn_dir() / "runs").glob("eval-*.json"))[-1:]:
                path.write_text(json.dumps(json.loads(path.read_text()) | {"failures": 1}))
        return res
    monkeypatch.setattr(cli, "_run_eval", flaky)
    args = argparse.Namespace(min_new=1, base="small", epochs=1, auto_promote=True)
    cli.cmd_maintain(args)
    assert cli._pending_dataset() is not None and config.load().model.name == "small"
    cli.cmd_maintain(args)                                  # fails again: let it go
    assert cli._pending_dataset() is None and config.load().model.name == "small"
    cli._set_pending(store.latest_dataset())
    cli.cmd_maintain(args)                                  # decodes everything: wins
    assert config.load().model.name == new


def test_the_verdict_refuses_scores_that_cannot_be_compared():
    def scores(files, **k):
        return {"wer": 0.1, "term_recall": 0.5, "repetitions": 0, "clips": len(files),
                "per_clip": [{"file": f, "wer": 0.1} for f in files], "ref_words": 50} | k
    before = scores("abcdef")
    assert evaluate.promotion_verdict(scores("abcdef", wer=0.05), before)[0]
    for better, base in [(scores("bcdefg", wer=0.0), before),                       # other clips
                         (scores("abcdef", wer=0.0), before | {"failures": 1}),
                         (scores("abcdef", ref_words=0), before | {"ref_words": 0})]:   # silence
        ok, why = evaluate.promotion_verdict(better, base)
        assert not ok and "not enough evidence" in why


def test_scores_saved_before_models_were_recorded_count_only_for_our_own_runs(tmp_path):
    runs = store.learn_dir() / "runs"
    runs.mkdir(parents=True)
    (runs / "eval-20261201-030000.json").write_text(json.dumps(
        {"decoder": "v0001-x", "dataset": "v0001", "wer": 0.1, "metrics": metrics.METRICS_VERSION}))
    ours = _run_dir(store.learn_dir() / "models", "v0001-x", "cohere")
    other = _run_dir(tmp_path / "elsewhere", "v0001-x", "cohere")
    assert evaluate.latest(f"cohere:{ours / 'cohere'}", "v0001")["wer"] == 0.1
    assert evaluate.latest(f"cohere:{other / 'cohere'}", "v0001") is None
    assert evaluate.latest(f"cohere:{ours / 'cohere'}", "v0001", complete=True) is None   # shown, not promoted on


def test_two_evals_in_the_same_second_are_both_kept():
    paths = {evaluate.save(evaluate.EvalResult("d", "v0001"), "small") for _ in range(5)}
    assert len(paths) == 5 and all(p.exists() for p in paths)
    from voiceio.learn.summary import _EVAL_FILE
    assert all(_EVAL_FILE.match(p.name) for p in paths)


def test_promote_and_rollback_run_on_promote_with_the_model(monkeypatch, tmp_path):
    import argparse

    from voiceio import config
    from voiceio.cli import learn as cli
    run = store.learn_dir() / "models" / "v0002-small-x" / "ct2"
    run.mkdir(parents=True)
    (run / "model.bin").write_text("")
    out = tmp_path / "hook.txt"
    config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config.CONFIG_PATH.write_text(f'[learn]\non_promote = "echo $VOICEIO_MODEL >> {out}"\n')
    cli.cmd_promote(argparse.Namespace(run="v0002-small-x", force=True))
    cli.cmd_rollback(argparse.Namespace())
    assert out.read_text().split() == [str(run), "small"]


def _maintain_calls(monkeypatch, min_new_clips: int = 3) -> dict:
    """Run-ready maintain with labeling/training/eval faked; records what they got."""

    from voiceio.cli import learn as cli
    for i in range(min_new_clips):
        _clip(f"{i}.wav", 3, "x")
        store.add_label(f"{i}.wav", [Segment(0, 3, "hello there")], "teacher:fake")
    got: dict = {}
    monkeypatch.setattr(cli, "cmd_label", lambda a: got.update(teacher=a.teacher))
    monkeypatch.setattr(cli, "_announce_learning", lambda min_new: got.update(announced=min_new))
    monkeypatch.setattr(train, "missing_train_deps", lambda: [])
    monkeypatch.setattr(cli, "_run_eval", lambda *a, **k: evaluate.EvalResult("fake", "v0001"))
    monkeypatch.setattr(cli, "_train", lambda ds, **k: got.update(k) or store.learn_dir() / "r")
    monkeypatch.setattr(evaluate, "promotion_verdict", lambda c, b: (False, "table"))
    return got


def _parakeet_maintain(monkeypatch, missing=()) -> tuple[dict, object]:
    """Run-ready maintain while Parakeet dictates, labeling, training and eval
    faked; returns (what they got, the run training writes)."""

    from voiceio.cli import learn as cli
    from voiceio.learn import parakeet
    for i in range(3):
        _clip(f"{i}.wav", 3, "x")
        store.add_label(f"{i}.wav", [Segment(0, 3, "hello there")], "teacher:fake")
    config.set_value("model", "name", "parakeet-tdt-0.6b-v2")
    run = store.learn_dir() / "models" / "v0001-parakeet-tdt-0.6b-v2-20261206-0215"
    got: dict = {"evals": []}

    def fake_train(ds, **k):
        got.update(k)
        (run / "sherpa").mkdir(parents=True)
        for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
            (run / "sherpa" / name).write_text("x")
        (run / "train.json").write_text(json.dumps({"base": k["base"]}))
        return run
    monkeypatch.setattr(cli, "cmd_label", lambda a: got.update(labeled=True))
    monkeypatch.setattr(cli, "_announce_learning", lambda min_new: None)
    monkeypatch.setattr(train, "missing_train_deps", lambda: pytest.fail("asked for Whisper's"))
    monkeypatch.setattr(parakeet, "missing_parakeet_deps",
                        lambda python=None: got.update(python=python) or list(missing))
    monkeypatch.setattr(cli, "_train", fake_train)
    monkeypatch.setattr(cli, "_run_eval", lambda model, ds: got["evals"].append(model)
                        or evaluate.EvalResult("fake", ds.name))
    monkeypatch.setattr(evaluate, "promotion_verdict", lambda c, b: (True, "table"))
    monkeypatch.setattr(cli, "_promote", lambda run, force: got.update(promoted=run))
    monkeypatch.setattr(evaluate, "not_sure_enough", lambda c, b: "")
    monkeypatch.setattr(cli, "_train_accelerator", lambda: True)
    return got, run


def test_maintain_retrains_the_parakeet_model_dictation_uses(monkeypatch):
    """Parakeet dictating used to mean label only. Now it retrains like
    Whisper: min_new, eval on the held-out clips, promote only a winner."""
    import argparse
    import sys

    from voiceio.cli import learn as cli
    got, run = _parakeet_maintain(monkeypatch)
    cli.cmd_maintain(argparse.Namespace(min_new=3, base=None, epochs=None, auto_promote=True))
    assert got["base"] == "parakeet-tdt-0.6b-v2" and got["epochs"] == 4   # not [learn] base
    assert got["python"] == sys.executable          # no [learn] python: voiceio's own
    assert got["evals"] == [None, f"sherpa:{run}/sherpa"]   # the active model, then the run
    assert got["promoted"] == run.name


def test_maintain_retrains_a_parakeet_fine_tune_from_the_stock_model(monkeypatch):
    import argparse

    from voiceio.cli import learn as cli
    got, run = _parakeet_maintain(monkeypatch)
    older = store.learn_dir() / "models" / "v0000-parakeet-tdt-0.6b-v2-20261129-0215"
    (older / "sherpa").mkdir(parents=True)
    (older / "train.json").write_text(json.dumps({"base": "parakeet-tdt-0.6b-v2",
                                                  "base_id": "nvidia/parakeet-tdt-0.6b-v2"}))
    config.set_value("model", "name", f"sherpa:{older}/sherpa")
    cli.cmd_maintain(argparse.Namespace(min_new=3, base=None, epochs=None))
    assert got["base"] == "parakeet-tdt-0.6b-v2"
    assert got["evals"] == [None, f"sherpa:{run}/sherpa"]
    assert "promoted" not in got                    # no --auto-promote: it only says so


def test_maintain_without_parakeet_packages_labels_and_says_where_to_get_them(monkeypatch, capsys):
    import argparse
    import os

    from voiceio.cli import learn as cli
    got, run = _parakeet_maintain(monkeypatch, missing=["torch", "nemo"])
    config.set_value("learn", "python", "~/venvs/nemo/bin/python")
    monkeypatch.setattr(store, "build_dataset", lambda: pytest.fail("must not build"))
    cli.cmd_maintain(argparse.Namespace(min_new=3, base=None, epochs=None))
    out = capsys.readouterr().out
    python = os.path.expanduser("~/venvs/nemo/bin/python")
    assert got["labeled"] and got["python"] == python and got["evals"] == []
    assert out.count("needs torch, nemo") == 1 and "[learn] python" in out and python in out


@pytest.mark.parametrize("python", ["", "~/venvs/nemo/bin/python"])
def test_maintain_without_a_gpu_retrains_parakeet_only_with_learn_python(monkeypatch, capsys, python):
    """No CUDA and no MPS: a CPU fine-tune would hold the machine for hours,
    so maintain only labels unless [learn] python was set on purpose."""
    import argparse

    from voiceio.cli import learn as cli
    got, run = _parakeet_maintain(monkeypatch)
    monkeypatch.setattr(cli, "_train_accelerator", lambda: False)
    if python:
        config.set_value("learn", "python", python)
    cli.cmd_maintain(argparse.Namespace(min_new=3, base=None, epochs=None))
    out = capsys.readouterr().out
    assert got["labeled"]
    if python:
        assert got["base"] == "parakeet-tdt-0.6b-v2"
    else:
        assert "base" not in got and got["evals"] == []
        assert out.count("no CUDA GPU or Apple MPS") == 1


def _learn_config(**values) -> None:
    for key, value in values.items():
        config.set_value("learn", key, value)


def test_maintain_trains_what_learn_config_says(monkeypatch):
    import argparse

    from voiceio.cli import learn as cli
    _learn_config(base="medium.en", teacher="large-v3", epochs=2, min_new=3)
    got = _maintain_calls(monkeypatch)
    cli.cmd_maintain(argparse.Namespace(min_new=None, base=None, epochs=None))
    assert got == {"teacher": "large-v3", "announced": 3, "base": "medium.en", "epochs": 2}


def test_maintain_config_min_new_gates_retraining(monkeypatch, capsys):
    import argparse

    from voiceio.cli import learn as cli
    _learn_config(min_new=4)
    got = _maintain_calls(monkeypatch)
    cli.cmd_maintain(argparse.Namespace(min_new=None, base=None, epochs=None))
    assert "base" not in got and "retraining waits for 4" in capsys.readouterr().out
    assert got["teacher"] is None                     # empty: the default teacher


def test_maintain_flags_override_learn_config(monkeypatch):
    import argparse

    from voiceio.cli import learn as cli
    _learn_config(base="medium.en", epochs=2, min_new=100)
    got = _maintain_calls(monkeypatch)
    cli.cmd_maintain(argparse.Namespace(min_new=3, base="tiny", epochs=7))
    assert (got["announced"], got["base"], got["epochs"]) == (3, "tiny", 7)


@pytest.mark.parametrize("values, message", [
    ({"epochs": 0}, "epochs must be at least 1"),
    ({"min_new": 0}, "min_new must be at least 1"),
    ({"base": ""}, "base must name a model"),
])
def test_maintain_rejects_bad_learn_config(monkeypatch, values, message):
    import argparse

    from voiceio.cli import learn as cli
    _learn_config(**values)
    got = _maintain_calls(monkeypatch)
    with pytest.raises(SystemExit, match=message):
        cli.cmd_maintain(argparse.Namespace(min_new=None, base=None, epochs=None))
    assert got == {}                                  # refused before any work


def test_english_only_base_needs_english(monkeypatch):
    import argparse

    from voiceio.cli import learn as cli
    _learn_config(base="small.en")
    config.set_value("model", "language", "de")
    _maintain_calls(monkeypatch)
    with pytest.raises(SystemExit, match="English-only"):
        cli.cmd_maintain(argparse.Namespace(min_new=None, base=None, epochs=None))


def test_english_only_bases_train_without_language_prefix():
    assert train.HF_BASE["medium.en"] == "openai/whisper-medium.en"
    cfg = train.TrainConfig(language="en")
    assert train._prefix(51865, cfg) == {"language": "en", "task": "transcribe"}
    assert train._prefix(51864, cfg) == {}            # *.en: <|startoftranscript|> only


def test_schedule_on_states_the_configured_threshold(monkeypatch, capsys):
    import argparse

    from voiceio import service
    from voiceio.cli import learn as cli
    _learn_config(min_new=20)
    monkeypatch.setattr(train, "missing_train_deps", lambda: [])
    monkeypatch.setattr(service, "install_learn_timer", lambda auto_promote: True)
    monkeypatch.setattr(service, "learn_schedule_summary", lambda: "daily at 03:30")
    cli.cmd_schedule(argparse.Namespace(state="on", at=None, every=None, auto_promote=False))
    assert "retrains once 20+ clips are new" in capsys.readouterr().out


def test_maintain_records_the_run(monkeypatch):
    """`learn report` reads what the last run did from its own record."""
    import argparse

    from voiceio.cli import learn as cli
    from voiceio.learn import lastrun

    def label(a):
        _clip("new.wav", 3, "x")
        store.add_label("new.wav", [Segment(0, 3, "a new one")], "teacher:fake")
    monkeypatch.setenv("INVOCATION_ID", "abc")
    monkeypatch.setattr(cli, "cmd_label", label)
    monkeypatch.setattr(cli, "_announce_learning", lambda min_new: None)
    monkeypatch.setattr(train, "missing_train_deps", lambda: ["torch"])
    cli.cmd_maintain(argparse.Namespace(min_new=5, base="small", epochs=1))
    rec = lastrun.read()
    assert rec["outcome"] == "labelled" and rec["labelled"] == 1 and rec["scheduled"] is True
    assert rec["ended"] >= rec["started"]

    monkeypatch.setattr(cli, "cmd_label", lambda a: None)
    cli.cmd_maintain(argparse.Namespace(min_new=5, base="small", epochs=1))
    assert lastrun.read()["outcome"] == "skipped"

    def boom(a):
        raise RuntimeError("teacher crashed")
    monkeypatch.setattr(cli, "cmd_label", boom)
    with pytest.raises(RuntimeError):
        cli.cmd_maintain(argparse.Namespace(min_new=5, base="small", epochs=1))
    assert lastrun.read()["outcome"] == "failed"

    with pytest.raises(SystemExit):   # a bad setting fails the run too
        cli.cmd_maintain(argparse.Namespace(min_new=0, base="small", epochs=1))
    assert lastrun.read()["outcome"] == "failed"


def test_maintain_records_a_retrain(monkeypatch):
    import argparse

    from voiceio.cli import learn as cli
    from voiceio.learn import lastrun
    _maintain_calls(monkeypatch)
    cli.cmd_maintain(argparse.Namespace(min_new=1, base="small", epochs=1))
    assert lastrun.read()["outcome"] == "retrained"


def test_when_idle_worker_leaves_the_record_to_its_parent(monkeypatch):
    import argparse

    from voiceio.cli import learn as cli
    from voiceio.learn import lastrun, quiet
    monkeypatch.setenv(quiet.WORKER_ENV, "1")
    monkeypatch.setattr(cli, "cmd_label", lambda a: None)
    monkeypatch.setattr(cli, "_announce_learning", lambda min_new: None)
    monkeypatch.setattr(train, "missing_train_deps", lambda: ["torch"])
    cli.cmd_maintain(argparse.Namespace(min_new=5, base="small", epochs=1, when_idle=True))
    assert lastrun.read() is None
