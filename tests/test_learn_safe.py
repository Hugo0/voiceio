"""An unattended learning run must not leave the user worse off."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pytest

from test_learn_pipeline import _RIGHT, _WRONG, _clip, _real_gate, _run_dir, _spec_and_name
from voiceio import config, power
from voiceio.cli import learn as cli
from voiceio.learn import evaluate, quiet, store, switching, testset, train
from voiceio.learn.store import Segment


class _Hears:
    """A decoder that hears `text` in everything."""
    name = "fake"

    def __init__(self, text):
        self.text = text

    def decode(self, audio, final, bias):
        return self


_ARGS = argparse.Namespace(min_new=1, base="small", epochs=1, auto_promote=True)


@pytest.fixture
def night(monkeypatch):
    """A scheduled run with a fine-tune that is truly better."""
    from voiceio import feedback
    run = store.learn_dir() / "models" / "v0001-x"
    new, name = _spec_and_name("ct2", run)
    used = _real_gate(monkeypatch, {("small", "faster-whisper:small"): _WRONG, (new, name): _RIGHT})
    said, trained = [], []

    def fake_train(ds, **k):
        trained.append(ds.name)
        return _run_dir(run.parent, run.name, "ct2")
    monkeypatch.setattr(cli, "_train", fake_train)
    monkeypatch.setattr(cli, "_no_room", lambda ds, base: "")
    monkeypatch.setattr(feedback, "notify", lambda title, body, **k: said.append(f"{title}: {body}"))
    return argparse.Namespace(run=run, new=new, used=used, said=said, trained=trained)


def _switch_to(name: str) -> None:
    switching.switch(name)


def _windows(n: int, secs: float = 20):
    ds = store.learn_dir() / "datasets" / "v0009"
    ds.mkdir(parents=True)
    for split, count in (("train", n), ("dev", 0), ("test", 0)):
        (ds / f"{split}.jsonl").write_text("".join(
            json.dumps({"file_name": f"{i}.wav", "start": 0, "end": secs, "text": "x"}) + "\n"
            for i in range(count)))
    return ds


@pytest.mark.parametrize("base", ["small", "parakeet-tdt-0.6b-v2", "cohere-transcribe-2.0-nano"])
def test_the_room_training_needs_is_known_before_it_starts(monkeypatch, base):
    ds = _windows(3000)
    monkeypatch.setattr("voiceio.retention._free_gb", lambda p: 200)
    assert cli._no_room(ds, base) == ""
    monkeypatch.setattr("voiceio.retention._free_gb", lambda p: 6)
    assert "this disk has 6.0 GB" in cli._no_room(ds, base)


def test_a_disk_that_is_too_full_trains_nothing_and_says_so(night, monkeypatch):
    monkeypatch.setattr(cli, "_no_room", lambda ds, base: "training needs 3 GB")
    cli.cmd_maintain(_ARGS)
    assert not night.trained and not night.used and "disk is too full" in night.said[0]
    assert cli._pending_dataset() is not None       # next week, with more room
    assert config.load().model.name == "small"


def test_a_run_cleans_up_after_itself_but_keeps_what_was_used(monkeypatch):
    models = store.learn_dir() / "models"
    for i in range(1, 8):
        run = _run_dir(models, f"v000{i}-small-x", "ct2")
        if i != 1:
            (run / "scheduled").touch()
            os.utime(run / "scheduled", (i, i))
    _switch_to(str(models / "v0002-small-x" / "ct2"))
    config.set_value("model", "name", str(models / "v0003-small-x" / "ct2") + "/")   # spelled otherwise
    exports = store.learn_dir() / "exports"
    for name in ("tts", "v0006", "v0007", "v0008"):
        (exports / name).mkdir(parents=True)
    for name in ("v0007", "v0008"):
        (exports / name / "scheduled").touch()
    cli._tidy(keep=store.learn_dir() / "datasets" / "v0008")
    # 1: trained by hand. 2: was in use. 3: in use. 4: neither. 5 to 7: the last three.
    assert sorted(p.name[4] for p in models.glob("v*")) == list("123567")
    # v0006 was exported by hand (`train --remote`); v0008 is being worked on.
    assert sorted(p.name for p in exports.iterdir()) == ["tts", "v0006", "v0008"]


def test_a_model_you_used_stays_after_a_rollback():
    models = store.learn_dir() / "models"
    for i in range(1, 6):
        (_run_dir(models, f"v000{i}-small-x", "ct2") / "scheduled").touch()
    switching.switch(str(models / "v0001-small-x" / "ct2"))
    switching.roll_back()
    cli._tidy()
    assert sorted(p.name[4] for p in models.glob("v*")) == list("1345")


def test_training_you_take_over_is_yours(monkeypatch):
    ds = _windows(1)
    run = store.learn_dir() / "models" / f"{ds.name}-small-20261201-0330"
    export = store.learn_dir() / "exports" / ds.name
    for folder in (run, export):
        folder.mkdir(parents=True)
        (folder / "scheduled").touch()
    for name in ("train.jsonl", "dev.jsonl", train.HOTWORDS_FILE):
        (export / name).write_text("")
    monkeypatch.setattr(train, "require_train_deps", lambda: None)
    monkeypatch.setattr(train, "train", lambda folder, run, cfg: run / "hf")
    monkeypatch.setattr(train, "convert", lambda hf, out: out)
    assert cli._train(ds, base="small") == run
    assert not (run / "scheduled").exists() and not (export / "scheduled").exists()


def test_copied_windows_are_enough_to_carry_on(night, monkeypatch):
    ds = store.build_dataset()
    cli._set_pending(ds)
    train.export(ds, cli._export_dir(ds))
    os.unlink(store.read_split(ds, "train")[0]["file_name"])
    cli.cmd_maintain(_ARGS)
    assert night.trained == [ds.name]       # not built again, which would lose the checkpoint


def test_half_done_work_of_earlier_weeks_is_deleted():
    models = store.learn_dir() / "models"
    for name in ("v0001-small-20261201-0330", "v0002-small-20261208-0330"):
        (models / name).mkdir(parents=True)
        (models / name / "scheduled").touch()
    (models / "v0001-small-20261130-1200").mkdir()      # started by hand
    cli._tidy(keep=store.learn_dir() / "datasets" / "v0002")
    assert sorted(p.name for p in models.glob("v*")) == [
        "v0001-small-20261130-1200", "v0002-small-20261208-0330"]


def test_only_the_encoder_cache_that_is_written_counts_as_there(tmp_path):
    with open(tmp_path / "encoder-cache.f16", "wb") as f:
        f.truncate(10**9)
    assert cli._on_disk(tmp_path) < 10**6


def test_a_clear_win_switches(night):
    cli.cmd_maintain(_ARGS)
    assert config.load().model.name == night.new and "switched" in night.said[-1]


def _scores(wers, **k):
    return {"wer": float(np.mean(wers)), "term_recall": 0.5, "repetitions": 0, "clips": len(wers),
            "ref_words": 500, "per_clip": [{"file": str(i), "wer": w} for i, w in enumerate(wers)]} | k


def test_luck_is_not_enough_to_switch_unasked():
    before = _scores([0.1] * 40)
    assert evaluate.not_sure_enough(_scores([0.05] * 40), before) == ""
    few, few_before = _scores([0.05] * 10), _scores([0.1] * 10)
    assert evaluate.promotion_verdict(few, few_before)[0]
    assert "10 test clips" in evaluate.not_sure_enough(few, few_before)
    mixed = _scores([0.0, 0.19] * 20)       # half a point better on average
    assert evaluate.promotion_verdict(mixed, before)[0]
    assert "luck" in evaluate.not_sure_enough(mixed, before)


def test_a_much_slower_model_does_not_win():
    before = _scores([0.2] * 40, rtf=14.0)
    ok, table = evaluate.promotion_verdict(_scores([0.1] * 40, rtf=1.2), before)
    assert not ok and "much slower" in table and "1.2x realtime" in table
    assert evaluate.promotion_verdict(_scores([0.1] * 40, rtf=12.0), before | {"rtf": 60.0})[0]


def test_scores_with_another_word_list_are_not_compared():
    _clip("a.wav", 3, "x")
    store.add_label("a.wav", [Segment(0, 3, "hi")], "teacher:fake")
    ds = store.build_dataset()
    clip = next(store.clips())
    (ds / "test.jsonl").write_text(json.dumps({"file_name": str(clip.path), "text": "hi"}) + "\n")
    evaluate.save(evaluate.EvalResult("faster-whisper:small", ds.name, clips=1, per_clip=[
        {"file": "a.wav"}], vocabulary=evaluate.terms_id(["Kalshi"]), texts=testset.texts_id(testset.rows(ds))), "small")
    assert evaluate.latest("small", ds.name, complete=True, vocabulary=evaluate.terms_id(["Kalshi"]))
    assert not evaluate.latest("small", ds.name, complete=True, vocabulary=evaluate.terms_id(["Kubectl"]))


def test_after_a_rollback_it_asks_until_the_next_promote(night, monkeypatch):
    cli.cmd_maintain(_ARGS)
    cli.cmd_rollback(argparse.Namespace())
    assert config.load().model.name == "small"
    cli._set_pending(store.latest_dataset())
    monkeypatch.setattr(cli, "_finished_run", lambda ds, base: night.run)
    cli.cmd_maintain(_ARGS)
    assert config.load().model.name == "small" and "voiceio learn promote v0001-x" in night.said[-1]
    cli.cmd_promote(argparse.Namespace(run="v0001-x", force=False))
    assert not switching.paused_path().exists()


def test_a_model_that_does_not_start_is_undone(night, monkeypatch):
    from voiceio import service
    restarts = []
    monkeypatch.setattr(service, "is_installed", lambda: True)
    monkeypatch.setattr(service, "restart_service", lambda: restarts.append(1) or True)
    monkeypatch.setattr(service, "restart_when_idle", lambda: restarts.append(1) or True)
    monkeypatch.setattr(cli, "_dictation_is_back", lambda: False)
    monkeypatch.setattr(cli, "_on_promote", lambda m: pytest.fail("pushed a model that does not start"))
    cli.cmd_maintain(_ARGS)
    assert config.load().model.name == "small" and len(restarts) == 2
    assert not switching.history() and "kept your model" in night.said[-1]


def test_your_own_choice_meanwhile_is_not_undone(night, monkeypatch, tmp_path):
    from voiceio import service
    mine = _run_dir(tmp_path, "mine", "ct2") / "ct2"
    monkeypatch.setattr(service, "is_installed", lambda: True)
    monkeypatch.setattr(service, "restart_service", lambda: True)
    monkeypatch.setattr(cli, "_dictation_is_back",
                        lambda: config.set_value("model", "name", str(mine)) or False)
    cli.cmd_maintain(_ARGS)
    assert config.load().model.name == str(mine)


def test_a_switch_cut_off_before_it_was_proven_is_undone_by_the_next_run(night, monkeypatch):
    from voiceio import service

    def killed():
        raise KeyboardInterrupt
    monkeypatch.setattr(service, "is_installed", lambda: True)
    monkeypatch.setattr(service, "restart_service", killed)
    with pytest.raises(KeyboardInterrupt):
        cli.cmd_maintain(_ARGS)
    assert config.load().model.name == night.new        # not known to start
    restarted = []
    monkeypatch.setattr(service, "restart_when_idle", lambda: restarted.append(config.load().model.name))
    monkeypatch.setattr(cli, "_learn", lambda *a: None)
    cli.cmd_maintain(_ARGS)
    assert restarted == ["small"] and config.load().model.name == "small" and not switching.history()


def test_an_old_note_does_not_undo_your_later_choice(tmp_path):
    for name in "ab":
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.bin").write_text("x")
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    config.set_value("model", "name", a)
    row = switching.switch(b, unproven=True)
    note = switching._unproven_path().read_text()
    switching.roll_back()
    switching.switch(b)
    assert switching.recover() is None and config.load().model.name == b
    switching._unproven_path().write_text(note)     # even if the note had survived
    assert switching.recover() is None and config.load().model.name == b
    assert row["ts"] not in [r["ts"] for r in switching.history()] and len(switching.history()) == 1


def test_a_switch_that_cannot_be_saved_leaves_no_trace(monkeypatch):
    def full(*a):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(config, "set_value", full)
    with pytest.raises(OSError):
        switching.switch("other", unproven=True)
    assert not switching.history() and switching.recover() is None


def test_one_training_and_one_switch_at_a_time(night):
    with switching.locked("training"):
        cli.cmd_maintain(_ARGS)
        assert not night.used and not night.trained
        with pytest.raises(switching.Busy), switching.locked("training"):
            pass
    cli.cmd_maintain(_ARGS)
    assert night.trained


def test_a_finished_model_is_never_written_over(monkeypatch):
    ds = _windows(1)
    now = 1_800_000_000
    monkeypatch.setattr(cli.time, "time", lambda: now)
    stamp = cli.time.strftime("%Y%m%d-%H%M", cli.time.localtime(now))
    done = _run_dir(store.learn_dir() / "models", f"{ds.name}-small-{stamp}", "ct2")
    seen = []
    monkeypatch.setattr(train, "export", lambda *a, **k: {})
    monkeypatch.setattr(train, "require_train_deps", lambda: None)
    monkeypatch.setattr(train, "train", lambda folder, run, cfg: seen.append(run) or run / "hf")
    monkeypatch.setattr(train, "convert", lambda hf, out: out)
    (store.learn_dir() / "exports" / ds.name).mkdir(parents=True)
    (store.learn_dir() / "exports" / ds.name / train.HOTWORDS_FILE).write_text("")
    cli._train(ds, base="small", mark="scheduled")
    assert seen[0] != done and (seen[0] / "scheduled").exists() and cli._runs_of(ds, "small")


def test_dictation_is_back_once_the_daemon_wrote_its_state(monkeypatch):
    monkeypatch.setattr("voiceio.pidlock.daemon_alive", lambda p: True)
    config.STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.STATE_PATH.unlink(missing_ok=True)
    assert not cli._dictation_is_back(timeout=0.05, poll=0.01)
    config.STATE_PATH.write_text("idle")
    assert cli._dictation_is_back(timeout=0.05, poll=0.01)
    config.STATE_PATH.write_text(config.STATE_STOPPING)
    assert not cli._dictation_is_back(timeout=0.05, poll=0.01)
    config.STATE_PATH.unlink()


def test_a_deleted_recording_does_not_end_learning(night, tmp_path):
    ds = store.build_dataset()
    cli._set_pending(ds)
    assert not store.missing_audio(ds)
    gone = [store.read_split(ds, split)[0]["file_name"] for split in ("train", "test")]
    for path in gone:
        os.unlink(path)
    counts = train.export(ds, tmp_path / "windows")
    assert counts["train"] == len(store.read_split(ds, "train")) - 1
    cli.cmd_maintain(_ARGS)
    assert cli._pending_dataset() is None and config.load().model.name == night.new
    assert night.trained == ["v0002"]       # built again from what is left
    os.unlink(store.read_split(store.latest_dataset(), "test")[1]["file_name"])
    assert evaluate.evaluate(_Hears("x"), store.latest_dataset()).clips == 30


def test_a_damaged_model_is_trained_again_once(night, monkeypatch):
    from voiceio.core import decoders
    real = decoders.build_decoder

    def broken(cfg, lanes=None):
        if cfg.name == night.new:
            raise RuntimeError("Unable to open file 'model.bin'")
        return real(cfg, lanes)
    monkeypatch.setattr(decoders, "build_decoder", broken)

    def trained(ds, mark, **k):
        night.trained.append(ds.name)
        if not night.run.exists():
            _run_dir(night.run.parent, night.run.name, "ct2")
        (night.run / mark).touch()
        return night.run
    monkeypatch.setattr(cli, "_train", trained)
    with pytest.raises(SystemExit, match="next run tries it again"):
        cli.cmd_maintain(_ARGS)
    assert night.run.is_dir()       # maybe only the memory was short
    with pytest.raises(SystemExit, match="next run trains it again"):
        cli.cmd_maintain(_ARGS)
    assert (night.run.parent / "v0001-x-broken").is_dir() and cli._pending_dataset() is not None
    with pytest.raises(SystemExit, match="next run tries it again"):
        cli.cmd_maintain(_ARGS)
    with pytest.raises(SystemExit, match="giving up"):
        cli.cmd_maintain(_ARGS)
    assert (night.run.parent / "v0001-x-broken").is_dir() and cli._pending_dataset() is None
    assert config.load().model.name == "small"


def test_a_full_disk_while_scoring_does_not_touch_the_model(night, monkeypatch):
    def full(*a):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(evaluate, "save", full)
    monkeypatch.setattr(cli, "_scored", lambda m, ds, **k: (
        {"wer": 0.1} if m == "small" else None))
    with pytest.raises(OSError):
        cli.cmd_maintain(_ARGS)
    assert night.run.is_dir() and cli._pending_dataset() is not None


@pytest.mark.parametrize("base", ["cohere-transcribe-2.0-nano", "small"])
def test_training_that_is_cut_off_again_and_again_is_finished_in_the_end(night, monkeypatch, base):
    """It carries on each time, so there is no reason to give up on it."""
    monkeypatch.setattr(cli, "_retrain_base", lambda c: base)
    train_it = cli._train

    def cut_off(ds, **k):
        night.trained.append(ds.name)
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "_train", cut_off)
    for _ in range(7):
        with pytest.raises(KeyboardInterrupt):
            cli.cmd_maintain(_ARGS)
    monkeypatch.setattr(cli, "_train", train_it)
    cli.cmd_maintain(_ARGS)
    assert len(set(night.trained)) == 1 and len(night.trained) == 8
    assert cli._pending_dataset() is None


def test_rollback_survives_a_torn_history_and_a_missing_model(tmp_path):
    models = store.learn_dir() / "models"
    models.mkdir(parents=True)
    old, new = tmp_path / "old", tmp_path / "new"
    for folder in (old, new):
        folder.mkdir()
        (folder / "model.bin").write_text("x")
    config.set_value("model", "name", str(new))
    (models / "promotions.jsonl").write_text(json.dumps({"from": str(old), "to": str(new)}) + '\n{"ts": 1, "fr\udce9'
                                               , errors="surrogateescape")
    cli.cmd_rollback(argparse.Namespace())
    assert config.load().model.name == str(old)
    config.set_value("model", "name", str(tmp_path / "gone"))
    switching.switch(str(old))
    with pytest.raises(SystemExit, match="no longer there"):
        cli.cmd_rollback(argparse.Namespace())
    assert config.load().model.name == str(old) and len(switching.history()) == 1


def test_whisper_on_auto_only_labels(monkeypatch):
    monkeypatch.setattr(cli, "_missing_train_deps", lambda base: ([], ""))
    config.set_value("model", "name", "small")
    config.set_value("model", "language", "auto")
    assert "needs one language" in cli.retrain_blocker()
    config.set_value("model", "language", "es")
    assert cli.retrain_blocker() == ""


def test_a_torn_label_does_not_take_the_next_one_with_it():
    store.add_label("a.wav", [Segment(0, 1, "one")], "teacher:x")
    with open(store.labels_path(), "ab") as f:
        f.write('{"audio": "b.wav", "segments": [{"text": "é'.encode()[:-1])
    store.add_label("c.wav", [Segment(0, 1, "thrée")], "human")
    assert {k: v.text for k, v in store.load_labels().items()} == {"a.wav": "one", "c.wav": "thrée"}


def test_learning_waits_while_you_dictate(monkeypatch):
    monkeypatch.setattr(quiet, "on_battery", lambda: False)
    monkeypatch.setattr("voiceio.pidlock.daemon_alive", lambda p: True)
    config.STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.STATE_PATH.write_text("recording")
    assert "dictating" in quiet.busy_reason(99) and "dictating" in quiet.stop_reason(0)
    config.STATE_PATH.write_text("idle")
    assert quiet.dictating() is None
    config.STATE_PATH.unlink()


def test_a_switch_that_begins_while_the_watcher_looks_is_not_cut(monkeypatch, tmp_path):
    hold, stopped = tmp_path / "hold", []

    class Proc:
        returncode, polls = 0, 0

        def poll(self):
            self.polls += 1
            return 0 if self.polls > 6 else None

    def back(away):
        hold.touch()        # the worker takes the hold while presence is being read
        return "in use"
    monkeypatch.setattr(quiet, "busy_reason", lambda *a: None)
    monkeypatch.setattr(quiet, "stop_reason", back)
    code = quiet.run_while_away(["x"], max_load=1, away_minutes=1, wait_hours=1, threads=1,
                                hold_file=hold, spawn=lambda a, e: Proc(), stop=stopped.append,
                                sleep=lambda s: None)
    assert code == 0 and not stopped


def test_a_usb_c_laptop_on_battery_counts_as_on_battery(tmp_path):
    def supply(name, **files):
        (tmp_path / name).mkdir()
        for k, v in files.items():
            (tmp_path / name / k).write_text(v + "\n")
    supply("ucsi", type="USB", online="0")
    supply("mouse", type="Battery", status="Discharging", scope="Device")
    assert not power.on_battery(tmp_path)
    supply("BAT0", type="Battery", status="Discharging")
    assert power.on_battery(tmp_path)
    (tmp_path / "BAT0" / "status").write_text("Charging\n")
    assert not power.on_battery(tmp_path)


def test_after_a_cut_off_history_line_rollback_does_not_skip_a_model(tmp_path):
    for name in "abc":
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.bin").write_text("x")
    config.set_value("model", "name", str(tmp_path / "a"))
    switching.switch(str(tmp_path / "b"))
    config.set_value("model", "name", str(tmp_path / "c"))      # its history line was lost
    assert switching.roll_back() == str(tmp_path / "b")
    assert switching.roll_back() == str(tmp_path / "a")


def test_a_tie_does_not_switch_and_long_clips_count_more():
    before = _scores([0.1] * 40)
    assert "luck" in evaluate.not_sure_enough(_scores([0.1] * 40), before)

    def clips(*errors_words):
        return {"term_recall": 0.5, "per_clip": [
            {"file": str(i), "errors": e, "ref_words": n, "wer": e / n} for i, (e, n) in enumerate(errors_words)]}
    # 29 long clips clearly better, one of two words worse.
    assert evaluate.not_sure_enough(clips(*[(3, 100)] * 29, (2, 2)), clips(*[(13, 100)] * 29, (0, 2))) == ""


def test_the_cohere_trainer_runs_without_voiceio():
    import ast
    import inspect

    from voiceio.learn import cohere, parakeet
    tree = ast.parse(inspect.getsource(cohere))
    imported = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    imported += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [m for m in imported if m.split(".")[0] == "voiceio"]
    # Colab and the by-hand recipe start without the output folder.
    source = inspect.getsource(cohere)
    assert source.index("out_dir.mkdir(") < source.index('"train.json").write_text(')
    code = [inspect.getsource(m.into_place).split('"""')[2] for m in (cohere, parakeet)]
    assert code[0] == code[1]


def test_a_model_is_put_in_place_whole(tmp_path):
    from voiceio.learn.parakeet import into_place
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "old").write_text("x")
    (tmp_path / "new" / "sub").mkdir(parents=True)
    (tmp_path / "new" / "sub" / "model.bin").write_text("m")
    into_place(tmp_path / "new", tmp_path / "out")
    assert [p.name for p in (tmp_path / "out").rglob("*")] == ["sub", "model.bin"]
