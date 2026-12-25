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
from voiceio.learn import evaluate, quiet, store, train
from voiceio.learn.store import Segment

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
    cli._write_history([{"from": "small", "to": str(models / "v0002-small-x" / "ct2")}])
    config.set_value("model", "name", str(models / "v0003-small-x" / "ct2"))
    export = store.learn_dir() / "exports" / "v0007"
    export.mkdir(parents=True)
    (store.learn_dir() / "exports" / "tts").mkdir()
    cli._tidy(store.learn_dir() / "datasets" / "v0007")
    # 1: trained by hand. 2: was in use. 3: in use. 4: neither. 5 to 7: the last three.
    assert sorted(p.name[4] for p in models.glob("v*")) == list("123567")
    assert not export.exists() and (store.learn_dir() / "exports" / "tts").exists()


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
        {"file": "a.wav"}], vocabulary=evaluate.terms_id(["Kalshi"])), "small")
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
    assert not cli._paused_path().exists()


def test_a_model_that_does_not_start_is_undone(night, monkeypatch):
    from voiceio import service
    restarts = []
    monkeypatch.setattr(service, "is_installed", lambda: True)
    monkeypatch.setattr(service, "restart_when_idle", lambda: restarts.append(1) or True)
    monkeypatch.setattr(cli, "_dictation_is_back", lambda: False)
    monkeypatch.setattr(cli, "_on_promote", lambda m: pytest.fail("pushed a model that does not start"))
    cli.cmd_maintain(_ARGS)
    assert config.load().model.name == "small" and len(restarts) == 2
    assert not cli._history() and "kept your model" in night.said[-1]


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


def test_a_deleted_recording_does_not_end_learning(night):
    ds = store.build_dataset()
    cli._set_pending(ds)
    gone = [store.read_split(ds, split)[0]["file_name"] for split in ("train", "test")]
    for path in gone:
        os.unlink(path)
    counts = train.export(ds, store.learn_dir() / "exports" / ds.name)
    assert counts["train"] == len(store.read_split(ds, "train")) - 1
    cli.cmd_maintain(_ARGS)
    assert cli._pending_dataset() is None and config.load().model.name == night.new
    assert evaluate.latest(night.new, ds.name, complete=True)      # `promote` accepts it too


def test_a_damaged_model_is_trained_again_once(night, monkeypatch):
    real = cli._run_eval

    def broken(model, ds, **k):
        if model:
            raise RuntimeError("Unable to open file 'model.bin'")
        return real(model, ds, **k)
    monkeypatch.setattr(cli, "_run_eval", broken)
    with pytest.raises(SystemExit, match="next run trains it again"):
        cli.cmd_maintain(_ARGS)
    assert (night.run.parent / "v0001-x-broken").is_dir() and cli._pending_dataset() is not None
    with pytest.raises(SystemExit, match="giving up"):
        cli.cmd_maintain(_ARGS)
    assert len(night.trained) == 2 and cli._pending_dataset() is None
    assert config.load().model.name == "small"


def test_training_that_cannot_resume_is_not_started_forever(night, monkeypatch):
    monkeypatch.setattr(cli, "_retrain_base", lambda c: "cohere-transcribe-2.0-nano")

    def cut_off(ds, **k):
        night.trained.append(ds.name)
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "_train", cut_off)
    for _ in range(5):
        with pytest.raises(KeyboardInterrupt):
            cli.cmd_maintain(_ARGS)
    cli.cmd_maintain(_ARGS)
    assert len(night.trained) == 5 and cli._pending_dataset() is None
    assert "voiceio learn train --base cohere" in night.said[-1]


def test_rollback_survives_a_torn_history_and_a_missing_model(tmp_path):
    models = store.learn_dir() / "models"
    models.mkdir(parents=True)
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    config.set_value("model", "name", str(new))
    (models / "promotions.jsonl").write_text(json.dumps({"from": str(old), "to": str(new)}) + '\n{"ts": 1, "fr')
    cli.cmd_rollback(argparse.Namespace())
    assert config.load().model.name == str(old)
    cli._write_history([{"from": str(tmp_path / "gone"), "to": str(old)}])
    with pytest.raises(SystemExit, match="no longer there"):
        cli.cmd_rollback(argparse.Namespace())
    assert config.load().model.name == str(old) and len(cli._history()) == 1


def test_whisper_on_auto_only_labels(monkeypatch):
    monkeypatch.setattr(cli, "_missing_train_deps", lambda base: ([], ""))
    config.set_value("model", "name", "small")
    config.set_value("model", "language", "auto")
    assert "needs one language" in cli.retrain_blocker()
    config.set_value("model", "language", "es")
    assert cli.retrain_blocker() == ""


def test_a_torn_label_does_not_take_the_next_one_with_it():
    store.add_label("a.wav", [Segment(0, 1, "one")], "teacher:x")
    with open(store.labels_path(), "a") as f:
        f.write('{"audio": "b.wav", "segm')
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


def test_a_model_is_put_in_place_whole(tmp_path):
    from voiceio.learn.parakeet import into_place
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "old").write_text("x")
    (tmp_path / "new" / "sub").mkdir(parents=True)
    (tmp_path / "new" / "sub" / "model.bin").write_text("m")
    into_place(tmp_path / "new", tmp_path / "out")
    assert [p.name for p in (tmp_path / "out").rglob("*")] == ["sub", "model.bin"]
