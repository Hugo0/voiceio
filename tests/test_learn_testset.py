"""A new model is "better" only against texts somebody checked."""
from __future__ import annotations

import argparse

import pytest
from test_learn_pipeline import _RIGHT, _WRONG, _clip, _real_gate, _run_dir, _spec_and_name

from voiceio import config
from voiceio.cli import learn as cli
from voiceio.learn import evaluate, review, store, testset
from voiceio.learn.store import Clip, Label, Segment

_VERDICT = evaluate.promotion_verdict
_ARGS = argparse.Namespace(min_new=1, base="small", epochs=1, auto_promote=True)


@pytest.fixture
def copycat(monkeypatch):
    """A scheduled run whose new model says what the labeling model says."""
    from voiceio import feedback
    run = store.learn_dir() / "models" / "v0001-x"
    new, name = _spec_and_name("ct2", run)
    used = _real_gate(monkeypatch, {("small", "faster-whisper:small"): _WRONG, (new, name): _RIGHT},
                      source="teacher:fake")
    said = []
    monkeypatch.setattr(cli, "_train", lambda ds, **k: _run_dir(run.parent, run.name, "ct2"))
    monkeypatch.setattr(cli, "_no_room", lambda ds, base: "")
    monkeypatch.setattr(feedback, "notify", lambda title, body, **k: said.append(f"{title}: {body}"))
    return argparse.Namespace(run=run, new=new, used=used, said=said)


def _check_all(text):
    ds = store.latest_dataset()
    for row in testset.rows(ds):
        if not row["checked"]:
            store.add_label(store.audio_name(row), [Segment(0, 3, text)], "human")


def test_copying_the_labeling_model_is_no_proof(copycat):
    cli.cmd_maintain(_ARGS)
    assert config.load().model.name == "small"          # though it switches by itself
    assert len(copycat.said) == 1 and "ready to be tested" in copycat.said[0]
    assert "voiceio learn review --test" in copycat.said[0] and "32 short recordings" in copycat.said[0]
    with pytest.raises(SystemExit, match="32 test texts"):
        cli.cmd_promote(argparse.Namespace(run=copycat.run.name, force=False))
    assert config.load().model.name == "small" and copycat.used == ["small", copycat.new]


@pytest.mark.parametrize("truth, wins", [(_RIGHT, True), (_WRONG, False)])
def test_once_checked_both_are_scored_again_and_the_truth_decides(copycat, truth, wins):
    cli.cmd_maintain(_ARGS)
    _check_all(truth)
    promote = argparse.Namespace(run=copycat.run.name, force=False)
    if wins:
        cli.cmd_promote(promote)
    else:
        with pytest.raises(SystemExit, match="worse"):
            cli.cmd_promote(promote)
    assert config.load().model.name == (copycat.new if wins else "small")
    assert copycat.used == ["small", copycat.new] * 2   # the old scores were against other texts


def test_what_two_models_heard_alike_needs_no_check():
    label = Label("a.wav", (Segment(0, 2, "We use Kalshi."), Segment(2, 4, "Ship it today.")), "teacher:x", 0)
    assert testset.disputed(label, "we use kalshi ship it today") == []
    assert testset.disputed(label, "we use kalchi ship it today") == [0]
    assert testset.disputed(label, "well we use kalshi ship it today") == [0, 1]    # a word is missing
    assert testset.disputed(label, "") == [0, 1]                                    # an import
    assert testset.disputed(Label("a.wav", label.segments, "human", 0), "something else") == []


def test_reviewing_the_test_set_leaves_nothing_open():
    """Whatever counts as unchecked is asked, or no model could ever be promoted."""
    names = [n for i in range(400) if store.split_of(n := f"{i}.wav") == "test"][:6]
    for name, live, segments in zip(names, [
            "one two three", "one two tree", "so one two three", "one two three", "x", "x"],
            [["one two", "three"], ["one two", "three"], ["one two", "three"], ["one two three"], [], ["..."]]):
        _clip(name, 3, live)
        store.add_label(name, [Segment(i, i + 1, t) for i, t in enumerate(segments)], "teacher:fake")
    ds = store.build_dataset()
    assert [r["checked"] for r in testset.rows(ds)] == [True, False, False, True]   # two heard as silence: left out
    items = review.queue_all(list(store.clips()), store.load_labels())
    review.run([i for i in items if i.clip.audio in names[:4]], ask=lambda item: item.label.segments[item.index].text,
               save=lambda clip, segs: store.add_label(clip.audio, segs, "human"))
    assert all(r["checked"] for r in testset.rows(ds))


def test_scores_against_corrected_texts_are_another_thing():
    rows = [{"file_name": f"/x/{t}.wav", "text": t, "checked": True} for t in ("hi", "ho")]
    assert testset.texts_id(rows) == testset.texts_id(rows[::-1])
    assert testset.texts_id(rows) != testset.texts_id([rows[0], rows[1] | {"text": "hoo"}])
    assert testset.texts_id(rows) != testset.texts_id([rows[0], rows[1] | {"checked": False}])
    score = {"wer": 0.1, "term_recall": 0.5, "repetitions": 0, "clips": 6, "ref_words": 50,
             "per_clip": [{"file": f, "wer": 0.1} for f in "abcdef"], "texts": "one"}
    assert evaluate.promotion_verdict(score, score)[0]
    ok, why = evaluate.promotion_verdict(score | {"texts": "two"}, score)
    assert not ok and "corrected" in why
    assert "not checked" in evaluate.not_sure_enough(score | {"unchecked": 2}, score)


def test_a_clip_is_known_by_its_name_in_the_labels():
    clip = Clip("import/a.wav", 0, 1, "", "")
    assert store.audio_name({"file_name": str(clip.path)}) == "import/a.wav"
    assert store.audio_name({"file_name": "/somewhere/b.wav"}) == "b.wav"


# ── what a Cohere model learns from ──────────────────────────────────────

_TRAIN = [n for i in range(400) if store.split_of(n := f"t{i}.wav") == "train"]
_TEST = [n for i in range(400) if store.split_of(n := f"t{i}.wav") == "test"]


@pytest.fixture
def cohere_run(monkeypatch):
    """A scheduled run while Cohere dictates, 40 recordings labeled and none checked."""
    from voiceio import feedback
    from voiceio.learn import train
    config.set_value("model", "name", "cohere-transcribe-2.0-nano")
    for name in _TRAIN[:40] + _TEST[:5]:
        _clip(name, 3, "hello there")
        store.add_label(name, [Segment(0, 3, "hello their")], "teacher:fake")
    got = argparse.Namespace(trained=[], said=[])
    monkeypatch.setattr(cli, "cmd_label", lambda a: None)
    monkeypatch.setattr(cli, "_announce_learning", lambda need: None)
    monkeypatch.setattr(cli, "_no_room", lambda ds, base: "")
    monkeypatch.setattr(train, "missing_train_deps", lambda: [])
    monkeypatch.setattr(cli, "_run_eval", lambda *a, **k: evaluate.EvalResult("fake", "v0001"))
    monkeypatch.setattr(evaluate, "promotion_verdict", lambda c, b: (False, "table"))
    monkeypatch.setattr(cli, "_train", lambda ds, **k: got.trained.append((ds, k)) or store.learn_dir() / "r")
    monkeypatch.setattr(feedback, "notify", lambda title, body, **k: got.said.append(body))
    return got


def _check(names):
    for name in names:
        store.add_label(name, [Segment(0, 3, "hello there")], "human")


_MAINTAIN = argparse.Namespace(min_new=None, base=None, epochs=None)


def test_cohere_learns_only_from_checked_texts(cohere_run, capsys):
    _check(_TRAIN[:24])
    cli.cmd_maintain(_MAINTAIN)
    cli.cmd_maintain(_MAINTAIN)
    assert not cohere_run.trained and "24 of 25 texts checked" in capsys.readouterr().out
    assert len(cohere_run.said) == 1 and "voiceio learn review --web" in cohere_run.said[0]    # asked once

    _check(_TRAIN[24:25])
    cli.cmd_maintain(_MAINTAIN)
    (ds, how), = cohere_run.trained
    assert {r["label_source"] for r in store.read_split(ds, "train")} == {"human"}
    assert len(store.read_split(ds, "train")) == 25
    assert len(store.read_split(ds, "test")) == 5       # the unchecked too: no easy test
    assert how["epochs"] is None                        # what suits 25 recordings

    cli.cmd_maintain(_MAINTAIN)
    assert len(cohere_run.trained) == 1                 # nothing new was checked


def test_a_checked_recording_without_speech_does_not_count(cohere_run):
    for name in _TRAIN[:30]:
        store.add_label(name, [Segment(0, 3, "")], "human")
    cli.cmd_maintain(_MAINTAIN)
    assert not cohere_run.trained and store.latest_dataset() is None


def test_texts_checked_after_a_build_from_everything_count(cohere_run):
    store.build_dataset()
    _check(_TRAIN[:25])
    cli.cmd_maintain(_MAINTAIN)
    assert len(cohere_run.trained) == 1


def test_a_whisper_model_still_learns_from_every_text(cohere_run):
    config.set_value("model", "name", "small")
    config.set_value("model", "language", "en")
    config.set_value("learn", "min_new", 40)
    cli.cmd_maintain(_MAINTAIN)
    assert len(store.read_split(cohere_run.trained[0][0], "train")) == 40


@pytest.mark.parametrize("n, epochs, want", [(25, None, (8, 2)), (25, 3, (3, 2)), (120, None, (5, 8))])
def test_few_recordings_get_more_and_smaller_steps(monkeypatch, n, epochs, want):
    from voiceio.learn import cohere, train
    for name in _TRAIN[:n]:
        _clip(name, 3, "x")
    _check(_TRAIN[:n])
    got = []
    monkeypatch.setattr(train, "require_train_deps", lambda: None)
    monkeypatch.setattr(train, "export", lambda *a, **k: {})
    monkeypatch.setattr(cohere, "train", lambda folder, run, cfg: got.append((cfg.epochs, cfg.grad_accum)))
    cli._train(store.build_dataset(reviewed_only=True), base="cohere-transcribe-2.0-nano", epochs=epochs)
    assert got == [want]


def _pending(ds, **more):
    cli._set_pending(ds, **more)


@pytest.mark.parametrize("model, reviewed_only", [("cohere-transcribe-2.0-nano", False), ("small", True)])
def test_a_dataset_left_for_another_kind_of_model_is_dropped(cohere_run, model, reviewed_only):
    """1.39.0 left one built from every text; or you changed the model meanwhile."""
    config.set_value("model", "name", model)
    config.set_value("model", "language", "en")
    _check(_TRAIN[:10])
    _pending(store.build_dataset(reviewed_only=reviewed_only))
    cli.cmd_maintain(_MAINTAIN)
    assert not cohere_run.trained and cli._pending_dataset() is None


def test_deleted_recordings_wait_for_new_checked_texts(cohere_run):
    _check(_TRAIN[:25])
    _pending(store.build_dataset(reviewed_only=True))
    for name in _TRAIN[:25]:
        (config.RECORDINGS_DIR / name).unlink()
    cli.cmd_maintain(_MAINTAIN)
    assert not cohere_run.trained                       # nothing left to train on
    for name in _TRAIN[40:65]:
        _clip(name, 3, "hello there")
    _check(_TRAIN[40:65])
    cli.cmd_maintain(_MAINTAIN)
    (ds, _), = cohere_run.trained
    assert len(store.read_split(ds, "train")) == 25


def test_it_waits_for_recordings_to_test_on(cohere_run, capsys):
    (config.RECORDINGS_DIR / _TEST[0]).unlink()
    _check(_TRAIN[:25])
    cli.cmd_maintain(_MAINTAIN)
    assert not cohere_run.trained and not cohere_run.said       # the texts aren't used up
    assert "4 recordings to test" in capsys.readouterr().out


def test_the_review_shows_what_a_cohere_model_learns_from(cohere_run):
    """As many as asked for, though most of them were heard alike, and none that don't count."""
    from voiceio.learn import web_review
    for name in _TRAIN[:40]:
        store.add_label(name, [Segment(0, 3, "hello there")], "teacher:fake")
    clips, labels = list(store.clips()), store.load_labels()
    shown = [it.clip.audio for it in review.queue_training(clips, labels, [])]
    assert set(shown) == set(_TRAIN[:40])
    web = web_review.ReviewSession(for_training=True).queue_payload("priority")
    assert {c["audio"] for c in web["items"]} == set(shown)


@pytest.mark.parametrize("answer, want", [("", "old"), ("  new ", "new"), ("-", ""), (".", "")])
def test_a_review_can_say_that_nothing_was_said(answer, want):
    _clip("a.wav", 3, "old")
    clip, label = next(store.clips()), Label("a.wav", (Segment(0, 3, "old"),), "teacher:x", 0)
    saved = []
    review.run([review.Item(clip, label, 0, "")], ask=lambda it: answer, save=lambda c, segs: saved.extend(segs))
    assert [s.text for s in saved] == [want]


def test_an_unchecked_text_nobody_can_see_is_left_out(cohere_run):
    ds = store.build_dataset()
    assert len(testset.rows(ds)) == 5
    config.HISTORY_PATH.write_text("")                  # the history was cleared, the recordings are there
    assert testset.rows(ds) == []


def _result(ds, wrong, **more):
    rows = testset.rows(ds)
    return dict(clips=5, failures=0, wer=wrong / 50, term_recall=1.0, repetitions=0, ref_words=50, rtf=20,
                texts=testset.texts_id(rows), unchecked=sum(not r["checked"] for r in rows), **more)


@pytest.mark.parametrize("more, asks", [({}, True), ({"repetitions": 3}, False), ({"clips": 4}, False)])
def test_a_model_that_learned_the_truth_is_not_dropped_over_unchecked_texts(monkeypatch, cohere_run, more, asks):
    from voiceio import feedback
    monkeypatch.setattr(evaluate, "promotion_verdict", _VERDICT)
    said = []
    monkeypatch.setattr(feedback, "notify", lambda title, body, **k: said.append(body))
    ds = store.build_dataset(reviewed_only=True)
    cli._decide(_ARGS, store.learn_dir() / "models" / "v0001-x", ds, _result(ds, 9) | more, _result(ds, 5), "x")
    assert bool(said) == asks


def test_status_never_recommends_a_model_on_old_scores(copycat, capsys):
    cli.cmd_maintain(_ARGS)
    for path in (store.learn_dir() / "runs").glob("eval-*.json"):       # as 1.39.0 wrote them
        import json
        data = json.loads(path.read_text())
        path.write_text(json.dumps({k: v for k, v in data.items() if k not in ("unchecked", "texts")}))
    cli.cmd_status(argparse.Namespace())
    assert "next: voiceio learn review --test" in capsys.readouterr().out
    _check_all(_RIGHT)
    cli.cmd_status(argparse.Namespace())
    assert f"next: voiceio learn promote {copycat.run.name}    (compares" in capsys.readouterr().out


def test_an_important_notification_survives_the_end_of_the_process(tmp_path):
    import os
    import subprocess
    import sys
    fake = tmp_path / "notify-send"
    fake.write_text(f"#!/bin/sh\nsleep 0.3\necho \"$@\" > {tmp_path}/sent\n")
    fake.chmod(0o755)
    code = "import sys; sys.platform = 'linux'\nfrom voiceio import feedback; feedback.notify('a', 'b', urgent=True)"
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"})
    assert (tmp_path / "sent").read_text().strip().endswith("a b")
