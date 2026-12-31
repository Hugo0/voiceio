"""A new model is "better" only against texts somebody checked."""
from __future__ import annotations

import argparse

import pytest
from test_learn_pipeline import _RIGHT, _WRONG, _clip, _real_gate, _run_dir, _spec_and_name

from voiceio import config
from voiceio.cli import learn as cli
from voiceio.learn import evaluate, review, store, testset
from voiceio.learn.store import Clip, Label, Segment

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
