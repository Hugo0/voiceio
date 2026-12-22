from voiceio.learn.metrics import align, count_repetitions, punctuation, term_hits, wer


def test_align_counts_error_types():
    a = align("alpha bravo charlie delta", "alpha xray charlie delta echo")
    assert (a.substitutions, a.deletions, a.insertions) == (1, 0, 1)
    d = align("alpha bravo charlie", "alpha charlie")
    assert (d.substitutions, d.deletions, d.insertions) == (0, 1, 0)
    assert abs(align("the cat sat on the mat", "the cat sit on mat today").wer - 3 / 6) < 1e-9


def test_wer_ignores_case_and_punctuation():
    assert wer("Hello, world.", "hello world") == 0.0


def test_wer_ignores_style_only_spelling():
    assert wer("Spin up sub-agents, okay? 20% done, alright.",
               "spin up sub agents ok 20 percent done all right") == 0.0
    assert term_hits("the mock-up", "the mock up", ["mock-up"]) == (1, 1)


def test_wer_empty_reference():
    assert wer("", "") == 0.0
    assert wer("", "noise") == 1.0


def test_term_hits_multiword_and_capped():
    ref = "we use Kalshi and HyperNEAT, Kalshi again"
    hyp = "we use kalchi and HyperNEAT HyperNEAT HyperNEAT"
    assert term_hits(ref, hyp, ["Kalshi", "HyperNEAT", "Hetzner"]) == (3, 1)
    assert term_hits("open the Claude Code app", "open the claude code app",
                     ["Claude Code"]) == (1, 1)


def test_repetition_detects_long_period_loop():
    loop = "because it should not work out in the complex world " * 4
    assert count_repetitions(loop) == 1
    assert count_repetitions("no no that is fine") == 0


def test_punctuation_scores_marks_and_capitals_on_the_shared_words():
    ref = "Well, he left. Did you see him?"
    assert punctuation(ref, ref).f1 == 1.0
    assert punctuation(ref, ref).casing == 1.0
    flat = punctuation(ref, "well he left did you see him")
    assert (flat.f1, flat.words) == (0.0, 7)
    assert flat.casing == 5 / 7
    # "." for "?" is wrong, ";" for "," is taste, a missed word does not count
    near = punctuation(ref, "Well; he left. Did you see.")
    assert (near.both, near.in_ref, near.in_hyp) == (2, 2, 3)


def test_punctuation_adds_up_over_clips():
    a = punctuation("One. Two.", "One. Two") + punctuation("Three.", "Three.")
    assert (a.both, a.in_ref, a.in_hyp) == (2, 3, 2)
