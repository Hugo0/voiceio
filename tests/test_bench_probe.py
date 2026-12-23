"""The benchmark's view of a decoder: every decode noted once, by its lane."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from fakes import FakeDecoder

from voiceio.core.decoders.lanes import DualLane


def _notes(decoder) -> list[tuple[str, bool]]:
    path = Path(__file__).resolve().parent.parent / "scripts" / "bench" / "probe.py"
    spec = importlib.util.spec_from_file_location("bench_probe", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    seen = []
    decoder = probe.note_decodes(decoder, lambda event, **f: seen.append((f["lane"], f["final"])))
    for final in (False, True):
        decoder.decode(np.zeros(16000, dtype=np.float32), final=final)
    return seen


def test_two_processes_are_two_lanes():
    assert _notes(DualLane(FakeDecoder(), FakeDecoder())) == [("draft", False), ("final", True)]


def test_a_decoder_that_is_its_own_draft_lane_is_one():
    """Parakeet: the dictation benchmark did not start with it."""
    one = FakeDecoder(spec=["decode", "transcribe", "last_segments", "decode_once", "draft",
                            "biases"])
    one.draft = one
    assert _notes(one) == [("only", False), ("only", True)]
