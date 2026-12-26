"""Weights moved out of a model's .onnx: the same model, in two files."""
import os

import numpy as np
import pytest

from voiceio.core.decoders import fetch, sherpa, weights
from voiceio.core.decoders.weights import _field, _to_varint, separate

BIG = np.arange(4096, dtype=np.float32)          # 16 KB: moved
SMALL = np.array([2.0], dtype=np.float32)        # stays


def _int(number: int, value: int) -> bytes:
    return _to_varint(number << 3) + _to_varint(value)


def _tensor(name: str, a: np.ndarray, extra: bytes = b"") -> bytes:
    kind = {"float32": 1, "int64": 7}[str(a.dtype)]
    return _int(1, len(a)) + _int(2, kind) + _field(8, name.encode()) + _field(9, a.tobytes()) + extra


def _model(extra: bytes = b"", big: np.ndarray = BIG) -> bytes:
    """y = x * small + big, in ONNX's wire format."""
    def node(op, *names):
        return _field(1, b"".join(_field(1, n.encode()) for n in names[:-1])
                      + _field(2, names[-1].encode()) + _field(4, op.encode()))

    def value(name):
        shape = _field(1, _int(1, len(big)))
        return _field(1, name.encode()) + _field(2, _field(1, _int(1, 1) + _field(2, shape)))
    graph = (node("Mul", "x", "small", "t") + node("Add", "t", "big", "y") + _field(2, b"g")
             + _field(5, _tensor("small", SMALL)) + _field(5, _tensor("big", big, extra))
             + _field(5, _tensor("big2", big[::-1].copy(), extra))
             + _field(11, value("x")) + _field(12, value("y")))
    return _int(1, 8) + _field(7, graph) + _field(8, _int(2, 17))


@pytest.fixture
def encoder(tmp_path):
    path = tmp_path / "encoder.int8.onnx"
    path.write_bytes(_model())
    return path


def _run(path):
    ort = pytest.importorskip("onnxruntime")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {"x": np.ones(len(BIG), np.float32)})[0]


def test_the_model_computes_the_same_from_two_files(encoder):
    before = _run(encoder)
    assert np.array_equal(before, BIG + 2)
    assert separate(encoder)
    assert np.array_equal(_run(encoder), before)
    data = encoder.with_suffix(".weights").read_bytes()
    assert encoder.stat().st_size < 1000
    assert data[:BIG.nbytes] == BIG.tobytes()
    assert data[BIG.nbytes:] == BIG[::-1].tobytes(), "each tensor starts on a page of its own"
    assert sorted(p.name for p in encoder.parent.iterdir()) == ["encoder.int8.onnx",
                                                                 "encoder.int8.weights"]


def test_tensors_that_do_not_fill_a_page_start_on_the_next(tmp_path):
    path = tmp_path / "encoder.onnx"
    odd = np.arange(1025, dtype=np.float32)
    path.write_bytes(_model(big=odd))
    assert separate(path)
    data = path.with_suffix(".weights").read_bytes()
    assert data[8192:] == odd[::-1].tobytes()


def test_weights_marked_as_in_the_file_are_moved_too(encoder):
    encoder.write_bytes(_model(extra=_int(14, 0)))   # as the Parakeet exports have it
    assert separate(encoder)
    assert np.array_equal(_run(encoder), BIG + 2)


def test_a_model_is_separated_once(encoder):
    assert separate(encoder)
    files = {p: p.read_bytes() for p in encoder.parent.iterdir()}
    assert not separate(encoder)
    assert {p: p.read_bytes() for p in encoder.parent.iterdir()} == files


@pytest.mark.parametrize("data", [b"", b"x", b"\xff" * 40, _model()[:-9000], _model()[:300]])
def test_a_file_that_is_no_whole_model_is_left_alone(encoder, data):
    encoder.write_bytes(data)
    assert not separate(encoder)
    assert encoder.read_bytes() == data and len(list(encoder.parent.iterdir())) == 1


def test_no_room_leaves_the_model_as_it_was(encoder, monkeypatch):
    monkeypatch.setattr(weights, "_SPARE", 1 << 60)
    before = encoder.read_bytes()
    assert not separate(encoder)
    assert encoder.read_bytes() == before and len(list(encoder.parent.iterdir())) == 1


@pytest.mark.parametrize("moment", range(1, 5))
def test_stopped_at_any_moment_the_model_still_loads(encoder, monkeypatch, moment):
    """Killed between two steps: whatever is on the disk then is a whole model,
    and the next start finishes the job."""
    class Killed(BaseException):
        pass
    calls = 0

    def step(real):
        def wrapped(*args):
            nonlocal calls
            calls += 1
            if calls == moment:
                raise Killed
            return real(*args)
        return wrapped
    with monkeypatch.context() as m:
        m.setattr(weights, "_write_weights", step(weights._write_weights))
        m.setattr(weights, "_write_head", step(weights._write_head))
        m.setattr(weights.os, "replace", step(os.replace))
        with pytest.raises(Killed):
            separate(encoder)
    assert np.array_equal(_run(encoder), BIG + 2)
    assert separate(encoder)
    assert np.array_equal(_run(encoder), BIG + 2)


def test_weights_that_did_not_reach_the_disk_are_not_used(encoder, monkeypatch):
    before, real = encoder.read_bytes(), weights._sync

    def spoil(f):
        f.seek(100)
        f.write(b"\xee")
        real(f)
    monkeypatch.setattr(weights, "_sync", spoil)
    assert not separate(encoder)
    assert encoder.read_bytes() == before


def test_integers_stay_in_the_model(tmp_path):
    """They may be shapes, and ONNX Runtime looks for those in the .onnx."""
    path = tmp_path / "encoder.onnx"
    path.write_bytes(_model(big=np.arange(4096, dtype=np.int64)))
    assert not separate(path) and not path.with_suffix(".weights").exists()


def test_weights_left_by_an_interrupted_try_are_used_even_with_little_room(encoder, monkeypatch):
    one_file = encoder.read_bytes()
    assert separate(encoder)
    encoder.write_bytes(one_file)       # stopped before the new .onnx was in place
    monkeypatch.setattr(weights, "_SPARE", 1 << 60)
    assert separate(encoder)
    assert np.array_equal(_run(encoder), BIG + 2)


def test_another_file_of_that_name_is_never_overwritten(encoder):
    before, other = encoder.read_bytes(), encoder.with_suffix(".weights")
    other.write_bytes(b"something else")
    assert not separate(encoder)
    assert other.read_bytes() == b"something else" and encoder.read_bytes() == before


def test_a_leftover_that_is_a_link_costs_nothing_else(encoder, tmp_path):
    precious = tmp_path / "precious"
    precious.write_text("mine")
    encoder.with_name("encoder.int8.weights.part").symlink_to(precious)
    assert separate(encoder)
    assert precious.read_text() == "mine"


def test_a_model_replaced_meanwhile_stays_the_new_one(encoder, monkeypatch, tmp_path):
    new, real = _model(big=BIG * 2), weights._write_head

    def replaced(*args):
        real(*args)
        other = tmp_path / "other"
        other.write_bytes(new)
        os.replace(other, encoder)
    monkeypatch.setattr(weights, "_write_head", replaced)
    assert not separate(encoder)
    assert encoder.read_bytes() == new and [p.name for p in tmp_path.iterdir()] == [encoder.name]


def test_no_thread_for_it_does_not_cost_the_decoder(encoder, monkeypatch):
    monkeypatch.setattr(weights, "_MIN_MODEL", 1000)
    monkeypatch.setattr(sherpa, "features", lambda: sherpa.SherpaFeatures(True, True, True, False))

    def none_left(self):
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr(sherpa.threading.Thread, "start", none_left)
    sherpa.lighten(encoder.parent, later=True)
    assert not encoder.with_suffix(".weights").exists()


def test_a_second_voiceio_leaves_it_to_the_first(encoder):
    import fcntl
    folder = os.open(encoder.parent, os.O_RDONLY)
    try:
        fcntl.flock(folder, fcntl.LOCK_EX)
        assert not separate(encoder)
    finally:
        os.close(folder)
    assert separate(encoder)


def test_only_large_files_of_our_own(encoder, monkeypatch, tmp_path):
    assert not weights.worth_it(encoder)
    monkeypatch.setattr(weights, "_MIN_MODEL", 1000)
    assert weights.worth_it(encoder)
    link = tmp_path / "encoder.link.onnx"
    link.symlink_to(encoder)
    assert not weights.worth_it(link) and not weights.worth_it(tmp_path / "none.onnx")
    folder = tmp_path / "linked"
    folder.symlink_to(tmp_path)
    assert not weights.worth_it(folder / encoder.name)


@pytest.mark.parametrize("feats, done", [
    (sherpa.SherpaFeatures(True, True, True, False), True),
    (sherpa.SherpaFeatures(True, False, False, False), False),   # before 2.0.2
    (sherpa.SherpaFeatures(True, True, True, True), False),      # voiceio's old patched build
    (sherpa.SherpaFeatures(), False)])
def test_only_for_a_sherpa_tried_with_such_models(encoder, monkeypatch, feats, done):
    monkeypatch.setattr(weights, "_MIN_MODEL", 1000)
    monkeypatch.setattr(sherpa, "features", lambda: feats)
    sherpa.lighten(encoder.parent)
    assert encoder.with_suffix(".weights").exists() == done


def test_a_download_is_separated_and_a_model_already_here_is_not(monkeypatch, tmp_path):
    from voiceio.core.decoders import catalog
    asked, whole = [], [False]
    monkeypatch.setattr(fetch, "_completeness", lambda name: (lambda path: whole[0], "files"))
    monkeypatch.setattr(fetch, "download_archive", lambda name, *a, **k: tmp_path)
    monkeypatch.setattr(sherpa, "lighten", lambda path, **k: asked.append(path))
    fetch.download(catalog.PARAKEET_V3)
    whole[0] = True
    fetch.download(catalog.PARAKEET_V3)
    assert asked == [tmp_path]


@pytest.mark.parametrize("meta, trained_here", [
    ('{"base": "parakeet-tdt-0.6b-v3"}', True), ("{}", False), (None, False)])
def test_a_folder_the_user_named_is_only_touched_if_voiceio_trained_it(
        monkeypatch, tmp_path, meta, trained_here):
    from voiceio.config import ModelConfig
    from voiceio.core import decoders
    model = tmp_path / "run" / "sherpa"
    model.mkdir(parents=True)
    (model / "tokens.txt").write_text("a 0\n")
    if meta is not None:
        (tmp_path / "run" / "train.json").write_text(meta)
    asked = []
    monkeypatch.setattr(decoders, "check_runtime", lambda name: None)
    monkeypatch.setattr(sherpa, "SherpaTransducer", lambda path, **k: object())
    monkeypatch.setattr(sherpa, "lighten", lambda path, later=False: asked.append((path, later)))
    decoders._sherpa(ModelConfig(name=f"sherpa:{model}"))
    assert asked == ([(model, True)] if trained_here else [])
