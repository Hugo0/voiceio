"""download_archive when two voiceio processes fetch the same model at once
(setup beside the daemon): the one that finishes second must not pull the
folder away from under the first, which may be loading it."""
import hashlib
import io
import tarfile

import pytest

from voiceio.core.decoders import fetch


def _archive(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"top/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _Response(io.BytesIO):
    headers: dict = {}


def _complete(d):
    return (d / "model.onnx").is_file() and (d / "tokens.txt").is_file()


@pytest.fixture
def fetched(tmp_path, monkeypatch):
    """Run a download; `meanwhile(dest)` happens while it is under way."""
    monkeypatch.setattr(fetch, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(fetch, "model_path", lambda name: tmp_path / name)
    data = _archive({"model.onnx": b"new", "tokens.txt": b"new"})

    def run(meanwhile=lambda dest: None):
        dest = tmp_path / "m"
        monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Response(data))
        return fetch.download_archive(
            "m", "https://example.invalid/m.tar.bz2", hashlib.sha256(data).hexdigest(), 1,
            _complete, what="model", progress=lambda done, total: meanwhile(dest))
    return run


def test_the_copy_another_process_finished_first_stays(fetched, tmp_path):
    held = []

    def other(dest):
        dest.mkdir()
        (dest / "model.onnx").write_bytes(b"theirs")
        (dest / "tokens.txt").write_bytes(b"theirs")
        held.append((dest / "model.onnx").stat().st_ino)
    dest = fetched(other)
    assert (dest / "model.onnx").stat().st_ino == held[0]
    assert (dest / "tokens.txt").read_bytes() == b"theirs"
    assert [p.name for p in tmp_path.iterdir()] == ["m"]      # nothing left behind


def test_an_incomplete_copy_is_replaced(fetched, tmp_path):
    def half(dest):
        dest.mkdir()
        (dest / "model.onnx").write_bytes(b"half")
    dest = fetched(half)
    assert (dest / "model.onnx").read_bytes() == b"new" and _complete(dest)
    assert [p.name for p in tmp_path.iterdir()] == ["m"]
