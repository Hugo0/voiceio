"""A model comes from Hugging Face or, when that fails, from the GitHub archive:
an archive replaced upstream used to stop every new install. A real HTTP server
stands in for both sites."""
from __future__ import annotations

import hashlib
import http.server
import io
import socket
import tarfile
import threading

import pytest

from voiceio.core.decoders import catalog, fetch
from voiceio.tts import supertonic_engine

FILES = {"encoder.int8.onnx": b"e" * 3_000_000, "decoder.int8.onnx": b"d" * 10,
         "joiner.int8.onnx": b"j" * 10, "tokens.txt": b"t"}


def _tar(files) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for name, data in files.items():
            entry = tarfile.TarInfo(f"top/{name}")
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def site(tmp_path, monkeypatch):
    """`site.pages` is what it serves; a missing page is a 404. `site.get()`
    downloads the model."""
    pages = {f"/hub/{n}": d for n, d in FILES.items()} | {"/a.tar.bz2": _tar(FILES)}
    asked, seen = [], []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            data = pages.get(self.path)
            self.send_response(200 if data is not None else 404)
            self.send_header("Content-Length", str(len(data or b"")))
            self.end_headers()
            self.wfile.write(data or b"")

        def log_message(self, *a):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(fetch, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(catalog.HubFiles, "url", lambda self, name: f"{base}/hub/{name}")
    hub = catalog.HubFiles("someone/model", "0" * 40, tuple(
        (n, hashlib.sha256(d).hexdigest(), len(d)) for n, d in FILES.items()))
    sha = hashlib.sha256(pages["/a.tar.bz2"]).hexdigest()

    class Site:
        def get(self):
            return fetch.download_archive(
                "m", f"{base}/a.tar.bz2", sha, 1, fetch.is_complete, what="encoder/tokens.txt",
                hub=hub, progress=lambda done, total: seen.append((done, total)))
    s = Site()
    s.pages, s.asked, s.seen, s.dir = pages, asked, seen, tmp_path
    yield s
    server.shutdown()
    server.server_close()


def _whole(path):
    return {p.name: p.read_bytes() for p in path.iterdir()} == FILES


def test_the_files_come_from_the_hub(site):
    assert _whole(site.get())
    assert site.asked == [f"/hub/{n}" for n in FILES]
    total = sum(len(d) for d in FILES.values())
    assert site.seen[-1] == (total, total) and {t for _, t in site.seen} == {total}
    assert [d for d, _ in site.seen] == sorted(d for d, _ in site.seen)   # one bar for all files
    assert [p.name for p in site.dir.iterdir()] == ["m"]


def test_an_archive_replaced_upstream_breaks_nothing(site):
    site.pages["/a.tar.bz2"] = _tar({**FILES, "encoder.int8.onnx": b"new"})
    assert _whole(site.get())


@pytest.mark.parametrize("change", [
    lambda pages: pages.pop("/hub/tokens.txt"),
    lambda pages: pages.update({"/hub/joiner.int8.onnx": b"something else"}),
], ids=["gone", "different"])
def test_the_archive_is_used_when_the_hub_fails(site, change):
    change(site.pages)
    assert _whole(site.get())
    assert site.asked[-1] == "/a.tar.bz2"
    assert [p.name for p in site.dir.iterdir()] == ["m"]


def test_when_both_fail_the_error_names_both(site):
    site.pages.pop("/hub/encoder.int8.onnx")
    site.pages["/a.tar.bz2"] = _tar({"encoder.int8.onnx": b"new"})
    with pytest.raises(OSError) as e:
        site.get()
    assert "huggingface.co: HTTP Error 404" in str(e.value)
    assert "github.com: checksum mismatch" in str(e.value)
    assert list(site.dir.iterdir()) == []


def test_a_full_disk_does_not_start_the_other_download(site, monkeypatch):
    def full(*a):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(fetch, "_save", full)
    with pytest.raises(OSError, match="No space left"):
        site.get()
    assert site.asked == ["/hub/encoder.int8.onnx"] and list(site.dir.iterdir()) == []


def test_a_model_already_there_is_left_alone(site):
    dest = site.dir / "m"
    dest.mkdir()
    for name in FILES:
        (dest / name).write_bytes(b"an older archive's")
    assert site.get() == dest and site.asked == []
    assert (dest / "tokens.txt").read_bytes() == b"an older archive's"


def test_a_second_download_of_the_same_model_does_not_disturb_the_first(site, monkeypatch):
    """A read-aloud cancelled during its download and started again: both ran in
    one process, in one directory."""
    save, nested = fetch._save, []

    def slow(resp, path, step):
        got = save(resp, path, step)
        if not nested:
            nested.append(1)
            assert _whole(site.get())
        return got
    monkeypatch.setattr(fetch, "_save", slow)
    assert _whole(site.get())
    assert [p.name for p in site.dir.iterdir()] == ["m"]
    assert "/a.tar.bz2" not in site.asked


def test_dead_addresses_share_one_timeout(monkeypatch):
    """Twelve addresses at 30 s each kept the GitHub copy waiting for 6 minutes."""
    now, given = [0.0], []

    class Socket:
        def __init__(self, *a):
            pass

        def settimeout(self, secs):
            given.append(secs)

        def connect(self, where):
            now[0] += given[-1]
            raise TimeoutError("timed out")

        def close(self):
            pass
    monkeypatch.setattr(fetch.socket, "getaddrinfo", lambda *a: [
        (socket.AF_INET, 1, 6, "", (f"192.0.2.{i}", 443)) for i in range(12)])
    monkeypatch.setattr(fetch.socket, "socket", Socket)
    monkeypatch.setattr(fetch, "time", type("T", (), {"monotonic": staticmethod(lambda: now[0])}))
    with pytest.raises(TimeoutError):
        fetch._connect(("huggingface.co", 443), 30)
    assert now[0] == 30 and len(given) == 3


def test_ipv4_is_tried_first(monkeypatch):
    """IPv6 to huggingface.co goes nowhere on some networks: with its eight
    addresses first, every file waited for minutes."""
    tried = []

    class Socket:
        def __init__(self, family, *a):
            self.family = family

        def settimeout(self, secs):
            assert secs

        def connect(self, where):
            tried.append(where[0])
            if where[0] != "::2":
                raise OSError("unreachable")

        def close(self):
            pass
    v6, v4 = socket.AF_INET6, socket.AF_INET
    monkeypatch.setattr(fetch.socket, "getaddrinfo", lambda *a: [
        (v6, 1, 6, "", ("::1", 443)), (v6, 1, 6, "", ("::2", 443)), (v4, 1, 6, "", ("192.0.2.1", 443))])
    monkeypatch.setattr(fetch.socket, "socket", Socket)
    assert fetch._connect(("huggingface.co", 443), 1).family == v6
    assert tried == ["192.0.2.1", "::1", "::2"]
    assert fetch._Connection("huggingface.co")._create_connection is fetch._connect


def test_every_model_pins_a_whole_set_of_files(tmp_path):
    hubs = {m.name: (m.hub, fetch._completeness(m.name)[0]) for m in catalog.CATALOG if m.url}
    hubs["supertonic"] = supertonic_engine._HUB, supertonic_engine._complete
    for name, (hub, complete) in hubs.items():
        assert len(hub.revision) == 40 and int(hub.revision, 16), name
        (tmp_path / name).mkdir()
        for file, sha256, size in hub.files:
            assert len(sha256) == 64 and int(sha256, 16) and size > 0, name
            (tmp_path / name / file).touch()
        assert complete(tmp_path / name), name
