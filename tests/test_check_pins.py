"""scripts/check_pins.py: a model archive replaced upstream is noticed, and so
is a Hugging Face repository that is gone."""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import pytest

from voiceio.core.decoders import catalog

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_pins.py"


@pytest.fixture
def check(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    spec = importlib.util.spec_from_file_location("check_pins", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SMALL = b"a small file"


def _serve(check, monkeypatch, change, hub=lambda url: None):
    """GitHub, listing every pinned archive with its first pin, after `change`,
    and Hugging Face with every pinned file, unless `hub(url)` says otherwise."""
    digests = {url.rsplit("/", 1)[1]: known[0] for _, url, known in check.pinned()}
    change(digests)
    body = json.dumps({"assets": [
        {"name": n, "digest": d and f"sha256:{d}"} for n, d in digests.items()]}).encode()
    pinned = [h for _, h in check.hubs()]

    def urlopen(req, timeout=0):
        url = req.full_url
        if url.startswith("https://api.github.com/"):
            return io.BytesIO(body)
        if (other := hub(url)) is not None:
            return io.BytesIO(other)
        h = next(h for h in pinned if f"/{h.repo}/" in url and h.revision in url)
        if "/api/models/" not in url:
            return io.BytesIO(SMALL)
        return io.BytesIO(json.dumps([
            {"path": n, "size": size, **({"lfs": {"oid": sha}} if size > 1000 else {})}
            for n, sha, size in h.files]).encode())
    monkeypatch.setattr(check.urllib.request, "urlopen", urlopen)
    # The one file under 1000 bytes stands for those without a digest in the API.
    small = hashlib.sha256(SMALL).hexdigest()
    monkeypatch.setattr(check, "hubs", lambda: [("m", dataclasses.replace(h, files=tuple(
        (n, sha if size > 1000 else small, size) for n, sha, size in (*h.files, ("s.txt", "", 9)))))
        for h in pinned])
    pinned[:] = [h for _, h in check.hubs()]


V3 = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2"


def test_every_archive_voiceio_downloads_is_checked(check):
    names = [name for name, _, _ in check.pinned()]
    assert catalog.PARAKEET in names and catalog.PARAKEET_V3 in names
    assert any("supertonic" in n for n in names)
    assert all(known for _, _, known in check.pinned())


def test_matching_digests_pass_old_pins_and_missing_digests_included(check, monkeypatch):
    def change(d):
        d[V3] = catalog.info(catalog.PARAKEET_V3).sha256s[-1]
        d[next(n for n in d if "supertonic" in n)] = None
    _serve(check, monkeypatch, change)
    assert check.main() == 0


def test_a_replaced_archive_fails_and_is_named(check, monkeypatch, capsys):
    _serve(check, monkeypatch, lambda d: d.update({V3: "f" * 64}))
    assert check.main() == 1
    out = capsys.readouterr().out
    assert "parakeet-tdt-0.6b-v3: upstream now serves ffff" in out and "ok parakeet-tdt-0.6b-v2" in out


def test_a_removed_archive_fails(check, monkeypatch, capsys):
    _serve(check, monkeypatch, lambda d: d.pop(V3))
    assert check.main() == 1
    assert "no longer in k2-fsa/sherpa-onnx" in capsys.readouterr().out


def test_every_model_has_both_sources(check):
    assert [n for n, _ in check.hubs()] == [n for n, _, _ in check.pinned()]


def test_a_repository_that_is_gone_fails(check, monkeypatch, capsys):
    def hub(url):
        if "parakeet-tdt-0.6b-v3" in url:
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)
    _serve(check, monkeypatch, lambda d: None, hub)
    assert check.main() == 1
    assert "v3-int8 at 47ae16ffe829 is gone (HTTP 401)" in capsys.readouterr().out


def test_a_small_file_is_hashed(check, monkeypatch, capsys):
    _serve(check, monkeypatch, lambda d: None,
           lambda url: b"other" if url.endswith("/s.txt") else None)
    assert check.main() == 1
    assert "serves another s.txt" in capsys.readouterr().out
