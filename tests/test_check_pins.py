"""scripts/check_pins.py: a model archive replaced upstream is noticed."""
from __future__ import annotations

import importlib.util
import io
import json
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


def _serve(check, monkeypatch, change):
    """GitHub, listing every pinned archive with its first pin, after `change`."""
    digests = {url.rsplit("/", 1)[1]: known[0] for _, url, known in check.pinned()}
    change(digests)
    body = json.dumps({"assets": [
        {"name": n, "digest": d and f"sha256:{d}"} for n, d in digests.items()]}).encode()
    monkeypatch.setattr(check.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(body))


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
