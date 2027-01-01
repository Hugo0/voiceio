"""packaging/ci/github-release.sh: a release is created once, complete, so what
goes in is decided before."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "packaging/ci/github-release.sh"

pytestmark = pytest.mark.skipif(not shutil.which("sha256sum"), reason="runs on Linux, in publish.yml")


@pytest.fixture
def built(tmp_path):
    for name in ("dist/voiceio.whl", "dist/voiceio.tar.gz", "deb/voiceio_1_amd64.deb",
                 "rpm/voiceio-1.x86_64.rpm", "rpm-ci/zypper-classify.sh", "aur/PKGBUILD", "aur/SRCINFO"):
        f = tmp_path / "built" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(name)
    return tmp_path / "built"


def gather(built, rpm_ok="true"):
    out = built.parent / "out"
    done = subprocess.run(["bash", str(SCRIPT), "v1.2.3", str(built), str(out)],
                          env={"PATH": "/usr/bin:/bin:/sbin", "RPM_OK": rpm_ok},
                          capture_output=True, text=True)
    files = {f.name for f in (out / "files").glob("*")}
    notes = out / "notes.md"
    return done, files, notes.read_text() if notes.exists() else ""


def test_everything_goes_in_with_its_checksum(built):
    done, files, notes = gather(built)
    assert done.returncode == 0, done.stderr
    assert files == {"voiceio.whl", "voiceio.tar.gz", "voiceio_1_amd64.deb", "voiceio-1.x86_64.rpm",
                     "PKGBUILD", "SRCINFO"}
    assert hashlib.sha256(b"deb/voiceio_1_amd64.deb").hexdigest() + "  voiceio_1_amd64.deb" in notes
    assert "blob/v1.2.3/UPGRADING.md" in notes and "`sudo dnf install" in notes


def test_an_rpm_that_failed_its_test_stays_out(built):
    done, files, notes = gather(built, rpm_ok="false")
    assert done.returncode == 0 and "No .rpm" in done.stdout
    assert not any(f.endswith(".rpm") for f in files) and "rpm" not in notes


def test_no_release_without_the_deb(built):
    (built / "deb/voiceio_1_amd64.deb").unlink()
    done, _, notes = gather(built)
    assert done.returncode != 0 and not notes


def test_only_the_last_job_may_write_to_the_repository():
    text = (ROOT / ".github/workflows/publish.yml").read_text()
    before, _, last = text.partition("\n  github-release:\n")
    assert "contents: write" not in before and "gh release" not in before
    assert last.count("contents: write") == 1
