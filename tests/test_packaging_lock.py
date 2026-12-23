"""The distro packages install exactly what packaging/requirements.txt lists:
every dependency we declare, pinned within our bounds, with checksums."""
import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).parents[1]
EXTRAS = ("desktop", "tts", "sherpa")
# What build-bundle.sh installs for: CPython 3.12 on x86-64 Linux.
ENV = {"python_version": "3.12", "python_full_version": "3.12.0", "sys_platform": "linux",
       "platform_system": "Linux", "platform_machine": "x86_64", "os_name": "posix",
       "implementation_name": "cpython", "platform_python_implementation": "CPython"}


def _locked() -> dict[str, tuple[str, int]]:
    text = (ROOT / "packaging/requirements.txt").read_text()
    entries = re.findall(r"(?m)^([A-Za-z0-9._-]+)==(\S+)((?: \\\n    --hash=sha256:[0-9a-f]{64})*)", text)
    assert len(entries) == len(re.findall(r"(?m)^[A-Za-z0-9]", text))      # nothing unpinned
    return {canonicalize_name(n): (v, hashes.count("--hash")) for n, v, hashes in entries}


def test_every_declared_dependency_is_locked_within_its_bounds():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    wanted = [Requirement(r) for r in project["dependencies"]]
    for extra in EXTRAS:
        wanted += [Requirement(r) for r in project["optional-dependencies"][extra]]
    locked, checked = _locked(), 0
    for req in wanted:
        if req.marker and not req.marker.evaluate(ENV | {"extra": ""}):
            continue
        name = canonicalize_name(req.name)
        assert name in locked, f"{name}: run packaging/lock.sh"
        assert req.specifier.contains(locked[name][0], prereleases=True), \
            f"{req} but {locked[name][0]} is locked: run packaging/lock.sh"
        checked += 1
    assert checked > 5


def test_every_locked_package_has_a_checksum_and_the_build_demands_it():
    assert all(hashes for _, hashes in _locked().values())
    build = (ROOT / "packaging/build-bundle.sh").read_text()
    installs = re.findall(r"uv pip install(?:[^\n]*\\\n)*[^\n]*", build)
    assert len(installs) == 2
    assert "--require-hashes" in installs[0] and "--no-deps" in installs[1]


def test_the_aur_package_ships_the_list_the_build_reads():
    aur = ROOT / "packaging/aur"
    assert (aur / "requirements.txt").resolve() == ROOT / "packaging/requirements.txt"
    assert '"requirements.txt")' in (aur / "PKGBUILD").read_text()
    assert "\tsource = requirements.txt\n" in (aur / ".SRCINFO").read_text()
    assert "requirements.txt" in (aur / "publish.sh").read_text()
