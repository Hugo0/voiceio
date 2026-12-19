"""site/install.sh: syntax, shellcheck, and the route it picks per machine.

Every run uses a PATH that holds only the tools the script needs plus stubs,
so the host's own uv/pipx/voiceio can't change the outcome, and fake
os-release / release JSON files, so nothing touches the network.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "site" / "install.sh"
SHELL = shutil.which("dash") or shutil.which("sh")
TOOLS = ["sed", "tr", "head", "awk", "grep", "cut", "id", "uname", "mktemp",
         "rm", "chmod", "cat", "sha256sum", "curl"]

DEB = "voiceio_9.9.9-1_amd64.deb"
RPM = "voiceio-9.9.9-1.x86_64.rpm"

OS_RELEASES = {
    "ubuntu": 'ID=ubuntu\nID_LIKE=debian\nVERSION_ID="24.04"\n',
    "debian": 'ID=debian\nVERSION_ID="12"\n',
    "fedora": "ID=fedora\nVERSION_ID=45\n",
    "tumbleweed": 'ID="opensuse-tumbleweed"\nID_LIKE="opensuse suse"\n',
    "arch": "ID=arch\n",
    "cachyos": 'ID=cachyos\nID_LIKE="arch"\n',
    "unknown": "ID=plan9os\n",
}


def _release(assets: dict[str, str | None], base: str = "https://example.invalid/") -> str:
    """Release JSON shaped like the GitHub API's: digest before the URL."""
    out = []
    for name, digest in assets.items():
        a = {"name": name, "uploader": {"login": "bot", "id": 1}}
        if digest is not None:
            a["digest"] = digest
        a["browser_download_url"] = base + name
        out.append(a)
    return json.dumps({"tag_name": "v9.9.9", "assets": out}, indent=2)


@pytest.fixture
def env(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in TOOLS:
        path = shutil.which(tool)
        if path:
            (bin_dir / tool).symlink_to(path)

    def stub(name: str) -> None:
        p = bin_dir / name
        p.write_text(f'#!/bin/sh\necho "{name} $*" >> "{tmp_path}/calls"\n')
        p.chmod(0o755)

    def run(distro: str | None = None, *, release: str | None = None, args=("--dry-run",),
            stubs=(), extra: dict | None = None) -> subprocess.CompletedProcess:
        for s in stubs:
            stub(s)
        e = {"PATH": str(bin_dir), "HOME": str(tmp_path), "VOICEIO_UNAME_M": "x86_64",
             "VOICEIO_TEST_HOOKS": "1",
             "VOICEIO_OS_RELEASE": str(tmp_path / "missing")}
        if distro:
            (tmp_path / "os-release").write_text(OS_RELEASES[distro])
            e["VOICEIO_OS_RELEASE"] = str(tmp_path / "os-release")
            e["VOICEIO_UNAME_S"] = "Linux"
        rel = tmp_path / "release.json"
        rel.write_text(release if release is not None else _release({DEB: "sha256:" + "a" * 64}))
        e["VOICEIO_RELEASE_JSON"] = str(rel)
        e.update(extra or {})
        return subprocess.run([SHELL, str(SCRIPT), *args], env=e, capture_output=True,
                              text=True, timeout=30, stdin=subprocess.DEVNULL)

    run.tmp = tmp_path
    return run


def test_syntax():
    subprocess.run([SHELL, "-n", str(SCRIPT)], check=True)


@pytest.mark.skipif(not shutil.which("shellcheck"), reason="shellcheck not installed")
def test_shellcheck():
    subprocess.run(["shellcheck", "-s", "sh", str(SCRIPT)], check=True)


@pytest.mark.parametrize("distro", ["ubuntu", "debian"])
def test_debian_family_installs_the_deb(env, distro):
    r = env(distro)
    assert r.returncode == 0, r.stderr
    assert f"apt-get install -y ./{DEB}" in r.stdout
    assert "sha256:" + "a" * 64 in r.stdout


def test_env_var_dry_run_is_the_same_as_the_flag(env):
    r = env("ubuntu", args=(), extra={"VOICEIO_DRY_RUN": "1"})
    assert r.returncode == 0, r.stderr
    assert "dry run" in r.stdout and f"./{DEB}" in r.stdout


@pytest.mark.parametrize("distro,cmd", [
    ("fedora", f"dnf install -y ./{RPM}"),
    ("tumbleweed", f"zypper --non-interactive install --allow-unsigned-rpm ./{RPM}"),
])
def test_rpm_family_installs_the_rpm(env, distro, cmd):
    r = env(distro, release=_release({DEB: "sha256:" + "a" * 64, RPM: "sha256:" + "b" * 64}))
    assert r.returncode == 0, r.stderr
    assert cmd in r.stdout


@pytest.mark.parametrize("distro", ["fedora", "tumbleweed"])
def test_rpm_family_without_an_rpm_falls_back_to_python(env, distro):
    r = env(distro, stubs=["pipx"])
    assert r.returncode == 0, r.stderr
    assert "no .rpm" in r.stdout
    assert "pipx install 'python-voiceio[desktop]'" in r.stdout


@pytest.mark.parametrize("distro", ["arch", "cachyos"])
def test_arch_family_uses_the_aur_when_it_has_voiceio(env, distro):
    aur = env.tmp / "aur.json"
    aur.write_text('{"resultcount":1,"results":[{"Name":"voiceio"}]}')
    r = env(distro, stubs=["yay"], extra={"VOICEIO_AUR_JSON": str(aur)})
    assert r.returncode == 0, r.stderr
    assert "yay -S voiceio" in r.stdout and "--noconfirm" not in r.stdout


@pytest.mark.parametrize("distro", ["arch", "cachyos"])
def test_arch_family_without_an_aur_package_uses_python(env, distro):
    aur = env.tmp / "aur.json"
    aur.write_text('{"resultcount":0,"results":[]}')
    r = env(distro, stubs=["paru", "uv"], extra={"VOICEIO_AUR_JSON": str(aur)})
    assert r.returncode == 0, r.stderr
    assert "no voiceio package on the AUR" in r.stdout
    assert "uv tool install --python '>=3.11,<3.15' 'python-voiceio[desktop]'" in r.stdout


def test_macos_uses_uv(env):
    r = env(stubs=["uv", "pipx"], extra={"VOICEIO_UNAME_S": "Darwin", "VOICEIO_UNAME_M": "arm64"})
    assert r.returncode == 0, r.stderr
    assert "uv tool install" in r.stdout and "note: this builds evdev" not in r.stdout


def test_unknown_distro_uses_pipx(env):
    r = env("unknown", stubs=["pipx"])
    assert r.returncode == 0, r.stderr
    assert "pipx install 'python-voiceio[desktop]'" in r.stdout


@pytest.mark.parametrize("distro", ["ubuntu", "arch"])
def test_non_x86_uses_python(env, distro):
    r = env(distro, stubs=["pipx", "yay"], extra={"VOICEIO_UNAME_M": "aarch64"})
    assert r.returncode == 0, r.stderr
    assert "apt-get" not in r.stdout and "yay" not in r.stdout and "pipx install" in r.stdout


def test_no_uv_no_pipx_prints_both_and_stops(env):
    r = env("unknown")
    assert r.returncode == 1
    assert "astral.sh/uv/install.sh" in r.stderr + r.stdout
    assert "pipx" in r.stderr + r.stdout


def test_missing_digest_stops_unless_no_verify(env):
    rel = _release({DEB: None})
    r = env("ubuntu", release=rel)
    assert r.returncode == 1 and "no checksum" in r.stderr
    r = env("ubuntu", release=rel, extra={"VOICEIO_NO_VERIFY": "1"})
    assert r.returncode == 0, r.stderr


def test_existing_pipx_install_is_left_alone(env):
    r = env("ubuntu", stubs=["voiceio"])
    assert r.returncode == 0
    assert "already installed" in r.stdout and "apt-get" not in r.stdout


@pytest.mark.parametrize("good", [True, False])
def test_real_run_verifies_the_download(env, good):
    """Not a dry run: download over file://, check sha256, then a stub apt-get."""
    pkg_dir = env.tmp / "dl"
    pkg_dir.mkdir()
    (pkg_dir / DEB).write_bytes(b"not really a deb")
    digest = hashlib.sha256(b"not really a deb").hexdigest() if good else "0" * 64
    rel = _release({DEB: "sha256:" + digest}, base=f"file://{pkg_dir}/")
    r = env("ubuntu", release=rel, args=(), stubs=["apt-get", "sudo"])  # root: apt-get, else sudo
    calls = (env.tmp / "calls").read_text() if (env.tmp / "calls").exists() else ""
    if good:
        assert r.returncode == 0, r.stderr
        assert "sha256 ok" in r.stdout and "apt-get install -y /" in calls
        assert "now run: voiceio setup" in r.stdout.lower()
    else:
        assert r.returncode == 1
        assert "checksum mismatch" in r.stderr and calls == ""


def test_version_pin_reads_that_release(env):
    r = env("ubuntu", args=("--dry-run", "--version", "1.25.0"))
    assert r.returncode == 0, r.stderr
    r = env("ubuntu", args=("--dry-run", "--version", "v1.25.0;rm"))
    assert r.returncode != 0 and "release tag" in r.stderr


def test_version_pin_uses_the_tag_api(env, tmp_path):
    # Without the release-JSON hook the script would fetch: check the URL it builds.
    text = SCRIPT.read_text()
    assert 'releases/tags/$VERSION' in text and "releases/latest" in text


def test_test_hooks_are_ignored_without_the_flag(env):
    r = env("arch", args=("--dry-run",), extra={"VOICEIO_TEST_HOOKS": "0"})
    # The fake os-release is ignored, so this reads the real machine instead.
    assert "arch" not in r.stdout.split("\n")[1]


def test_a_truncated_download_runs_nothing(tmp_path):
    cut = tmp_path / "cut.sh"
    text = SCRIPT.read_text()
    cut.write_text(text[: text.index('main "$@"')] + "\n")
    r = subprocess.run([SHELL, str(cut), "--dry-run"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and r.stdout == ""
    half = tmp_path / "half.sh"
    half.write_text(text[: len(text) // 2])
    r = subprocess.run([SHELL, str(half), "--dry-run"], capture_output=True, text=True, timeout=30)
    assert "==>" not in r.stdout


def test_downloads_are_https_only():
    text = SCRIPT.read_text()
    assert text.count('--proto "$PROTO" --tlsv1.2') == 2 and "--https-only" in text
    assert "  PROTO='=https'\n" in text
