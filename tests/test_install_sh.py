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
         "rm", "chmod", "cat", "sha256sum", "curl", "date"]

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


def _release(assets: dict[str, str | None], base: str = "https://example.invalid/",
             published: str = "2026-01-01T00:00:00Z") -> str:
    """Release JSON shaped like the GitHub API's: digest before the URL."""
    out = []
    for name, digest in assets.items():
        a = {"name": name, "uploader": {"login": "bot", "id": 1}}
        if digest is not None:
            a["digest"] = digest
        a["browser_download_url"] = base + name
        out.append(a)
    return json.dumps({"tag_name": "v9.9.9", "published_at": published, "assets": out}, indent=2)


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
    """Without the flag the hooks are dropped and the (stubbed) uname decides;
    a non-Linux answer means no os-release, no release lookup, no network."""
    uname = env.tmp / "bin" / "uname"
    uname.unlink()
    uname.write_text('#!/bin/sh\ncase $1 in -s) echo Plan9 ;; -m) echo riscv64 ;; esac\n')
    uname.chmod(0o755)
    r = env("arch", stubs=["pipx"], extra={"VOICEIO_TEST_HOOKS": "0", "VOICEIO_UNAME_S": "Linux",
                                           "VOICEIO_UNAME_M": "x86_64"})
    assert r.returncode == 0, r.stderr
    assert "system: Plan9 riscv64\n" in r.stdout and "arch" not in r.stdout.split("\n")[1]


# ── version pins, release state, headless Arch, fresh releases, wget ──

def test_version_pin_pins_the_python_package(env):
    """review #5: a pin is honoured on the Python route, not only .deb/.rpm."""
    r = env(stubs=["uv"], args=("--dry-run", "--version", "v1.24.8"),
            extra={"VOICEIO_UNAME_S": "Darwin", "VOICEIO_UNAME_M": "arm64"})
    assert r.returncode == 0, r.stderr
    assert "'python-voiceio[desktop]==1.24.8'" in r.stdout


def test_version_pin_on_arch_refuses_the_aur_and_pins_python(env):
    aur = env.tmp / "aur.json"
    aur.write_text('{"resultcount":1}')
    r = env("arch", stubs=["yay", "pipx"], args=("--dry-run", "--version", "1.24.8"),
            extra={"VOICEIO_AUR_JSON": str(aur)})
    assert r.returncode == 0, r.stderr
    assert "AUR can't install a pinned release (v1.24.8)" in r.stdout
    assert "yay -S" not in r.stdout and "'python-voiceio[desktop]==1.24.8'" in r.stdout


def test_rpm_without_an_rpm_keeps_the_pin(env):
    r = env("fedora", stubs=["pipx"], args=("--dry-run", "--version", "v1.24.8"))
    assert r.returncode == 0, r.stderr
    assert "v1.24.8 release has no .rpm" in r.stdout and "==1.24.8" in r.stdout


def test_an_inherited_release_variable_is_ignored(env):
    """review #6: RELEASE from the environment is not the release JSON."""
    r = env("ubuntu", extra={"RELEASE": "jammy"})
    assert r.returncode == 0, r.stderr
    assert f"./{DEB}" in r.stdout


def test_headless_arch_with_the_aur_fails(env):
    """review #11: nothing installed must not exit 0."""
    aur = env.tmp / "aur.json"
    aur.write_text('{"resultcount":1}')
    r = env("arch", args=(), stubs=["yay"], extra={"VOICEIO_AUR_JSON": str(aur)})
    assert r.returncode != 0 and "nothing was installed" in r.stderr
    assert not (env.tmp / "calls").exists()


def _fresh(env, assets, *, later=None):
    """A release published 60s ago; a stub sleep swaps in `later` (if any)."""
    rel = _release(assets, published="2026-12-19T12:00:00Z")
    if later is not None:
        (env.tmp / "later.json").write_text(later)
        sleep = env.tmp / "bin" / "sleep"
        sleep.write_text(f'#!/bin/sh\necho "sleep $*" >> "{env.tmp}/calls"\n'
                         f'cat "{env.tmp}/later.json" > "{env.tmp}/release.json"\n')
        sleep.chmod(0o755)
    import calendar
    import time
    now = calendar.timegm(time.strptime("2026-12-19T12:01:00Z", "%Y-%m-%dT%H:%M:%SZ"))
    return rel, {"VOICEIO_NOW": str(now), "VOICEIO_ASSET_WAIT": "0"}


def test_a_fresh_release_waits_for_its_deb(env):
    """review #12: the .deb is uploaded after the release is created."""
    pkg_dir = env.tmp / "dl"
    pkg_dir.mkdir()
    (pkg_dir / DEB).write_bytes(b"deb")
    later = _release({DEB: "sha256:" + hashlib.sha256(b"deb").hexdigest()},
                     base=f"file://{pkg_dir}/", published="2026-12-19T12:00:00Z")
    rel, extra = _fresh(env, {}, later=later)
    r = env("ubuntu", release=rel, args=(), stubs=["apt-get", "sudo"], extra=extra)
    assert r.returncode == 0, r.stderr
    assert "waiting up to 2 minutes" in r.stdout and "sha256 ok" in r.stdout
    calls = (env.tmp / "calls").read_text()
    assert calls.count("sleep 0") == 1 and "apt-get install -y /" in calls


def test_a_fresh_release_gives_up_after_a_bounded_wait(env):
    rel, extra = _fresh(env, {}, later=_release({}, published="2026-12-19T12:00:00Z"))
    r = env("ubuntu", release=rel, args=(), stubs=["apt-get", "sudo"], extra=extra)
    assert r.returncode == 1 and "has no .deb" in r.stderr
    assert (env.tmp / "calls").read_text().count("sleep 0") == 8


def test_an_old_release_without_an_rpm_does_not_wait(env):
    r = env("fedora", stubs=["pipx", "sleep"], args=())
    assert r.returncode == 0, r.stderr
    calls = (env.tmp / "calls").read_text()
    assert "sleep" not in calls and "pipx install" in calls


def test_a_wget_without_https_only_is_refused(env):
    """BusyBox wget rejects --https-only: ask for curl instead of failing oddly."""
    (env.tmp / "bin" / "curl").unlink()
    wget = env.tmp / "bin" / "wget"
    wget.write_text('#!/bin/sh\necho "Usage: wget [-cqS] [-O FILE] URL"\n')
    wget.chmod(0o755)
    r = env("ubuntu", extra={"VOICEIO_RELEASE_JSON": ""})
    assert r.returncode == 1 and "install curl" in r.stderr


SHELLS = [s for s in ("dash", "bash", "busybox") if shutil.which(s)]


def _sh(shell: str) -> list[str]:
    return [shutil.which(shell), "sh"] if shell == "busybox" else [shutil.which(shell)]


@pytest.mark.parametrize("shell", SHELLS)
def test_a_download_cut_inside_the_last_line_runs_nothing(tmp_path, shell):
    """review #2: cut at every byte of the final line (`main` with no args
    would drop --dry-run and really install). Only the complete line runs."""
    text = SCRIPT.read_text()
    assert text.endswith('\n{ main "$@"; }\n')
    start = text.rstrip("\n").rindex("\n") + 1
    e = {"PATH": "/nonexistent", "HOME": str(tmp_path), "VOICEIO_TEST_HOOKS": "1",
         "VOICEIO_OS_RELEASE": str(tmp_path / "missing"), "VOICEIO_UNAME_S": "Plan9",
         "VOICEIO_UNAME_M": "x86_64"}
    for end in range(start - 1, len(text) + 1):
        cut = tmp_path / "cut.sh"
        cut.write_text(text[:end])
        r = subprocess.run([*_sh(shell), str(cut), "--dry-run"], env=e, capture_output=True,
                           text=True, timeout=30, stdin=subprocess.DEVNULL)
        if end >= len(text) - 1:   # the whole line, with or without its newline
            assert "dry run" in r.stdout, (end, r.stdout, r.stderr)
        else:
            assert r.stdout == "", (shell, repr(text[start:end]), r.stdout)


def test_a_truncated_download_runs_nothing(tmp_path):
    cut = tmp_path / "cut.sh"
    text = SCRIPT.read_text()
    cut.write_text(text[: text.index('{ main "$@"; }')] + "\n")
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
