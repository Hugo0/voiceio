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
            stubs=(), extra: dict | None = None, shell: list[str] | None = None,
            script: Path = SCRIPT, new_session: bool = False) -> subprocess.CompletedProcess:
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
        # new_session: no controlling terminal, so /dev/tty can't be opened
        # even when pytest itself runs in one (stdin=DEVNULL alone keeps it).
        return subprocess.run([*(shell or [SHELL]), str(script), *args], env=e,
                              capture_output=True,
                              text=True, timeout=30, stdin=subprocess.DEVNULL,
                              start_new_session=new_session)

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
    assert "pipx install 'python-voiceio[desktop,sherpa]'" in r.stdout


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
    assert "uv tool install --python '>=3.11,<3.15' 'python-voiceio[desktop,sherpa]'" in r.stdout


def test_macos_uses_uv(env):
    r = env(stubs=["uv", "pipx"], extra={"VOICEIO_UNAME_S": "Darwin", "VOICEIO_UNAME_M": "arm64"})
    assert r.returncode == 0, r.stderr
    assert "uv tool install" in r.stdout and "note: this builds evdev" not in r.stdout


def test_the_way_to_voiceio_is_found_without_a_home(env):
    # cloud-init and some containers run it without HOME, voiceio not on PATH
    script = SCRIPT.read_text()
    block = script[script.index("voiceio=\n"):script.index("if [ -t 1 ] && ( true")]
    r = subprocess.run(["sh", "-euc", block + "echo done"], env={"PATH": "/usr/bin:/bin"},
                       capture_output=True, text=True)
    assert r.returncode == 0 and "done" in r.stdout, r.stderr


def test_an_intel_mac_gets_a_python_that_onnxruntime_supports(env):
    """onnxruntime's last Intel Mac release, 1.23.2, has no wheels for 3.14."""
    mac = {"VOICEIO_UNAME_S": "Darwin", "VOICEIO_UNAME_M": "x86_64"}
    _script(env.tmp / "bin" / "python3", "exit 0\n")        # 3.14 or later
    r = env(stubs=["pipx"], extra=mac)
    assert r.returncode == 1 and "Intel Mac" in r.stderr and "brew install python@3.13" in r.stderr
    r = env(stubs=["python3.13"], extra=mac)
    assert "pipx install --python python3.13" in r.stdout
    _script(env.tmp / "bin" / "python3", "exit 1\n")        # 3.13, but pipx runs on 3.14
    _script(env.tmp / "bin" / "python3.14", "exit 0\n")
    _script(env.tmp / "bin" / "pipx", f'echo "{env.tmp}/bin/python3.14"\n')
    r = env(extra=mac)
    assert "pipx install --python python3.13" in r.stdout
    r = env(stubs=["uv"], extra=mac)
    assert "uv tool install --python '>=3.11,<3.14'" in r.stdout
    r = env(extra=dict(mac, VOICEIO_UNAME_M="arm64"))
    assert "uv tool install --python '>=3.11,<3.15'" in r.stdout


@pytest.mark.parametrize("on_path", [True, False])
def test_the_last_line_names_a_command_that_runs(env, on_path):
    """uv from Homebrew: nothing puts ~/.local/bin on PATH, in a new window
    either, so "run: voiceio setup" was "command not found"."""
    tools = env.tmp / ("bin" if on_path else ".local/bin")
    _script(env.tmp / "bin" / "uv", f'''[ "$2" = install ] || exit 2
mkdir -p "{tools}"; printf '#!/bin/sh\\n' > "{tools}/voiceio"; chmod +x "{tools}/voiceio"
''')
    (env.tmp / "bin" / "mkdir").symlink_to(shutil.which("mkdir"))
    r = env(args=(), extra={"VOICEIO_UNAME_S": "Darwin", "VOICEIO_UNAME_M": "arm64"})
    assert r.returncode == 0, r.stderr
    assert f"Now run: {'voiceio' if on_path else tools / 'voiceio'} setup\n" in r.stdout
    assert "open a new shell" not in r.stdout


def test_unknown_distro_uses_pipx(env):
    r = env("unknown", stubs=["pipx"])
    assert r.returncode == 0, r.stderr
    assert "pipx install 'python-voiceio[desktop,sherpa]'" in r.stdout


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
    assert "'python-voiceio[desktop,sherpa]==1.24.8'" in r.stdout


def test_version_pin_on_arch_refuses_the_aur_and_pins_python(env):
    aur = env.tmp / "aur.json"
    aur.write_text('{"resultcount":1}')
    r = env("arch", stubs=["yay", "pipx"], args=("--dry-run", "--version", "1.24.8"),
            extra={"VOICEIO_AUR_JSON": str(aur)})
    assert r.returncode == 0, r.stderr
    assert "AUR can't install a pinned release (v1.24.8)" in r.stdout
    assert "yay -S" not in r.stdout and "'python-voiceio[desktop,sherpa]==1.24.8'" in r.stdout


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
    r = env("arch", args=(), stubs=["yay"], extra={"VOICEIO_AUR_JSON": str(aur)},
            new_session=True)
    assert r.returncode != 0 and "nothing was installed" in r.stderr
    assert not (env.tmp / "calls").exists()


PUBLISHED = "2026-12-19T12:00:00Z"
PUBLISHED_EPOCH = 1797681600          # PUBLISHED in epoch seconds


def _script(path: Path, body: str) -> None:
    path.unlink(missing_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)


def _fresh(env, assets, *, later=None, date="stub", clock_step=0):
    """A release published 60s ago. A stub sleep logs itself, swaps in
    `later` (if any; a list: one per sleep, None = that read fails) and moves
    the stub clock on by `clock_step` seconds.

    date="stub": a deterministic `date` (not the host's: BSD date has no -d,
    so these tests would fail on macOS). "host"/"busybox" use that real date
    for the release's age (the stub clock still drives the deadline)."""
    rel = _release(assets, published=PUBLISHED)
    bin_dir, tmp = env.tmp / "bin", env.tmp
    real_date = shutil.which("date")
    (tmp / "clock").write_text("1000000000")
    if date == "busybox":
        (tmp / "bb").mkdir(exist_ok=True)   # busybox picks the applet by name
        (tmp / "bb" / "date").unlink(missing_ok=True)
        (tmp / "bb" / "date").symlink_to(shutil.which("busybox"))
        parse = f'exec "{tmp}/bb/date" "$@"'
    elif date == "host":
        parse = f'exec "{real_date}" "$@"'
    else:
        parse = f"echo {PUBLISHED_EPOCH}"
    # `date -u -d "..." +%s`: the release's age. `date -u +%s`: the clock.
    _script(bin_dir / "date", f'case " $* " in *" -d "*) {parse} ;; *) cat "{tmp}/clock" ;; esac\n')
    if later is not None:
        laters = later if isinstance(later, list) else [later] * 99
        for i, text in enumerate(laters):
            if text is not None:
                (tmp / f"later{i}.json").write_text(text)
        _script(bin_dir / "sleep",
                f'echo "sleep $*" >> "{tmp}/calls"\n'
                f'n=$(cat "{tmp}/n" 2>/dev/null || echo 0); echo $((n + 1)) > "{tmp}/n"\n'
                f'rm -f "{tmp}/release.json"; [ ! -f "{tmp}/later$n.json" ] '
                f'|| cat "{tmp}/later$n.json" > "{tmp}/release.json"\n'
                f'echo $(($(cat "{tmp}/clock") + {clock_step})) > "{tmp}/clock"\n')
    now = PUBLISHED_EPOCH + 60
    return rel, {"VOICEIO_NOW": str(now), "VOICEIO_ASSET_WAIT": "0"}


def _deb_later(env):
    pkg_dir = env.tmp / "dl"
    pkg_dir.mkdir(exist_ok=True)
    (pkg_dir / DEB).write_bytes(b"deb")
    return _release({DEB: "sha256:" + hashlib.sha256(b"deb").hexdigest()},
                    base=f"file://{pkg_dir}/", published=PUBLISHED)


def _date_parses(kind: str) -> bool:
    cmd = {"host": [shutil.which("date") or "date"],
           "busybox": [shutil.which("busybox") or "busybox", "date"]}[kind]
    try:
        r = subprocess.run([*cmd, "-u", "-d", "2026-12-19 12:00:00", "+%s"],
                           capture_output=True, text=True, timeout=10)
    except OSError:
        return False
    return r.stdout.strip() == str(PUBLISHED_EPOCH)


@pytest.mark.parametrize("date", [
    "stub",
    pytest.param("host", marks=pytest.mark.skipif(not _date_parses("host"),
                                                  reason="this date has no GNU -d")),
    pytest.param("busybox", marks=pytest.mark.skipif(not _date_parses("busybox"),
                                                     reason="no busybox date")),
])
def test_a_fresh_release_waits_for_its_deb(env, date):
    """review #12: the .deb is uploaded after the release is created."""
    rel, extra = _fresh(env, {}, later=_deb_later(env), date=date)
    r = env("ubuntu", release=rel, args=(), stubs=["apt-get", "sudo"], extra=extra)
    assert r.returncode == 0, r.stderr
    assert "waiting up to 2 minutes" in r.stdout and "sha256 ok" in r.stdout
    calls = (env.tmp / "calls").read_text()
    assert calls.count("sleep 0") == 1 and "apt-get install -y /" in calls


def test_a_fresh_release_gives_up_after_a_bounded_wait(env):
    rel, extra = _fresh(env, {}, later=_release({}, published=PUBLISHED))
    r = env("ubuntu", release=rel, args=(), stubs=["apt-get", "sudo"], extra=extra)
    assert r.returncode == 1 and "has no .deb" in r.stderr
    assert (env.tmp / "calls").read_text().count("sleep 0") == 8


def test_a_fresh_release_without_its_rpm_refuses_instead_of_pypi(env):
    """security 1.25.2 LOW: don't swap in the unchecked PyPI route while the
    release is still uploading its .rpm."""
    rel, extra = _fresh(env, {}, later=_release({}, published=PUBLISHED))
    r = env("fedora", release=rel, args=(), stubs=["dnf", "sudo", "uv", "pipx"], extra=extra)
    assert r.returncode == 1 and "still uploading its .rpm" in r.stderr
    calls = (env.tmp / "calls").read_text()
    assert "uv " not in calls and "pipx " not in calls


def test_a_fresh_asset_without_a_digest_yet_is_waited_for(env):
    """An asset whose upload hasn't finished has no digest: wait, don't refuse."""
    rel, extra = _fresh(env, {DEB: None}, later=_deb_later(env))
    r = env("ubuntu", release=rel, args=(), stubs=["apt-get", "sudo"], extra=extra)
    assert r.returncode == 0, r.stderr
    assert "sha256 ok" in r.stdout
    assert (env.tmp / "calls").read_text().count("sleep 0") == 1


def test_a_fresh_asset_that_never_gets_a_digest_is_still_refused(env):
    rel, extra = _fresh(env, {DEB: None}, later=_release({DEB: None}, published=PUBLISHED))
    r = env("ubuntu", release=rel, args=(), stubs=["apt-get", "sudo"], extra=extra)
    assert r.returncode == 1 and "no checksum" in r.stderr
    calls = (env.tmp / "calls").read_text()
    assert calls.count("sleep 0") == 8 and "apt-get" not in calls


def test_a_failed_release_read_while_waiting_is_retried(env):
    rel, extra = _fresh(env, {}, later=[None, _deb_later(env)])
    r = env("ubuntu", release=rel, args=(), stubs=["apt-get", "sudo"], extra=extra)
    assert r.returncode == 0, r.stderr
    assert "trying again" in r.stdout and "sha256 ok" in r.stdout
    assert (env.tmp / "calls").read_text().count("sleep 0") == 2


SHELLS = [s for s in ("dash", "bash", "busybox") if shutil.which(s)]


def _sh(shell: str) -> list[str]:
    return [shutil.which(shell), "sh"] if shell == "busybox" else [shutil.which(shell)]


T0 = PUBLISHED_EPOCH + 60


def _clocked(env, *, appear_at=None, request_secs=(0,)):
    """A fake clock driven by the commands themselves, as in a real run:
    `sleep N` moves it N seconds; each GitHub API read through the curl stub
    takes the next of `request_secs` (the last repeats), cut off at its
    --max-time (curl's exit 28). A read that starts at or after `appear_at`
    seconds (from T0) sees the .deb. Returns (extra env, log)."""
    bin_dir, tmp = env.tmp / "bin", env.tmp
    (tmp / "clock").write_text(str(T0))
    (tmp / "durations").write_text(" ".join(map(str, request_secs)))
    _script(bin_dir / "date",
            f'case " $* " in *" -d "*) echo {PUBLISHED_EPOCH} ;; *) cat "{tmp}/clock" ;; esac\n')
    _script(bin_dir / "sleep",
            f'echo "sleep $1 at $(($(cat "{tmp}/clock") - {T0}))" >> "{tmp}/log"\n'
            f'echo $(($(cat "{tmp}/clock") + $1)) > "{tmp}/clock"\n')
    (tmp / "empty.json").write_text(_release({}, published=PUBLISHED))
    (tmp / "deb.json").write_text(_deb_later(env))
    appear = "" if appear_at is None else str(T0 + appear_at)
    real_curl = shutil.which("curl")
    _script(bin_dir / "curl", f"""
url=; max=; prev=
for a in "$@"; do
  [ "$prev" = --max-time ] && max=$a
  case $a in https://*|file://*) url=$a ;; esac
  prev=$a
done
case $url in https://api.github.com/*) ;; *) exec "{real_curl}" "$@" ;; esac
now=$(cat "{tmp}/clock")
set -- $(cat "{tmp}/durations"); d=$1
[ $# -gt 1 ] && {{ shift; echo "$*" > "{tmp}/durations"; }}
echo "read at $((now - {T0})) max=${{max:-none}} takes $d" >> "{tmp}/log"
if [ -n "$max" ] && [ "$d" -gt "$max" ]; then
  echo $((now + max)) > "{tmp}/clock"; exit 28
fi
echo $((now + d)) > "{tmp}/clock"
if [ -n "{appear}" ] && [ "$now" -ge "{appear or 0}" ]; then cat "{tmp}/deb.json"
else cat "{tmp}/empty.json"; fi
""")
    return {"VOICEIO_NOW": str(T0), "VOICEIO_ASSET_WAIT": "15", "VOICEIO_RELEASE_JSON": ""}


def _run_clocked(env, shell: str, extra: dict):
    """BusyBox sh runs its own sleep and date applets whatever PATH says, so
    under it the script is run with those two calls pointed at the stubs."""
    script = SCRIPT
    if shell == "busybox":
        text = SCRIPT.read_text()
        stubs = env.tmp / "bin"
        for a, b in (('    sleep "$nap"\n', f'    "{stubs}/sleep" "$nap"\n'),
                     ("now_s() { date -u +%s; }", f'now_s() {{ "{stubs}/date" -u +%s; }}')):
            assert text.count(a) == 1, a
            text = text.replace(a, b)
        script = env.tmp / "install-busybox.sh"
        script.write_text(text)
    return env("ubuntu", args=(), stubs=["apt-get", "sudo"], extra=extra, shell=_sh(shell),
               script=script)


def _elapsed(env) -> int:
    return int((env.tmp / "clock").read_text()) - T0


def _log(env) -> list[str]:
    return (env.tmp / "log").read_text().splitlines()


@pytest.mark.parametrize("shell", SHELLS)
def test_an_asset_that_appears_late_in_the_wait_is_found(env, shell):
    """review: an asset at 110s of the 120s budget was missed (last poll 105s)."""
    extra = _clocked(env, appear_at=110)
    r = _run_clocked(env, shell, extra)
    assert r.returncode == 0, r.stderr + "\n".join(_log(env))
    assert "sha256 ok" in r.stdout
    assert _log(env)[-1] == "read at 110 max=10 takes 0"
    assert _elapsed(env) <= 120


@pytest.mark.parametrize("shell", SHELLS)
def test_the_wait_never_sleeps_past_the_deadline(env, shell):
    extra = _clocked(env, request_secs=(0, 3))
    r = _run_clocked(env, shell, extra)
    assert r.returncode == 1 and "has no .deb" in r.stderr
    log = _log(env)
    for line in log:
        if line.startswith("sleep "):
            _, secs, _, at = line.split()
            assert int(at) + int(secs) <= 120 - 10, log   # the final read keeps its reserve
        elif line.startswith("read at ") and "max=none" not in line:
            at, cap = int(line.split()[2]), int(line.split()[3].removeprefix("max="))
            assert at + cap == 120, log                  # each read capped by what's left
    assert _elapsed(env) <= 123, log


@pytest.mark.parametrize("shell", SHELLS)
def test_a_first_read_that_hangs_ends_at_the_deadline(env, shell):
    """review: a first refresh that ran out its 105s curl timeout exited at 135s."""
    extra = _clocked(env, request_secs=(0, 1000))
    r = _run_clocked(env, shell, extra)
    assert r.returncode == 1 and "has no .deb" in r.stderr
    assert _elapsed(env) <= 120, _log(env)


def test_an_old_release_without_an_rpm_does_not_wait(env):
    r = env("fedora", stubs=["pipx", "sleep"], args=())
    assert r.returncode == 0, r.stderr
    calls = (env.tmp / "calls").read_text()
    assert "sleep" not in calls and "pipx install" in calls


@pytest.mark.parametrize("help_text", ["Usage: wget [-cqS] [-O FILE] URL", "  --https-only"])
def test_arch_with_only_wget_cannot_ask_the_aur_and_says_so(env, help_text):
    """No curl means "couldn't ask", never "not on the AUR"."""
    (env.tmp / "bin" / "curl").unlink()
    _script(env.tmp / "bin" / "wget", f'echo "{help_text}"\n')
    r = env("arch", stubs=["yay", "pipx"])
    assert r.returncode == 0, r.stderr
    assert "could not ask the AUR" in r.stdout and "no curl" in r.stdout
    assert "no voiceio package on the AUR" not in r.stdout and "yay -S voiceio" in r.stdout


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("body", [
    '{"resultcount":0,"results":[],"type":"error","version":5,"error":"Incorrect request type specified."}',
    '{"version": 5, "type": "error", "resultcount": 0, "results": [], "error": "Too many requests"}',
])
def test_arch_with_an_aur_rpc_error_says_it_could_not_ask(env, shell, body):
    """review: an RPC error carries "resultcount":0 and read as "not on the AUR"."""
    aur = env.tmp / "aur.json"
    aur.write_text(body)
    r = env("arch", stubs=["yay", "pipx"], extra={"VOICEIO_AUR_JSON": str(aur)},
            shell=_sh(shell))
    assert r.returncode == 0, r.stderr
    assert "could not ask the AUR whether it has voiceio (the lookup failed)" in r.stdout
    assert "no voiceio package on the AUR" not in r.stdout


def test_arch_with_a_failed_aur_lookup_says_so(env):
    _script(env.tmp / "bin" / "curl", "exit 22\n")
    r = env("arch", stubs=["yay", "pipx"])
    assert r.returncode == 0, r.stderr
    assert "could not ask the AUR whether it has voiceio (the lookup failed)" in r.stdout
    assert "no voiceio package on the AUR" not in r.stdout


@pytest.mark.parametrize("have, ok", [("1.24.8", True), ("1.25.1", False)])
def test_an_existing_install_and_a_different_pin(env, have, ok):
    _script(env.tmp / "bin" / "voiceio", f'[ "$1" = --version ] && echo "voiceio {have}"\n')
    r = env("ubuntu", stubs=["uv"], args=("--dry-run", "--version", "1.24.8"),
            extra={"VOICEIO_UNAME_M": "aarch64"})
    if ok:
        assert r.returncode == 0 and "v1.24.8 is already installed" in r.stdout
    else:
        assert r.returncode == 1 and "voiceio 1.25.1 is already installed" in r.stderr
        assert "uv tool install --python '>=3.11,<3.15' 'python-voiceio[desktop,sherpa]==1.24.8'" in r.stderr


@pytest.mark.parametrize("help_text", ["Usage: wget [-cqS] [-O FILE] URL", "  --https-only"])
def test_wget_is_refused_for_curl(env, help_text):
    """Neither BusyBox wget nor GNU wget (--https-only covers recursive
    downloads only, not a redirect) can be held to HTTPS: ask for curl."""
    (env.tmp / "bin" / "curl").unlink()
    _script(env.tmp / "bin" / "wget",
            f'[ "$1" = --help ] && {{ echo "{help_text}"; exit 0; }}\n'
            f'echo "wget $*" >> "{env.tmp}/calls"\n')
    r = env("ubuntu", extra={"VOICEIO_RELEASE_JSON": ""})
    assert r.returncode == 1 and "install curl" in r.stderr
    assert not (env.tmp / "calls").exists()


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
    assert text.count('--proto "$PROTO" --tlsv1.2') == 3    # every curl of fetch()
    assert "wget -" not in text and "timeout " not in text   # curl is the only client
    assert "  PROTO='=https'\n" in text


def test_a_mac_without_uv_gets_two_steps_and_no_linux_words(env):
    r = env("unknown", extra={"VOICEIO_UNAME_S": "Darwin", "VOICEIO_UNAME_M": "arm64"})
    assert r.returncode == 1
    out = r.stdout + r.stderr
    assert "astral.sh/uv/install.sh" in out and "voiceio.dev/install.sh" in out
    assert "apt" not in out and "pipx" not in out
    r = env("unknown", args=("--version", "v1.33.0"), extra={"VOICEIO_UNAME_S": "Darwin", "VOICEIO_UNAME_M": "arm64"})
    assert "install.sh | sh -s -- --version v1.33.0" in r.stdout
