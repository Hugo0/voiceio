"""packaging/ci/zypper-classify.sh: publish.yml's openSUSE gate tells a
repository outage (inconclusive) from a config or package failure (fail),
driven here by fake zypper and rpm commands."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "packaging" / "ci" / "zypper-classify.sh"

pytestmark = pytest.mark.skipif(shutil.which("sh") is None, reason="needs sh")

# Each call pops the next code (the last one repeats) from $FAKE/<sub>.codes;
# install prints $FAKE/install.out when it exists.
ZYPPER = """#!/bin/sh
for a in "$@"; do case $a in refresh|install) sub=$a ;; esac; done
f="$FAKE/$sub.codes"
echo "$*" >> "$FAKE/calls"
set -- $(cat "$f")
code=$1
[ $# -gt 1 ] && { shift; echo "$*" > "$f"; }
[ "$sub" = install ] && [ -f "$FAKE/install.out" ] && cat "$FAKE/install.out"
exit "$code"
"""
RPM = """#!/bin/sh
echo "rpm $*" >> "$FAKE/calls"
exit "$(cat "$FAKE/rpm.code")"
"""


def run(tmp_path, mode_args, *, refresh="0", install="0", rpm_q=1, install_out=None):
    fake = tmp_path / "fake"
    bin_ = tmp_path / "bin"
    fake.mkdir()
    bin_.mkdir()
    for name, body in (("zypper", ZYPPER), ("rpm", RPM)):
        (bin_ / name).write_text(body)
        (bin_ / name).chmod(0o755)
    (fake / "refresh.codes").write_text(refresh)
    (fake / "install.codes").write_text(install)
    (fake / "rpm.code").write_text(str(rpm_q))
    if install_out is not None:
        (fake / "install.out").write_text(install_out)
    out = tmp_path / "github_output"
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "FAKE": str(fake),
           "GITHUB_OUTPUT": str(out), "ZYPPER_RETRY_SLEEP": "0"}
    p = subprocess.run(["sh", str(SCRIPT), *mode_args], env=env, capture_output=True,
                       text=True, timeout=30)
    result = out.read_text().strip() if out.exists() else ""
    calls = (fake / "calls").read_text().splitlines() if (fake / "calls").exists() else []
    return p.returncode, result, p.stdout, calls


TOOLS = ["tools", "tar", "gzip", "python3"]
RPM_ARGS = ["rpm", "rpm/voiceio-1.0-1.x86_64.rpm"]


@pytest.mark.parametrize("args", [TOOLS, RPM_ARGS])
def test_success_is_ok(tmp_path, args):
    code, result, _, calls = run(tmp_path, args)
    assert (code, result) == (0, "result=ok")
    assert sum("install" in c for c in calls) == 1


@pytest.mark.parametrize("args", [TOOLS, RPM_ARGS])
def test_104_is_a_failure_not_an_outage(tmp_path, args):
    """review: 104 three times on the tools install was 'inconclusive'."""
    code, result, out, calls = run(tmp_path, args, install="104")
    assert code == 1 and result == ""
    assert "exit 104" in out
    assert sum(" install" in c for c in calls) == 1   # no retry: it won't change


def test_106_on_the_rpm_with_the_package_installed_goes_on(tmp_path):
    """review: 106 three times exited 1 before the version/smoke checks."""
    code, result, out, calls = run(tmp_path, RPM_ARGS, install="106", rpm_q=0)
    assert (code, result) == (0, "result=ok")
    assert "rpm -q voiceio" in calls


def test_106_on_the_tools_with_them_installed_goes_on(tmp_path):
    code, result, _, calls = run(tmp_path, TOOLS, install="106", rpm_q=0)
    assert (code, result) == (0, "result=ok")
    assert "rpm -q tar gzip python3" in calls


def test_106_without_the_package_retries_then_is_inconclusive(tmp_path):
    code, result, out, calls = run(tmp_path, RPM_ARGS, install="106", rpm_q=1)
    assert (code, result) == (0, "result=inconclusive")
    assert sum(" install" in c for c in calls) == 3
    assert "inconclusive" in out


def test_106_then_success_is_ok(tmp_path):
    code, result, _, _ = run(tmp_path, RPM_ARGS, install="106 0", rpm_q=1)
    assert (code, result) == (0, "result=ok")


@pytest.mark.parametrize("args", [TOOLS, RPM_ARGS])
def test_refresh_never_working_is_inconclusive(tmp_path, args):
    code, result, out, calls = run(tmp_path, args, refresh="4")
    assert (code, result) == (0, "result=inconclusive")
    assert not any(" install" in c for c in calls)
    assert "refresh failed" in out


@pytest.mark.parametrize("args", [TOOLS, RPM_ARGS])
def test_other_code_without_a_download_error_fails(tmp_path, args):
    code, result, _, calls = run(tmp_path, args, install="8",
                                 install_out="Problem: nothing provides python3-foo\n")
    assert code == 1 and result == ""
    assert sum(" install" in c for c in calls) == 1


@pytest.mark.parametrize("args", [TOOLS, RPM_ARGS])
def test_other_code_with_a_download_error_is_an_outage(tmp_path, args):
    out_text = "File './x86_64/tar-1.35.rpm' not found on medium 'http://download.opensuse.org/'\n"
    code, result, _, calls = run(tmp_path, args, install="8", install_out=out_text)
    assert (code, result) == (0, "result=inconclusive")
    assert sum(" install" in c for c in calls) == 3


def test_a_mirror_that_recovers_is_ok(tmp_path):
    code, result, _, _ = run(tmp_path, TOOLS, refresh="4 0", install="0")
    assert (code, result) == (0, "result=ok")


def test_bad_usage(tmp_path):
    code, *_ = run(tmp_path, ["bogus", "x"])
    assert code == 2
