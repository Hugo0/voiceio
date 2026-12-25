"""The scripts that copy a fine-tune to another machine, with stand-ins for ssh, scp and rsync."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def run(tmp_path):
    fakes = tmp_path / "bin"
    fakes.mkdir()
    calls = tmp_path / "calls"
    for name in ("ssh", "scp", "rsync", "voiceio"):
        body = 'echo "$VOICEIO_MODEL"' if name == "voiceio" else f'echo "{name} $*" >> "{calls}"'
        (fakes / name).write_text(f"#!/bin/sh\n{body}\n")
        (fakes / name).chmod(0o755)

    def go(script: str, *args: str, model: str):
        env = {**os.environ, "HOME": str(tmp_path), "PATH": f"{fakes}:{os.environ['PATH']}",
               "VOICEIO_MODEL": model, "XDG_CONFIG_HOME": str(tmp_path / ".config")}
        calls.write_text("")
        done = subprocess.run(["bash", str(SCRIPTS / script), "server", *args], env=env,
                              capture_output=True, text=True, timeout=20)
        return done, calls.read_text()
    return go


@pytest.mark.parametrize("prefix, kind, files", [
    ("", "ct2", ["model.bin"]),
    ("sherpa:", "sherpa", ["tokens.txt", "encoder.int8.onnx"]),
    ("cohere:", "cohere", ["adapter_config.json"]),
])
def test_every_kind_of_fine_tune_is_copied(run, tmp_path, prefix, kind, files):
    folder = tmp_path / "models" / "v0001-x" / kind
    folder.mkdir(parents=True)
    for name in files:
        (folder / name).write_text("x")
    done, calls = run("push_model.sh", model=f"{prefix}{folder}")
    assert done.returncode == 0 and f"rsync -a --partial --chmod=D700,F600 {folder}/" in calls
    assert f"VOICE_MODEL={prefix}$HOME" in done.stdout if prefix else "VOICE_MODEL" not in done.stdout
    done, calls = run("sync_personalization.sh", "--model", model=f"{prefix}{folder}")
    assert done.returncode == 0 and f"{folder}/ server:" in calls
    assert f"VOICE_MODEL={prefix}$HOME/models/v0001-x/{kind}" in done.stdout


def test_a_stock_model_is_not_copied_and_a_broken_one_is_an_error(run, tmp_path):
    done, calls = run("push_model.sh", model="cohere-transcribe-2.0-nano")
    assert done.returncode == 0 and "not a local fine-tune" in done.stdout and not calls
    (tmp_path / "empty").mkdir()
    done, calls = run("push_model.sh", model=f"sherpa:{tmp_path / 'empty'}")
    assert done.returncode == 1 and not calls
