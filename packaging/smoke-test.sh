#!/usr/bin/env bash
# Checks an installed voiceio package (.deb, .rpm or AUR) on a clean system: the
# CLI runs, every heavy native library imports, Whisper decodes, the default
# model transcribes the bundled clip (doctor --selftest), and the
# distro python3 can load the IBus engine from the bundle. Run as root in a
# fresh container after installing the package (see package-test.yml).
set -euo pipefail

export HOME=$(mktemp -d)   # a first-run user, nothing configured
bundle=/usr/lib/voiceio
site=$(ls -d "$bundle"/lib/python3.*/site-packages)
# Run from an empty directory, never the checkout: Python puts the current
# directory ahead of PYTHONPATH (for -c and stdin scripts) and ahead of the
# bundle (python -m), so a voiceio/ here would be imported instead of the
# package's and hide a module the package lacks. No .pyc written either.
cd "$(mktemp -d)"
export PYTHONDONTWRITEBYTECODE=1

echo "== voiceio --version"
ver=$(voiceio --version); ver=${ver##* }   # no awk: tumbleweed's base image lacks it
echo "voiceio $ver"
# EXPECT_VERSION (a tag such as v1.25.1): the package must be that release,
# not whatever "latest" was when the test fetched it.
if [[ -n ${EXPECT_VERSION:-} && $ver != "${EXPECT_VERSION#v}" ]]; then
    echo "installed voiceio $ver, but this test is for ${EXPECT_VERSION}"; exit 1
fi
command -v voiceio-toggle

echo "== bundled libraries"
BUNDLE="$bundle" "$bundle/bin/python" - <<'PY'
import os
import ctranslate2, faster_whisper, onnxruntime, sounddevice, evdev, av, numpy
import voiceio
where = os.path.realpath(voiceio.__file__)
assert where.startswith(os.path.realpath(os.environ["BUNDLE"]) + os.sep), where
print("voiceio from", where)
print("ctranslate2", ctranslate2.__version__, "| faster-whisper", faster_whisper.__version__,
      "| onnxruntime", onnxruntime.__version__, "| av", av.__version__)
PY

# From 1.27.0 the package carries sherpa-onnx, so a fresh install's default is
# Parakeet; without it every package user silently gets the slower Whisper.
if [[ $(printf '%s\n' 1.27.0 "$ver" | sort -V | head -n1) == 1.27.0 ]]; then
    echo "== default model"
    "$bundle/bin/python" - <<'PY'
from voiceio.core.decoders.catalog import PARAKEET, PARAKEET_ULTRA, default_model
from voiceio.core.decoders.sherpa import features
got = default_model("en"), default_model("de")
print("sherpa-onnx", features(), "| default models", got)
assert got == (PARAKEET, PARAKEET_ULTRA), got
PY
fi

echo "== whisper decode (tiny.en, one second of silence)"
"$bundle/bin/python" - <<'PY'
import numpy as np
from faster_whisper import WhisperModel
m = WhisperModel("tiny.en", device="cpu", compute_type="int8")
segs, info = m.transcribe(np.zeros(16000, dtype=np.float32))
print("decoded, duration", info.duration, "segments", len(list(segs)))
PY

echo "== distro python3 loads the IBus engine from the bundle"
SITE="$site" PYTHONPATH="$site" python3 -c "
import os
import gi; gi.require_version('IBus', '1.0'); from gi.repository import IBus
import voiceio.ibus.engine as engine
where = os.path.realpath(engine.__file__)
assert where.startswith(os.path.realpath(os.environ['SITE']) + os.sep), where
print('ibus engine module ok:', where)"

echo "== voiceio doctor (no audio or display here: failures there are expected)"
voiceio doctor 2>&1 | tail -n 40 || true
voiceio doctor --report 2>&1 | tail -n 12 || true   # no tty: prints, never posts

# The first dictation without a mic or desktop: the default model of a fresh
# install (Parakeet, ~660 MB; Whisper small before 1.27.0) loads
# and transcribes the bundled LibriSpeech clip. Exit 0 = model + transcribe
# passed; the type stage can only say "not verified" here. Releases before
# 1.25.0 have no --selftest and skip it (package-test.yml can test an older
# tag on demand); from 1.25.0 on a missing --selftest is a failure.
echo "== voiceio doctor --selftest"
doctor_help=$(voiceio doctor --help)   # not piped: grep -q + pipefail would SIGPIPE it
oldest=$(printf '%s\n' 1.25.0 "$ver" | sort -V | head -n1)
if grep -q -- --selftest <<<"$doctor_help"; then
    out=$(voiceio doctor --selftest </dev/null 2>&1) || { echo "$out"; echo "selftest FAILED"; exit 1; }
    echo "$out"
    grep -q "^✓ transcribe" <<<"$out"
elif [[ $oldest == 1.25.0 ]]; then
    echo "voiceio $ver should have doctor --selftest (1.25.0+), but it doesn't"; exit 1
else
    echo "voiceio $ver predates doctor --selftest (1.25.0); skipped"
fi

echo "smoke test passed"
