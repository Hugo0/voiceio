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

echo "== voiceio --version"
voiceio --version
command -v voiceio-toggle

echo "== bundled libraries"
"$bundle/bin/python" - <<'PY'
import ctranslate2, faster_whisper, onnxruntime, sounddevice, evdev, av, numpy
print("ctranslate2", ctranslate2.__version__, "| faster-whisper", faster_whisper.__version__,
      "| onnxruntime", onnxruntime.__version__, "| av", av.__version__)
PY

echo "== whisper decode (tiny.en, one second of silence)"
"$bundle/bin/python" - <<'PY'
import numpy as np
from faster_whisper import WhisperModel
m = WhisperModel("tiny.en", device="cpu", compute_type="int8")
segs, info = m.transcribe(np.zeros(16000, dtype=np.float32))
print("decoded, duration", info.duration, "segments", len(list(segs)))
PY

echo "== distro python3 loads the IBus engine from the bundle"
PYTHONPATH="$site" python3 -c "
import gi; gi.require_version('IBus', '1.0'); from gi.repository import IBus
import voiceio.ibus.engine; print('ibus engine module ok')"

echo "== voiceio doctor (no audio or display here: failures there are expected)"
voiceio doctor 2>&1 | tail -n 40 || true
voiceio doctor --report 2>&1 | tail -n 12 || true   # no tty: prints, never posts

# The first dictation without a mic or desktop: the default model of a fresh
# install (whisper small, ~500 MB: the bundle has no sherpa-onnx or torch) loads
# and transcribes the bundled LibriSpeech clip. Exit 0 = model + transcribe
# passed; the type stage can only say "not verified" here. Releases before
# --selftest skip it (package-test.yml can test an older tag on demand).
echo "== voiceio doctor --selftest"
doctor_help=$(voiceio doctor --help)   # not piped: grep -q + pipefail would SIGPIPE it
if grep -q -- --selftest <<<"$doctor_help"; then
    out=$(voiceio doctor --selftest </dev/null 2>&1) || { echo "$out"; echo "selftest FAILED"; exit 1; }
    echo "$out"
    grep -q "^✓ transcribe" <<<"$out"
else
    echo "this release has no doctor --selftest; skipped"
fi

echo "smoke test passed"
