#!/bin/bash
# Lays out the artifacts and installs what the arm needs.
set -e
mkdir -p data requant results
for p in en eu world; do if [ -d "art/data-$p" ]; then mv "art/data-$p"/* data/; fi; done
for m in v2 ultra unified p110m; do if [ -d "art/requant-$m" ]; then mv "art/requant-$m"/* requant/; fi; done
pip install -q numpy soundfile huggingface_hub "$SHERPA"
TORCH="torch torchaudio --index-url https://download.pytorch.org/whl/cpu"
case "$1" in
  whisper-small) pip install -q faster-whisper==1.2.1 ;;
  moonshine-*) pip install -q moonshine-voice==0.1.6 ;;
  cohere-torch|cohere-verbatim) pip install -q $TORCH; pip install -q transformers==5.27.1 sentencepiece "protobuf>=4.25" ;;
  granite) pip install -q $TORCH; pip install -q transformers==5.27.1 onnxruntime==1.31.1 ;;
  gigaam-multi) pip install -q "onnx-asr[cpu,hub]==0.13.0" ;;
  cohere-onnx-int8) pip install -q --force-reinstall --no-deps art/wheel/*.whl ;;
  latency)
    pip install -q $TORCH
    pip install -q transformers==5.27.1 sentencepiece "protobuf>=4.25" faster-whisper==1.2.1 moonshine-voice==0.1.6 onnx==1.23.2 \
      onnxruntime==1.31.1 "onnx-asr[cpu,hub]==0.13.0"
    if [ -d art/wheel ]; then pip install -q --no-deps --target master art/wheel/*.whl; fi ;;
esac
pip list 2>/dev/null | grep -iE "sherpa|onnx|torch|transformers|whisper|moonshine|ctranslate" || true
df -h / | tail -1
