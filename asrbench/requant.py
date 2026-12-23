"""python requant.py v2|ultra|unified|p110m OUT: the int8 encoder again from
upstream's float32 graph, with the depthwise and subsampling convolutions left
in float32 (k2-fsa/sherpa-onnx#4179 and #4510 do this in Ultra's and v3's
scripts; the published v2 and Ultra archives of 2026-11-07 predate it)."""
import hashlib
import sys
from pathlib import Path

import onnx
from huggingface_hub import snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic

from arms import tar_model

SRC = {"v2": ("csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2", "4d6040312214e0d95a267604214e60aac73c4f08"),
       "ultra": ("csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra", "498006306bf134c16efde32386d42a9ee96005c9"),
       "unified": ("csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-non-streaming", "e69c9fb5322532e9995b116b6f1e4b34ab0c4b13"),
       "p110m": ("csukuangfj/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000", "e9bea5a06247dc3f55319ff23d34b0328f2f5ddf")}

key, out = sys.argv[1], Path(sys.argv[2]) / sys.argv[1]
out.mkdir(parents=True, exist_ok=True)
repo, rev = SRC[key]
path = snapshot_download(repo, revision=rev, allow_patterns=["encoder*"], local_dir=f"/tmp/fp32-{key}") + "/encoder.onnx"
convs = [n.name for n in onnx.load(path, load_external_data=False).graph.node if n.op_type == "Conv"]
keep = [n for n in convs if "/depthwise_conv/" in n or n.startswith("/pre_encode/")]
print(key, len(convs), "convolutions,", len(keep), "kept in float32")
assert 5 < len(keep) < len(convs)
released_path = str(next(p for p in tar_model(key).glob("encoder*.onnx")))
released = onnx.load(released_path)


def weights_hash(m):
    h = hashlib.sha256()
    for t in sorted(m.graph.initializer, key=lambda t: t.name):
        h.update(t.name.encode() + onnx.numpy_helper.to_array(t).tobytes())
    return h.hexdigest()


for exclude, name in (([], "/tmp/control.onnx"), (keep, str(out / "encoder.int8.onnx"))):
    quantize_dynamic(model_input=path, model_output=name, weight_type=QuantType.QUInt8, nodes_to_exclude=exclude)
    m = onnx.load(name)
    if not exclude:
        print(key, "control: quantising everything gives the released weights:", weights_hash(m) == weights_hash(released))
        Path(name).unlink()
        continue
    del m.metadata_props[:]
    m.metadata_props.extend(released.metadata_props)
    onnx.save(m, name)
    data = Path(name).read_bytes()
    print("REQUANT", key, "encoder.int8.onnx", len(data), "sha256", hashlib.sha256(data).hexdigest())
