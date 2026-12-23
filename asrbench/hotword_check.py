"""Can streaming Parakeet-unified be biased with sherpa-onnx? Each try runs in
its own process, since sherpa-onnx exits on an unsupported setting."""
import subprocess
import sys

CODE = """
import sys
sys.path.insert(0, %r)
from arms import Online
a = Online("unified-s560", greedy=%r)
a.prepare(); a.load()
import numpy as np
s = a.stream("en", ("Hetzner",))
s.feed(np.zeros(16000, np.float32)); s.finish()
print("ran")
"""
for greedy in (False, True):
    p = subprocess.run([sys.executable, "-c", CODE % (sys.path[0], greedy)], capture_output=True, text=True)
    print("greedy" if greedy else "beam search", "+ hotwords: exit", p.returncode, (p.stdout + p.stderr)[-700:], flush=True)
