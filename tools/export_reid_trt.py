"""Build a TensorRT engine for the ReID model used by identity matching.

    python tools/export_reid_trt.py [model.onnx]

Writes yolo26s-reid.engine next to the ONNX file: FP16, one crop per call,
dynamic crop size around 224 px (what ultralytics' ReID wrapper feeds it).
identity.ReIDBackend uses the engine on its own when it exists, so ReID runs
on the GPU without onnxruntime-gpu. Build it on the machine that uses it, with
TensorRT 10.x (11.x builds FP16 only through nvidia-modelopt).
"""

import sys
import time
from pathlib import Path

import onnx
from ultralytics.utils.export.engine import onnx2engine

src = Path(sys.argv[1] if len(sys.argv) > 1 else "yolo26s-reid.onnx")
dst = src.with_suffix(".engine")
meta = {p.key: p.value for p in onnx.load(str(src), load_external_data=False).metadata_props}

t0 = time.perf_counter()
onnx2engine(str(src), str(dst), quantize=16, dynamic=True, shape=(1, 3, 224, 224),
            metadata=meta)
print(f"{src} -> {dst}  ({time.perf_counter() - t0:.0f} s)")
