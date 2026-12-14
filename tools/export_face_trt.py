"""Build a TensorRT engine for the face recogniser (ArcFace w600k_r50).

    python tools/export_face_trt.py [w600k_r50.onnx]

Writes w600k_r50.engine next to the ONNX file: FP16, 1 to 8 faces per call,
112x112. identity.FaceBackend uses the engine on its own when it exists, so
face embedding runs on the GPU without onnxruntime-gpu. Build it on the
machine that uses it, with TensorRT 10.x.
"""
import sys
import time
from pathlib import Path

import tensorrt as trt

src = Path(sys.argv[1] if len(sys.argv) > 1 else "w600k_r50.onnx")
dst = src.with_suffix(".engine")

log = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(log)
network = builder.create_network(0)
parser = trt.OnnxParser(network, log)
if not parser.parse(src.read_bytes()):
    for i in range(parser.num_errors):
        print(parser.get_error(i))
    sys.exit(f"cannot parse {src}")

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
if builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
inp = network.get_input(0)
profile = builder.create_optimization_profile()
profile.set_shape(inp.name, (1, 3, 112, 112), (1, 3, 112, 112), (8, 3, 112, 112))
config.add_optimization_profile(profile)

t0 = time.perf_counter()
data = builder.build_serialized_network(network, config)
if data is None:
    sys.exit("engine build failed")
dst.write_bytes(bytes(data))
print(f"{src} -> {dst}  ({time.perf_counter() - t0:.0f} s, "
      f"{'FP16' if builder.platform_has_fast_fp16 else 'FP32'})")
