# -*- coding: utf-8 -*-
"""Write identity_probes.json: the fingerprints of the methods the built-in
identity calibration was measured with.

    python tools/write_probes.py

Run it whenever the built-in thresholds in identity.py are measured again
(tools/measure_real_pairs.py), in the same environment. At startup the engine
compares each method's fingerprint with this file, and says so when they
differ: the thresholds were then measured on embeddings made another way — a
different model, or a library that prepares its input differently — and do
not hold. See identity.embedding_probes.
"""
import json
import sys
import tempfile
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import identity as idm                                       # noqa: E402


def main() -> int:
    eng = idm.IdentityEngine(tempfile.mkdtemp(prefix="cm_probes_"), device="cuda",
                             force_reid=True)
    probes = idm.embedding_probes(eng.backends)
    versions = {}
    for pkg in ("ultralytics", "torch", "opencv-python", "onnxruntime", "tensorrt-cu13", "numpy"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    doc = {"written": f"{datetime.now():%Y-%m-%d}",
           "calibration": idm.IdentityEngine.CALIBRATION_SOURCE,
           "versions": versions,
           "probes": {k: [round(float(x), 6) for x in v] for k, v in sorted(probes.items())}}
    idm.BUILTIN_PROBES.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"{idm.BUILTIN_PROBES.name}: {', '.join(doc['probes'])}  ({versions})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
