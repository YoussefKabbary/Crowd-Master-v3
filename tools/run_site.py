"""Start the cameras of a site: one Crowd Master per camera, sharing a folder.

    venv\\Scripts\\python.exe tools\\run_site.py D:\\site gate=rtsp://10.0.0.5/live hall=rtsp://10.0.0.6/live --next gate:hall

Each camera tells the others whom it flagged and looks for whom they flagged
(HANDOVER.md). A source is a video file, an rtsp:// address or webcam:0.

  --next gate:hall,lift     somebody leaving gate reaches hall or lift next.
                            Not given: every camera looks for everybody.
  --start gate="2026-12-20 18:30:00"
                            when a recording was made, so recordings line up.
  --one-by-one              play recordings one after another, not at once:
                            a camera later in the list catches up with what
                            the earlier ones reported as its clock reaches it.
                            For a machine that cannot run them all together.
  --headless                no windows (with --one-by-one, for measuring).

Each camera's own data (gates, clips, logs) goes in DATA/<camera>; the
watchlist is the site's, in the site folder: enrol into it with
CROWD_MASTER_SITE set (tools/enrol.py). Each camera's API gets its own port,
5055 upwards. Every process loads its own models: count on about 1.5 GB of
memory and a share of the GPU for each.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source_env(src: str) -> dict:
    if src.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return {"CROWD_MASTER_INPUT_MODE": "rtsp", "CROWD_MASTER_CAMERA_URL": src}
    if src.startswith("webcam:"):
        return {"CROWD_MASTER_INPUT_MODE": "webcam",
                "CROWD_MASTER_CAMERA_INDEX": src.split(":", 1)[1] or "0"}
    path = Path(src).resolve()
    if not path.exists():
        raise SystemExit(f"no such video: {path}")
    return {"CROWD_MASTER_INPUT_MODE": "file", "CROWD_MASTER_VIDEO": str(path)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", help="the folder the cameras share")
    ap.add_argument("cameras", nargs="+", help="NAME=SOURCE, one per camera")
    ap.add_argument("--next", action="append", default=[], metavar="CAM:NEXT1,NEXT2")
    ap.add_argument("--start", action="append", default=[], metavar='CAM="YYYY-MM-DD HH:MM:SS"')
    ap.add_argument("--one-by-one", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--port", type=int, default=5055, help="the first camera's API port")
    a = ap.parse_args()

    cams = []
    for item in a.cameras:
        name, sep, src = item.partition("=")
        if not sep or not name.strip() or not src.strip():
            raise SystemExit(f"cameras are NAME=SOURCE, got {item!r}")
        cams.append((name.strip(), src.strip()))
    names = [n for n, _ in cams]
    if len(set(names)) != len(names):
        raise SystemExit("two cameras have the same name")
    nxt = {}
    for item in a.next:
        cam, _, to = item.partition(":")
        unknown = [c for c in [cam] + to.split(",") if c and c not in names]
        if unknown:
            raise SystemExit(f"--next names a camera that is not given: {', '.join(unknown)}")
        nxt[cam] = to
    starts = dict(s.partition("=")[::2] for s in a.start)

    Path(a.site).mkdir(parents=True, exist_ok=True)
    procs = []
    for i, (name, src) in enumerate(cams):
        env = dict(os.environ, **source_env(src))
        env.update(CROWD_MASTER_SITE=str(Path(a.site).resolve()), CROWD_MASTER_CAMERA=name,
                   CROWD_MASTER_API_PORT=str(a.port + i), CROWD_MASTER_NEXT=nxt.get(name, ""))
        if name in starts:
            env["CROWD_MASTER_START_TIME"] = starts[name].strip('"')
        if a.headless:
            env["CROWD_MASTER_HEADLESS"] = "1"
        cmd = [sys.executable, str(ROOT / "crowd_master_v3.py")]
        print(f"camera {name}: {src}  (API port {a.port + i}"
              f"{', next: ' + nxt[name] if name in nxt else ''})", flush=True)
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
        if a.one_by_one:
            p.wait()
        else:
            procs.append(p)
            time.sleep(3.0)                 # let each load its models before the next
    code = 0
    try:
        for p in procs:
            code = p.wait() or code
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()
    return code


if __name__ == "__main__":
    sys.exit(main())
