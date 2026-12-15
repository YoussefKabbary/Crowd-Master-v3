# -*- coding: utf-8 -*-
"""Do the boxes sit on the people in the frame on screen? Measured on real footage.

    python tools/measure_box_alignment.py VIDEO [--frames 760] [--min-height 350]
        [--record] [--hold S] [--out DIR]

Detection runs behind the picture, and the tracker's box trails a fast mover.
frame_sync.py holds the picture back and draws each frame with the
detector's own boxes, interpolated between the detections on either side of
it. This tool measures what that gives on footage of your choice.

It runs the app headless on VIDEO, looping, for --frames source frames, and
logs the boxes drawn on every frame shown. Then it detects people on every
source frame at full resolution as the reference: the app's body model at
1280 px, confidence 0.35. Each drawn box is scored by its overlap (IoU) with
the best reference box on the same frame. Only people at least --min-height
px tall are scored. The effect is on people near the camera, and small,
distant boxes are where the reference itself is least sure.

Reported:
- frames shown, and how far the picture was held back;
- the median IoU of the drawn boxes, and the share at 0.5 and at 0.7 or more;
- the share of reference people with a drawn box on them (IoU 0.5 or more).

--record also records the operator's view, to see what recording costs.
--hold sets CROWD_MASTER_DISPLAY_HOLD (0: no hold, boxes carried forward).
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def child(log_path: str) -> None:
    """Run the app in this process, logging what is drawn on each frame shown."""
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import frame_sync

    shown = []
    original = frame_sync.FrameSync.boxes_for

    def boxes_for(self, fid):
        b, i, c = original(self, fid)
        if not shown or shown[-1]["fid"] != int(fid):
            shown.append({"fid": int(fid), "hold": round(self.hold, 4),
                          "ids": [int(x) for x in i],
                          "boxes": np.asarray(b, float).round(1).tolist()})
        return b, i, c

    frame_sync.FrameSync.boxes_for = boxes_for

    @atexit.register
    def _dump():
        with open(log_path, "w", encoding="utf-8") as fh:
            json.dump(shown, fh)

    sys.argv = [str(ROOT / "crowd_master_v3.py")]
    runpy.run_path(sys.argv[0], run_name="__main__")


def reference(video: str, cache: Path, weights: str) -> list:
    if cache.exists():
        data = json.loads(cache.read_text())
        if data.get("video") == os.path.abspath(video):
            return data["frames"]
    import cv2
    from ultralytics import YOLO
    model = YOLO(weights)
    cap = cv2.VideoCapture(video)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        b = model.predict(f, imgsz=1280, conf=0.35, classes=[0], verbose=False)[0].boxes
        frames.append(b.xyxy.cpu().numpy().round(1).tolist() if b is not None and len(b) else [])
    cache.write_text(json.dumps({"video": os.path.abspath(video), "frames": frames}))
    return frames


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(sys.argv[2])
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("--frames", type=int, default=760, help="source frames to play (default 760)")
    ap.add_argument("--min-height", type=float, default=350.0)
    ap.add_argument("--record", action="store_true", help="record the operator's view too")
    ap.add_argument("--hold", type=float, default=None, help="CROWD_MASTER_DISPLAY_HOLD for the run")
    ap.add_argument("--out", default=None, help="folder for the logs (default: a new temp folder)")
    a = ap.parse_args()

    out = Path(a.out or tempfile.mkdtemp(prefix="box_alignment_"))
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ,
               CROWD_MASTER_VIDEO=os.path.abspath(a.video),
               CROWD_MASTER_HEADLESS="1", CROWD_MASTER_LOOP="1",
               CROWD_MASTER_MAX_FRAMES=str(a.frames),
               CROWD_MASTER_DATA_DIR=str(out / "data"),
               CROWD_MASTER_RECORD=str(out / "operator_view.mp4") if a.record else "")
    if a.hold is not None:
        env["CROWD_MASTER_DISPLAY_HOLD"] = str(a.hold)
    log = out / "drawn.json"
    print(f"Running the app on {a.video} ({a.frames} frames) ... logs in {out}")
    with open(out / "app.log", "w", encoding="utf-8", errors="replace") as fh:
        rc = subprocess.call([sys.executable, __file__, "--child", str(log)],
                             env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)
    if rc != 0 or not log.exists():
        print(f"The app run failed (exit {rc}); see {out / 'app.log'}")
        return 1
    app_log = (out / "app.log").read_text(encoding="utf-8", errors="replace")

    print("Detecting the reference boxes on every source frame ...")
    weights = os.getenv("CROWD_MASTER_BODY_MODEL", "yolov8s.pt")
    ref = reference(a.video, out / "reference.json", str(ROOT / weights)
                    if (ROOT / weights).exists() else weights)

    shown = json.loads(log.read_text())
    ious, boxed, people = [], 0, 0
    for e in shown:
        f = e["fid"]
        gts = [g for g in ref[f - 1] if g[3] - g[1] >= a.min_height] if 1 <= f <= len(ref) else []
        drawn = [b for b, t in zip(e["boxes"], e["ids"]) if t >= 0]
        for b in drawn:
            if b[3] - b[1] >= a.min_height and gts:
                ious.append(max(iou(b, g) for g in gts))
        for g in gts:
            people += 1
            boxed += any(iou(b, g) >= 0.5 for b in drawn)
    holds = np.array([e["hold"] for e in shown]) * 1000
    i = np.array(ious) if ious else np.zeros(1)
    rate = re.search(r"Avg inference ms\s*:\s*([\d.]+)\s*\(~([\d.]+) det/s\)", app_log)
    print()
    print(f"Frames shown            : {len(shown)} of {a.frames} played"
          + (f"   (detection {rate.group(2)} a second)" if rate else ""))
    print(f"Picture held back       : median {np.median(holds):.0f} ms, "
          f"95th percentile {np.quantile(holds, 0.95):.0f} ms")
    print(f"Drawn boxes, people >= {a.min_height:.0f} px: {len(ious)}  IoU median {np.median(i):.2f}  "
          f"0.5 or more {np.mean(i >= 0.5) * 100:.0f}%  0.7 or more {np.mean(i >= 0.7) * 100:.0f}%")
    print(f"People with a box on them: {boxed} of {people} "
          f"({boxed / max(people, 1) * 100:.0f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
