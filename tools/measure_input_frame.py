# -*- coding: utf-8 -*-
"""Shrinking the picture before the network shrinks it again: what is lost?

    python tools/measure_input_frame.py street.mp4 station.mp4 ...

The networks take a picture of CROWD_MASTER_IMGSZ (640) pixels. The app used to
shrink each frame to 960 px first and hand them that; it hands them the frame
itself now. Same network, same input size, same time in the network: only what
is left of a small person differs. This finds people and heads both ways, on
frames spread over each clip, with the app's own models and settings, and
checks them against the same model at 1280 px:

  found      of the people (or heads) the 1280 px pass is sure of, how many
             the 640 px pass has
  confirmed  of what the 640 px pass has, how much the 1280 px pass sees too,
             however unsure it is

No labels are needed, and none are claimed: this compares a network with
itself on a larger input, not with the truth.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from compare_detectors import iou_matrix  # noqa: E402

LARGE, SURE_BODY, SURE_HEAD = 1280, 0.35, 0.45


def nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each point of a, how far the nearest point of b is."""
    if len(a) == 0 or len(b) == 0:
        return np.full(len(a), np.inf)
    return np.hypot(*(a[:, None, :2] - b[None, :, :2]).transpose(2, 0, 1)).min(axis=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--frames", type=int, default=40, help="spread over each clip")
    args = ap.parse_args()

    import crowd_master_v3 as cm
    cfg = cm.Config()
    settings = dict(classes=[0], iou=cfg.BODY_IOU, verbose=False, device=cfg.DEVICE)
    body, large = cm.load_yolo(cfg.BODY_MODEL, cfg.DEVICE), cm.YOLO(cfg.BODY_MODEL)
    head, large_head = (cm.HeadDetector(cfg.HEAD_MODEL, cfg.DEVICE, cfg.HEAD_CONF_BASE, cfg.HEAD_IOU,
                                        cfg.HEAD_PERSIST_FRAMES) for _ in range(2))

    def people(model, picture, size, conf):
        b = model.predict(picture, imgsz=size, conf=conf, **settings)[0].boxes
        return b.xyxy.cpu().numpy(), b.conf.cpu().numpy()

    def heads(model, picture, size):
        return np.array(model._detect_raw(picture, size), float).reshape(-1, 3)

    print(f"body {cfg.BODY_MODEL}, head {cfg.HEAD_MODEL}, {cfg.IMGSZ} px; checked against {LARGE} px\n")
    print("| clip | people: found, 960 px first | whole frame | confirmed | heads: found, 960 px first | whole frame | confirmed |")
    print("|---|---|---|---|---|---|---|")
    for clip in args.clips:
        cap = cv2.VideoCapture(clip)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            sys.exit(f"cannot open {clip}")
        # per kind and way: found, what the large pass is sure of, confirmed, all of its own
        tally = {(kind, way): np.zeros(4) for kind in ("body", "head") for way in ("shrunk", "whole")}
        for f in np.linspace(count * 0.05, count * 0.95, args.frames).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            sw, sh = cm.infer_size(w, h, cfg.INFER_W)
            every, conf = people(large, frame, LARGE, 0.10)
            sure = every[conf >= SURE_BODY]
            hall = heads(large_head, frame, LARGE)
            hsure = hall[hall[:, 2] >= SURE_HEAD]
            tall = np.median(every[:, 3] - every[:, 1]) if len(every) else 0.0
            near = max(8.0, 0.10 * float(tall))
            for way, picture, sx, sy in (("shrunk", cv2.resize(frame, (sw, sh)), w / sw, h / sh),
                                         ("whole", frame, 1.0, 1.0)):
                own = people(body, picture, cfg.IMGSZ, 0.25)[0] * [sx, sy, sx, sy]
                hit, good = iou_matrix(sure, own), iou_matrix(own, every)
                tally["body", way] += (
                    (hit.max(axis=1) >= 0.5).sum() if hit.size else 0, len(sure),
                    (good.max(axis=1) >= 0.5).sum() if good.size else 0, len(own))
                own = heads(head, picture, cfg.IMGSZ) * [sx, sy, 1.0]
                tally["head", way] += ((nearest(hsure, own) <= near).sum(), len(hsure),
                                       (nearest(own, hall) <= near).sum(), len(own))
        cap.release()
        cells = []
        for kind in ("body", "head"):
            a, b = tally[kind, "shrunk"], tally[kind, "whole"]
            found = [f"{t[0] / t[1]:.0%}" if t[1] else "-" for t in (a, b)]
            sure = [f"{t[2] / t[3]:.0%}" if t[3] else "-" for t in (a, b)]
            cells += [found[0], f"**{found[1]}** of {int(b[1])}", f"{sure[0]} → {sure[1]}"]
        print(f"| {Path(clip).stem}, {w}x{h} | " + " | ".join(cells) + " |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
