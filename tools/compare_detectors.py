# -*- coding: utf-8 -*-
"""Which person detector should the app use? Measured on labelled footage.

    python tools/compare_detectors.py --caviar DIR --urfd DIR yolov8s.pt yolo26s.pt

Runs each model with the app's own settings (people only, confidence 0.25,
IoU 0.45, 640 px) over two public datasets where people are labelled:

  CAVIAR (INRIA lobby, 384x288): every person in every frame has a box.
    Every 5th frame is scored: a detection counts when it overlaps a labelled
    person by IoU >= 0.5, one to one. Recall is reported by the labelled
    person's height, because small people are where detectors part ways.
  UR Fall Detection (cam0, colour half): every frame is labelled standing,
    falling or lying. A person lying on the floor is what a fall flag needs
    to see, and what COCO-trained detectors miss most; the share of lying
    frames with any person detected is reported, beside standing frames.

And the time per frame, on this machine, for the same 640 px input.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BINS = [(0, 30), (30, 48), (48, 96), (96, 1e9)]
EVERY = 5


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def caviar_boxes(xml_path: Path):
    out = defaultdict(list)
    for fr in ET.parse(xml_path).getroot().iter("frame"):
        for ob in fr.iter("object"):
            b = ob.find("box")
            if b is None:
                continue
            xc, yc, w, h = (float(b.get(k)) for k in ("xc", "yc", "w", "h"))
            out[int(fr.get("number"))].append([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2])
    return {k: np.asarray(v, np.float32) for k, v in out.items()}


def detect(model, frame):
    r = model.predict(frame, classes=[0], conf=0.25, iou=0.45, imgsz=640, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy().astype(np.float32) if r.boxes is not None else np.zeros((0, 4))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--caviar", default="")
    ap.add_argument("--urfd", default="")
    a = ap.parse_args()
    from ultralytics import YOLO

    for name in a.models:
        model = YOLO(name)
        times = []
        print(f"\n## {Path(name).name}")
        if a.caviar:
            tp = fp = 0
            gt_by_bin = np.zeros(len(BINS))
            hit_by_bin = np.zeros(len(BINS))
            for mpg in sorted(Path(a.caviar).glob("*.mpg")):
                gt = caviar_boxes(mpg.with_name(mpg.stem + ".gt.xml"))
                cap = cv2.VideoCapture(str(mpg))
                idx = -1
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    idx += 1
                    if idx % EVERY or idx not in gt:
                        continue
                    t0 = time.perf_counter()
                    det = detect(model, frame)
                    times.append(time.perf_counter() - t0)
                    g = gt[idx]
                    M = iou_matrix(g, det)
                    matched_g, matched_d = set(), set()
                    for gi, di in sorted(np.argwhere(M >= 0.5).tolist(), key=lambda p: -M[p[0], p[1]]):
                        if gi not in matched_g and di not in matched_d:
                            matched_g.add(gi)
                            matched_d.add(di)
                    tp += len(matched_d)
                    fp += len(det) - len(matched_d)
                    for gi, box in enumerate(g):
                        h = box[3] - box[1]
                        k = next(i for i, (lo, hi) in enumerate(BINS) if lo <= h < hi)
                        gt_by_bin[k] += 1
                        hit_by_bin[k] += gi in matched_g
                cap.release()
            print(f"  CAVIAR: precision {tp / max(tp + fp, 1):.1%}, recall {hit_by_bin.sum() / max(gt_by_bin.sum(), 1):.1%} "
                  f"({int(gt_by_bin.sum())} labelled people in every {EVERY}th frame)")
            print("    recall by height: " + ", ".join(
                f"{lo:.0f}-{hi:.0f} px {hit_by_bin[i] / max(gt_by_bin[i], 1):.0%} (n={int(gt_by_bin[i])})"
                if hi < 1e8 else f"{lo:.0f}+ px {hit_by_bin[i] / max(gt_by_bin[i], 1):.0%} (n={int(gt_by_bin[i])})"
                for i, (lo, hi) in enumerate(BINS)))
        if a.urfd:
            labels = {}
            for row in csv.reader(open(Path(a.urfd) / "urfall-cam0-falls.csv")):
                labels[(row[0], int(row[1]))] = int(row[2])
            seen = defaultdict(lambda: [0, 0])
            for mp4 in sorted(Path(a.urfd).glob("fall-*-cam0.mp4")):
                seq = mp4.stem.replace("-cam0", "")
                cap = cv2.VideoCapture(str(mp4))
                idx = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    idx += 1
                    lab = labels.get((seq, idx))
                    if lab is None:
                        continue
                    frame = np.ascontiguousarray(frame[:, frame.shape[1] // 2:])
                    t0 = time.perf_counter()
                    det = detect(model, frame)
                    times.append(time.perf_counter() - t0)
                    seen[lab][0] += 1
                    seen[lab][1] += len(det) > 0
                cap.release()
            names = {-1: "standing or moving", 0: "falling", 1: "lying on the floor"}
            print("  UR Fall: person detected in " + ", ".join(
                f"{seen[k][1] / max(seen[k][0], 1):.0%} of {names[k]} frames (n={seen[k][0]})" for k in (-1, 0, 1)))
        if times:
            print(f"  time: {1000 * np.median(times):.1f} ms per frame (median, PyTorch, this GPU)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
