# -*- coding: utf-8 -*-
"""Can the gait descriptor tell people apart? Measured on people walking.

    python tools/measure_gait.py clip1.mp4 [clip2.mp4 ...] [--cache DIR]

identity.GaitBackend describes a walk by the frequency content of how the
person's box width/height ratio oscillates — the stride. This asks the only
question that matters before it may corroborate anything: do two stretches of
the same person's walk look more alike than the walks of two different people?

Ground truth needs no labelling. Every track with an unbroken stretch long
enough for two windows of the length the backend uses is cut into a first and
a second window; the two windows of one track are the same person (genuine
pairs), windows of different tracks are different people (impostor pairs — a
person who left and came back under a new id would count against the
descriptor, so the result errs low). Only stretches where the person is at
least GAIT_MIN_H tall, seen in every frame or nearly, are used: the most
favourable case. Both windows come from one walk, past one camera, in the same
clothes, a second apart — a far easier test than meeting someone again
elsewhere, so a pass here is an upper bound and a failure is final.

Reports separation (d′), how often the right person's other window is the
most similar of all (rank-1, against a chance level of one in the number of
tracks), and the share of genuine and impostor pairs above the backend's
threshold.

With --cache the tracks are kept and reused, named as
tools/measure_behaviour_truth.py names them, so the two share one pass of
the detector.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import identity as idn                                       # noqa: E402

WINDOW = 60          # frames per signature: what GaitBackend keeps per track
MAX_GAP = 2          # frames a stretch may skip and still count as unbroken


def cache_path(path: str, cache: str, suffix: str = "") -> Optional[Path]:
    p = Path(path)
    return Path(cache) / f"{p.parent.name}-{p.stem}{suffix}.tracks.npz" if cache else None


def tracks_of(path: str, cache: str = "") -> Dict[int, List[Tuple[int, np.ndarray]]]:
    """tid -> [(frame, box)], from the app's detector and tracker."""
    cached = cache_path(path, cache)
    if cached is not None and cached.exists():
        d = np.load(cached)
        frames, tids, boxes = d["frame"], d["tid"], d["box"]
    else:
        from ultralytics import YOLO
        det = YOLO(str(ROOT / "yolov8s.pt"))
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames, tids, boxes = [], [], []
        idx = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            r = det.track(frame, classes=[0], persist=True, verbose=False,
                          tracker="bytetrack.yaml", conf=0.25, iou=0.45)[0]
            if r.boxes is None or r.boxes.id is None:
                continue
            for b, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy().astype(int)):
                frames.append(idx)
                tids.append(int(tid))
                boxes.append(b)
        cap.release()
        frames = np.asarray(frames, np.int32)
        tids = np.asarray(tids, np.int32)
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cached, frame=frames, tid=tids, box=boxes, fps=np.float32(fps))
    out = defaultdict(list)
    for f, tid, box in zip(frames, tids, boxes):
        out[int(tid)].append((int(f), box.astype(np.float32)))
    return out


def longest_tall_stretch(rows) -> List[np.ndarray]:
    """The longest run of boxes at least GAIT_MIN_H tall with no gap over
    MAX_GAP frames."""
    best, cur, last = [], [], None
    for f, b in sorted(rows, key=lambda r: r[0]):
        tall = b[3] - b[1] >= idn.Capability.GAIT_MIN_H
        if not tall or (last is not None and f - last > MAX_GAP):
            best = max(best, cur, key=len)
            cur = []
        if tall:
            cur.append(b)
        last = f
    return max(best, cur, key=len)


def signature(boxes) -> Optional[np.ndarray]:
    g = idn.GaitBackend()
    for b in boxes:
        g.observe(0, b)
    return g.signature(0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--cache", default="", help="keep and reuse the tracks in this directory")
    a = ap.parse_args()

    halves = []                     # (clip, tid, sig_a, sig_b)
    for path in a.videos:
        n_long = 0
        for tid, rows in tracks_of(path, a.cache).items():
            run = longest_tall_stretch(rows)
            if len(run) < 2 * WINDOW:
                continue
            sa, sb = signature(run[:WINDOW]), signature(run[WINDOW:2 * WINDOW])
            if sa is not None and sb is not None:
                halves.append((f"{Path(path).parent.name}/{Path(path).name}", tid, sa, sb))
                n_long += 1
        print(f"  {Path(path).parent.name}/{Path(path).name}: {n_long} tracks with an unbroken "
              f"{2 * WINDOW}-frame stretch at >= {idn.Capability.GAIT_MIN_H:.0f} px", flush=True)

    n = len(halves)
    if n < 3:
        print("not enough long tracks to measure anything")
        return 1
    S = np.array([[idn.Backend.similarity(halves[i][2], halves[j][3]) for j in range(n)]
                  for i in range(n)])
    gen = np.diag(S)
    imp = S[~np.eye(n, dtype=bool)]
    d = (gen.mean() - imp.mean()) / np.sqrt(0.5 * (gen.var() + imp.var()))
    rank1 = np.mean(np.argmax(S, axis=1) == np.arange(n))
    thr = idn.IdentityEngine.THRESHOLDS["gait"]
    print(f"\n{n} tracks, {len(gen)} genuine and {len(imp)} impostor pairs")
    print(f"  similarity: same person {gen.mean():.3f} ± {gen.std():.3f}, "
          f"different people {imp.mean():.3f} ± {imp.std():.3f}")
    print(f"  d' = {d:.2f}")
    print(f"  rank-1: {rank1:.0%} (chance {1 / n:.0%})")
    print(f"  above the gait threshold {thr:.2f}: same person {np.mean(gen >= thr):.0%}, "
          f"different people {np.mean(imp >= thr):.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
