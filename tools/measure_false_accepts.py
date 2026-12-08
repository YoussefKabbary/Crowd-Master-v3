# -*- coding: utf-8 -*-
"""Measure the false-accept rate, and find the threshold this camera needs.

    python tools/measure_false_accepts.py clip.mp4 --truth w1:0-78 [--data-dir DATA]

Every threshold in identity.py is a placeholder until this has been run on the
camera it will be used with. A threshold is only meaningful next to two numbers:
how often it flags someone who is NOT on the watchlist (false accepts), and how
often it misses someone who IS (false rejects). This tool measures both.

Ground truth is given as frame ranges per watchlist id:

    --truth w1:0-78            person w1 is on screen in frames 0 to 78
    --truth w1:0-78,300-360    ...and again in 300 to 360
    --truth w1:0-78 --truth w2:500-620

Any detected person in a frame not covered by a range is treated as a stranger.
That is only correct if the enrolled person is the only one on screen during
their range — choose ranges accordingly, or the "genuine" scores will be
contaminated by bystanders.

What comes out:

  * the similarity distribution for genuine sightings and for strangers
  * false accepts and false rejects at the threshold currently configured
  * the lowest threshold with zero false accepts on this footage, and what it
    costs in missed sightings

The last number is the one to read. If zero false accepts requires a threshold so
high that the genuine person is missed most of the time, the method does not
separate people on this camera, and no threshold will fix that.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import identity as idm                                      # noqa: E402


def parse_truth(items):
    """'w1:0-78,300-360' -> {'w1': [(0, 78), (300, 360)]}"""
    out = defaultdict(list)
    for item in items or []:
        pid, _, spans = item.partition(":")
        for span in spans.split(","):
            a, _, b = span.partition("-")
            out[pid.strip()].append((int(a), int(b)))
    return dict(out)


def who_at(frame_idx, truth):
    for pid, spans in truth.items():
        for a, b in spans:
            if a <= frame_idx <= b:
                return pid
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--truth", action="append", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--method", default="clothing",
                    choices=["clothing", "reid", "face"])
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data_dir or os.getenv("CROWD_MASTER_DATA_DIR", ROOT / "DATA"))
    truth = parse_truth(args.truth)
    eng = idm.IdentityEngine(
        str(data), device="cuda",
        enable_face=args.method == "face",
        enable_reid=args.method == "reid",
        enable_clothing=args.method == "clothing",
        enable_gait=False, force_reid=args.method == "reid")
    backend = eng.backends.get(args.method)
    if backend is None:
        print(f"{args.method} backend is not available on this install.")
        return 2
    refs = {pid: e.vectors(args.method) for pid, e in eng.watchlist.items()}
    refs = {pid: v for pid, v in refs.items() if v}
    if not refs:
        print(f"No watchlist entry has a {args.method} embedding in {data}.")
        return 2
    missing = [p for p in truth if p not in refs]
    if missing:
        print(f"Truth names ids not on the watchlist: {missing}")
        return 2

    from ultralytics import YOLO
    det = YOLO(str(ROOT / "yolov8s.pt"))
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"cannot open {args.video}")
        return 2

    genuine = []                 # score of the true person against their own entry
    impostor = []                # best score of a stranger against any entry
    impostor_where = []          # (frame, score, pid it resembled)
    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if args.max_frames and idx >= args.max_frames:
            break
        if idx % args.every:
            continue
        r = det(frame, classes=[0], conf=0.35, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        present = who_at(idx, truth)
        boxes = r.boxes.xyxy.cpu().numpy()
        for box in boxes:
            box = box.astype(np.float32)
            vec = backend.embed(frame, box)
            # Score exactly the way IdentityEngine.check does, or the numbers
            # this tool reports would describe a matcher that is not running:
            # for clothing, plain-to-plain and balanced-to-balanced, best of two.
            vec_wb = (backend.embed_balanced(frame, box)
                      if args.method == "clothing" else None)
            if vec is None and vec_wb is None:
                continue

            def score_against(pid, vec=vec, vec_wb=vec_wb):
                best_s = 0.0
                for live, key in ((vec, args.method), (vec_wb, "clothing_wb")):
                    if live is None:
                        continue
                    for ref in eng.watchlist[pid].vectors(key):
                        if ref.shape == live.shape:
                            best_s = max(best_s, idm.Backend.similarity(live, ref))
                return best_s

            best_pid, best = None, 0.0
            for pid in refs:
                sc = score_against(pid)
                if sc > best:
                    best_pid, best = pid, sc
            # One person per labelled range: when exactly one box is on screen,
            # it is them. With several boxes the labelling is ambiguous, so the
            # frame is skipped rather than guessed at.
            if present is not None:
                if len(boxes) != 1:
                    continue
                genuine.append(score_against(present))
            else:
                impostor.append(best)
                impostor_where.append((idx, best, best_pid))
    cap.release()

    thr = idm.IdentityEngine.THRESHOLDS[args.method]
    g = np.asarray(genuine, np.float32)
    i = np.asarray(impostor, np.float32)

    def dist(name, a):
        if len(a) == 0:
            print(f"  {name:9s} no samples")
            return
        print(f"  {name:9s} n={len(a):4d}   min {a.min():.3f}   "
              f"median {np.median(a):.3f}   p95 {np.percentile(a, 95):.3f}   "
              f"max {a.max():.3f}")

    print(f"\nmethod: {args.method}    watchlist: {sorted(refs)}    "
          f"sampled every {args.every} frames")
    print("\nsimilarity distributions:")
    dist("genuine", g)
    dist("strangers", i)

    if len(g) == 0 or len(i) == 0:
        print("\nNeed both genuine and stranger samples to say anything. "
              "Check the --truth ranges.")
        return 1

    fa = int((i >= thr).sum())
    fr = int((g < thr).sum())
    print(f"\nat the configured threshold {thr:.2f}:")
    print(f"  false accepts  {fa}/{len(i)}  ({fa / len(i):.1%})"
          f"   <- strangers who would raise an alert")
    print(f"  false rejects  {fr}/{len(g)}  ({fr / len(g):.1%})"
          f"   <- sightings of the real person that are missed")

    safe = float(i.max()) + 1e-4
    kept = float((g >= safe).mean())
    print(f"\nlowest threshold with zero false accepts on this footage: {safe:.3f}")
    print(f"  at that threshold the real person is still caught in "
          f"{kept:.1%} of sightings")

    overlap = float(np.median(g)) - float(i.max())
    print("\nverdict:")
    if kept >= 0.5 and overlap > 0:
        print(f"  The method separates this person from these strangers "
              f"(genuine median sits {overlap:+.3f} above the highest stranger).")
        print("  A threshold near the value above is defensible on this camera — "
              "but only for")
        print("  strangers like the ones in this footage. Re-measure when the "
              "crowd changes.")
    elif kept > 0:
        print("  Overlap. Zero false accepts is reachable only by missing most "
              "real sightings.")
        print("  On this footage the method cannot tell these people apart "
              "reliably.")
    else:
        print("  No separation: some stranger scores as high as the real "
              "person ever does.")
        print("  No threshold fixes this. The method is not usable for these "
              "people here.")

    if fa:
        worst = sorted(impostor_where, key=lambda t: -t[1])[:5]
        print("\nstrangers that crossed the configured threshold (frame, score, "
              "resembled):")
        for f, s, p in worst:
            print(f"  frame {f:5d}   {s:.3f}   {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
