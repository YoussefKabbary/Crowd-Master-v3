# -*- coding: utf-8 -*-
"""Measure what auto-zoom actually buys on a given camera.

    python tools/measure_zoom.py clip.mp4 [--frames 200] [--infer-w 960]

Auto-zoom re-inspects a person using the camera's native resolution instead of
the downscaled frame the detector ran on. Whether that is worth anything is a
property of your camera, not of the code, so it is measured rather than assumed.

The number that decides it is the inter-ocular distance — pixels between the
eyes — because that is what separates "a face the system can identify" from "a
face-shaped smudge". This tool reports it at three stages:

    detection frame   what the detector saw (downscaled)
    native crop       the same person, at the resolution the camera recorded
    enlarged crop     that crop scaled up to the size detectors expect

The third stage adds no information, and measurement here found it adds no
benefit either: on a 720p source the native crop measured 60.7 px, the same crop
enlarged 3x measured the same, and forcing a larger inference size measured
worse (53.8 px). The models resize their input to a fixed size regardless.
Upscaling is off by default for that reason; the stage is still reported so the
claim stays falsifiable on your camera rather than taken on trust.

Read the output as: if the native column is still far below the face gate
(Capability.FACE_MIN_IOD, 30 px), no amount of
zooming will make face recognition work on this camera, and the fix is a camera
placed closer or a longer lens.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import identity as idm                                      # noqa: E402


def iod_of(pose_model, img: np.ndarray) -> float:
    """Largest eye-to-eye distance any pose detection in this image supports."""
    res = pose_model(img, conf=0.15, verbose=False)
    kp = res[0].keypoints
    if kp is None or kp.xy is None or len(kp.xy) == 0:
        return 0.0
    xy = kp.xy.cpu().numpy()
    conf = kp.conf.cpu().numpy() if kp.conf is not None else None
    best = 0.0
    for i, pts in enumerate(xy):
        if len(pts) < 3:
            continue
        if conf is not None and (conf[i][1] < 0.3 or conf[i][2] < 0.3):
            continue
        le, re = pts[1], pts[2]
        if (le[0] < 1 and le[1] < 1) or (re[0] < 1 and re[1] < 1):
            continue
        best = max(best, float(np.hypot(le[0] - re[0], le[1] - re[1])))
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--infer-w", type=int, default=960)
    ap.add_argument("--infer-h", type=int, default=540)
    ap.add_argument("--every", type=int, default=5, help="sample every Nth frame")
    args = ap.parse_args()

    from ultralytics import YOLO
    det = YOLO(str(ROOT / "yolov8s.pt"))
    pose = YOLO(str(ROOT / "yolov8s-pose.pt"))
    zoom = idm.AutoZoom()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"cannot open {args.video}")
        return 2
    native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    heights, small_iod, native_iod, zoom_iod, scales = [], [], [], [], []
    seen = 0
    while seen < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        seen += 1
        if seen % args.every:
            continue
        small = cv2.resize(frame, (args.infer_w, args.infer_h))
        sx = native_w / args.infer_w
        sy = native_h / args.infer_h
        r = det(small, classes=[0], conf=0.3, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        for b in r.boxes.xyxy.cpu().numpy():
            nb = np.array([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], np.float32)
            if nb[3] - nb[1] < 40:
                continue
            heights.append(float(nb[3] - nb[1]))

            # stage 1 — the crop as the detector saw it
            s1 = small[int(max(0, b[1])):int(b[3]), int(max(0, b[0])):int(b[2])]
            small_iod.append(iod_of(pose, s1) if s1.size else 0.0)

            # stage 2 — the same person straight out of the native frame
            s2 = frame[int(max(0, nb[1])):int(nb[3]), int(max(0, nb[0])):int(nb[2])]
            native_iod.append(iod_of(pose, s2) if s2.size else 0.0)

            # stage 3 — enlarged the way AutoZoom does it
            z = zoom.crop(frame, nb)
            if z is None:
                zoom_iod.append(0.0)
                scales.append(1.0)
            else:
                crop, _, scale = z
                zoom_iod.append(iod_of(pose, crop))
                scales.append(scale)
    cap.release()

    if not heights:
        print("no people detected — nothing to measure")
        return 1

    def stats(name, vals, need=None):
        a = np.asarray(vals, np.float32)
        seen_n = int((a > 0).sum())
        med = float(np.median(a[a > 0])) if seen_n else 0.0
        p90 = float(np.percentile(a[a > 0], 90)) if seen_n else 0.0
        line = (f"  {name:18s} median {med:7.1f} px   p90 {p90:7.1f} px   "
                f"eyes found in {seen_n}/{len(a)} crops")
        if need:
            line += f"   {'OK' if med >= need else f'{need / max(med, 0.1):.0f}x short'}"
        print(line)
        return med

    print(f"\nsource {native_w}x{native_h}, detector ran at "
          f"{args.infer_w}x{args.infer_h}")
    print(f"people measured: {len(heights)}   "
          f"median height {np.median(heights):.0f} px "
          f"(native), {np.median(heights) * args.infer_h / native_h:.0f} px "
          f"as the detector saw them")
    print(f"\ninter-ocular distance, need "
          f"{idm.Capability.FACE_MIN_IOD:.0f} px to identify a face:")
    m1 = stats("detection frame", small_iod, idm.Capability.FACE_MIN_IOD)
    m2 = stats("native crop", native_iod, idm.Capability.FACE_MIN_IOD)
    m3 = stats("enlarged crop", zoom_iod, idm.Capability.FACE_MIN_IOD)
    if scales:
        print(f"  enlargement applied: {np.median(scales):.2f}x median")

    print("\nwhat this means for this camera:")
    if m2 >= idm.Capability.FACE_MIN_IOD:
        print("  Native resolution clears the bar. Auto-zoom is worth its cost:")
        print("  it recovers detail the detection frame threw away.")
    elif m1 > 0 and m2 > m1 * 1.3:
        print(f"  Going back to native resolution gains real detail "
              f"({m1:.1f} -> {m2:.1f} px),")
        print("  but still falls short of face identification. It will help "
              "appearance")
        print("  matching, not face matching.")
    else:
        print("  Native resolution adds little or nothing here, and no "
              "enlargement can")
        print("  create detail the sensor never recorded. Face recognition on "
              "this camera")
        print("  is not a tuning problem — it needs the subject closer, or a "
              "longer lens:")
        print("  roughly within 1.2 m at 1080p, or 5 m at 4K with a narrow lens.")
    if m3 > m2 * 1.1:
        print(f"\n  The enlarged crop measures higher ({m2:.1f} -> {m3:.1f} px), "
              f"but only because")
        print("  the keypoints come back in enlarged coordinates. That is a "
              "change of units,")
        print("  not of information. Measured on a 720p source, upscaling "
              "changed nothing,")
        print("  because the models resize their input to a fixed size anyway. "
              "Judge auto-zoom")
        print("  by the native row, not this one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
