# -*- coding: utf-8 -*-
"""How often each behaviour flag fires on real footage — and what it fired on.

    python tools/measure_behaviour.py clip1.mp4 [clip2.mp4 ...] [--out flags.jpg]

On ordinary footage, where nothing happened, every flag is by definition either a
false alarm or a harmless instance of the behaviour (someone jogging is
"running"). So the flags-per-hour this prints is an upper bound on the false
alarm load an operator would carry, and the contact sheet it draws — the person
at the moment each flag fired, with what was measured — is how to tell which
flags are noise and which are real behaviour nobody needs to act on.

Also reports how long tracker ids survive, because loitering can only fire on a
track that lives as long as the loitering limit.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import behaviour as bh                                       # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="flags.jpg")
    ap.add_argument("--loiter-sec", type=float, default=bh.BehaviourMonitor.LOITER_SEC)
    a = ap.parse_args()

    from ultralytics import YOLO
    total_sec, events, lifetimes = 0.0, [], []
    for path in a.videos:
        det = YOLO(str(ROOT / "yolov8s.pt"))
        mon = bh.BehaviourMonitor(enabled=["running", "fall", "loitering"])
        mon.LOITER_SEC = a.loiter_sec
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        first_last = {}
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
            boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
            ids = r.boxes.id.cpu().numpy().astype(int)
            for tid in ids:
                f0, _ = first_last.get(int(tid), (idx, idx))
                first_last[int(tid)] = (f0, idx)
            for ev in mon.update(boxes, ids, frame_id=idx, at=idx / fps, frame=frame):
                events.append((str(path), ev))
        cap.release()
        total_sec += (idx + 1) / fps
        lifetimes += [(l - f + 1) / fps for f, l in first_last.values()]
        print(f"  {Path(path).name}: {(idx + 1) / fps:.1f} s, "
              f"{len(first_last)} track ids, "
              f"{sum(1 for p, _ in events if p == str(path))} flags")

    L = np.asarray(lifetimes, np.float32)
    print(f"\nfootage: {total_sec:.1f} s.  track ids: {len(L)}, lifetime median "
          f"{np.median(L):.1f} s, p90 {np.percentile(L, 90):.1f} s, longest {L.max():.1f} s")
    print(f"  ids that survive the {a.loiter_sec:.0f} s loitering limit: "
          f"{np.mean(L >= a.loiter_sec):.0%}")
    per_hour = 3600.0 / max(total_sec, 1e-6)
    c = Counter(ev.kind for _, ev in events)
    print("\nflags on this footage (all of it ordinary — nothing happened):")
    for kind in ("running", "fall", "loitering"):
        print(f"  {kind:10s} {c.get(kind, 0):3d}   ~{c.get(kind, 0) * per_hour:6.0f} per hour "
              f"of similar footage")
    for p, ev in events:
        print(f"    {Path(p).name} frame {ev.frame_id:4d}  {ev.kind:9s} track {ev.track_id:3d}  "
              f"{ev.evidence}")

    tiles = []
    for p, ev in events[:32]:
        cap = cv2.VideoCapture(p)
        cap.set(cv2.CAP_PROP_POS_FRAMES, ev.frame_id)
        ok, img = cap.read()
        cap.release()
        if not ok:
            continue
        x1, y1, x2, y2 = [int(v) for v in ev.box]
        h, w = img.shape[:2]
        pad = int(0.4 * (y2 - y1))
        crop = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)].copy()
        cv2.rectangle(crop, (x1 - max(0, x1 - pad), y1 - max(0, y1 - pad)),
                      (x2 - max(0, x1 - pad), y2 - max(0, y1 - pad)), (0, 165, 255), 1)
        crop = cv2.resize(crop, (160, 200))
        bar = np.zeros((36, 160, 3), np.uint8)
        cv2.putText(bar, f"{ev.kind} f{ev.frame_id}", (3, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(bar, ev.evidence[:30], (3, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                    (180, 180, 180), 1)
        tiles.append(np.vstack([bar, crop]))
    if tiles:
        cols = 6
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack([np.pad(t, ((3, 3), (3, 3), (0, 0))) for t in tiles[i:i + cols]])
                for i in range(0, len(tiles), cols)]
        cv2.imwrite(a.out, np.vstack(rows))
        print(f"\ncontact sheet -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
