# -*- coding: utf-8 -*-
"""Search footage for the people who look most like a watchlist entry.

    python tools/search.py --id w1 clip1.mp4 [clip2.mp4 ...] [--top 10] [--out sheet.jpg]

This is what appearance matching is actually good for on an ordinary CCTV
camera. Measured on real 640x360 footage, an automatic "is this him?" decision
failed once more than a second or two separated the reference from the
sighting — the real person dropped below the threshold while the top strangers
sat right at it. Ranking held up much better: asked "who looks most like him?",
the real person was in the top five 77% of the time at 2-4 seconds apart and
53% at 4-10 seconds, against a 25% chance level in galleries of about twenty.

So this tool does not decide anything. It scores every person in the footage,
keeps each person's best half-second, and lays the top few out beside the
reference for a human to look at — with the time to find them in the video.
Scores are standard deviations above a typical stranger; they order the list
and nothing more.

Each sighting is a burst of six crops two frames apart, the same unit the live
system decides on, so the scores mean the same thing in both places.

Where a person comes close enough for their face (30 px between the eyes) and
the entry was enrolled with one — from a photo, say — the face ranks them
alone: the right person measured 7 to 12 sd above a typical stranger on
ChokePoint, appearance rarely reaches 3. Everyone else is ranked by
appearance, as before.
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

REF_DIR = "watchlist_refs"


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s))[:40]


def scan(eng, entry, video, step, k):
    """Every burst of every tracked person in one clip, scored against entry."""
    from ultralytics import YOLO
    det = YOLO(str(ROOT / "yolov8s.pt"))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  cannot open {video}")
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    want_face = "face" in eng.backends and bool(entry.vectors("face"))
    open_bursts = defaultdict(list)            # tid -> [(frame, box, sighting)]
    results = []
    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        r = det.track(frame, classes=[0], persist=True, verbose=False,
                      tracker="bytetrack.yaml", conf=0.25, iou=0.45)[0]
        if idx % step or r.boxes is None or r.boxes.id is None:
            continue
        for box, tid in zip(r.boxes.xyxy.cpu().numpy().astype(np.float32),
                            r.boxes.id.cpu().numpy().astype(int)):
            if box[3] - box[1] < idm.Capability.CLOTH_MIN_H:
                continue
            s = eng.sighting(frame, box)
            if want_face:
                v = eng.backends["face"].embed(frame, box)   # gates itself on eye distance
                if v is not None:
                    s["face"] = v
            if not s:
                continue
            burst = open_bursts[int(tid)]
            burst.append((idx, box, s))
            if len(burst) == k:
                scored = eng.score_tracklet([b[2] for b in burst], entry)
                if scored is not None:
                    mid = burst[len(burst) // 2]
                    results.append({"video": str(video), "tid": int(tid),
                                    "frame": mid[0], "t": mid[0] / fps,
                                    "box": mid[1], "score": scored[0],
                                    "methods": scored[1]})
                open_bursts[int(tid)] = []
    cap.release()
    return results


def sheet(ref_img, hits, out, label):
    tiles = []
    if ref_img is not None:
        tiles.append(("REFERENCE", label[:16], cv2.resize(ref_img, (90, 200))))
    caps = {}
    for i, h in enumerate(hits, 1):
        cap = caps.setdefault(h["video"], cv2.VideoCapture(h["video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, h["frame"])
        ok, img = cap.read()
        if not ok:
            continue
        x1, y1, x2, y2 = [int(v) for v in h["box"]]
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0:
            continue
        mm, ss = divmod(int(h["t"]), 60)
        tiles.append((f"#{i}  {h['score']:+.2f}",
                      f"{Path(h['video']).stem[:10]} {mm:02d}:{ss:02d}",
                      cv2.resize(crop, (90, 200))))
    for c in caps.values():
        c.release()
    cells = []
    for top, bottom, img in tiles:
        cell = np.zeros((240, 110, 3), np.uint8)
        cell[20:220, 10:100] = img
        cv2.putText(cell, top, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1)
        cv2.putText(cell, bottom, (4, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    (180, 180, 180), 1)
        cells.append(cell)
    if not cells:
        return False
    cv2.imwrite(str(out), np.hstack(cells))
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--id", required=True, help="watchlist person id")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", default="search.jpg")
    ap.add_argument("--reid", action="store_true",
                    help="use ReID even on a CPU-only install (slow, better)")
    a = ap.parse_args()

    data = Path(a.data_dir or os.getenv("CROWD_MASTER_SITE", "").strip()
                or os.getenv("CROWD_MASTER_DATA_DIR", ROOT / "DATA"))
    eng = idm.IdentityEngine(str(data), device="cuda", enable_face=True,
                             enable_reid=True, force_reid=a.reid)
    entry = eng.watchlist.get(a.id)
    if entry is None:
        print(f"{a.id} is not on the watchlist in {data}")
        return 2
    print(f"searching for {a.id} ({entry.label}) using {sorted(eng.backends)}")

    results = []
    for v in a.videos:
        r = scan(eng, entry, v, step=2, k=eng.TRACKLET_SIGHTINGS)
        print(f"  {Path(v).name}: {len(r)} half-second sightings scored")
        results += r

    # One row per person-fragment: their best half-second.
    best = {}
    for r in results:
        key = (r["video"], r["tid"])
        if key not in best or r["score"] > best[key]["score"]:
            best[key] = r
    ranked = sorted(best.values(), key=lambda r: -r["score"])
    print(f"\n{len(ranked)} people scored. Top {min(a.top, len(ranked))} — for a "
          f"person to look at, not a decision:")
    for i, r in enumerate(ranked[:a.top], 1):
        mm, ss = divmod(int(r["t"]), 60)
        print(f"  #{i:<2d} {r['score']:+5.2f} sd   {Path(r['video']).name}  "
              f"{mm:02d}:{ss:02d} (frame {r['frame']})  track {r['tid']}  "
              f"[{r['methods']}]")

    ref = cv2.imread(str(data / REF_DIR / f"{_slug(a.id)}.jpg"))
    if sheet(ref, ranked[:a.top], a.out, entry.label):
        print(f"\ncontact sheet -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
