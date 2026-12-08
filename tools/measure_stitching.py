# -*- coding: utf-8 -*-
"""See what journey stitching would do on your camera, join by join.

    python tools/measure_stitching.py crops.pkl <clip folder> joins.jpg 0.95,0.90,0.85

There is no ground truth for a join — nobody labelled which tracker fragments
belong to the same person — so the only honest evaluation is to look. This
replays real tracked crops through JourneyTracker at each threshold given, prints
how many joins each would make, and draws the joins made at the LAST threshold
as a contact sheet: the old fragment's final crop beside the new fragment's first,
with the similarity and the gap in frames above each pair.

Count how many pairs are visibly the same person. If most are, the threshold can
come down. If they are not — on this project's crowded 640x360 footage most were
not, even at 0.90 — leave it where it is: a wrong join tells you someone went
where they never went, which is worse than a journey that stops.

crops.pkl comes from:
    python tools/measure_real_pairs.py <clips> --cache crops.pkl
and the clip folder is wherever those clips live (names are stored in the cache).
"""

from __future__ import annotations

import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import journey as jr                                         # noqa: E402

SIGNATURE_EVERY_SEC = 0.5        # matches IdentitySupervisor.SIGNATURE_EVERY_SEC


def replay(samples, min_sim):
    """Feed crops to a fresh tracker per clip, as the live system would."""
    joins, attempts, people = [], 0, 0
    by_clip = defaultdict(list)
    for s in samples:
        by_clip[s["clip"]].append(s)
    for clip, ss in by_clip.items():
        ss.sort(key=lambda s: (s["frame"], s["tid"]))
        jt = jr.JourneyTracker()
        jt.STITCH_MIN_SIM = min_sim
        last_sig, last_seen = {}, {}
        for s in ss:
            tid = s["tid"]
            sig = None
            if s["t"] - last_sig.get(tid, -1e9) >= SIGNATURE_EVERY_SEC:
                sig = s["wb"] if s["wb"] is not None else s["plain"]
                last_sig[tid] = s["t"]
            new = tid not in jt._by_track
            uid = jt.observe(tid, s["box"], s["frame"], signature=sig, at=s["t"])
            p = jt.people[uid]
            if new and len(p.track_ids) > 1:
                joins.append((clip, last_seen.get(p.track_ids[-2]),
                              (s["frame"], s["box"]), p.joins[-1]))
            last_seen[tid] = (s["frame"], s["box"])
        attempts += jt.stitch_attempts
        people += len(jt.people)
    return joins, attempts, people


def contact_sheet(joins, clip_dir, clips, out_path, limit=32):
    tiles, caps = [], {}
    for clip, old, new, sim in joins[:limit]:
        if old is None:
            continue
        cap = caps.setdefault(clip, cv2.VideoCapture(str(Path(clip_dir) / clips[clip])))
        pair = []
        for fr, box in (old, new):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
            ok, img = cap.read()
            if not ok:
                break
            x1, y1, x2, y2 = [int(v) for v in box]
            crop = img[max(0, y1):y2, max(0, x1):x2]
            pair.append(cv2.resize(crop, (80, 180)) if crop.size else
                        np.zeros((180, 80, 3), np.uint8))
        if len(pair) != 2:
            continue
        body = np.hstack([pair[0], np.full((180, 4, 3), 255, np.uint8), pair[1]])
        bar = np.zeros((22, body.shape[1], 3), np.uint8)
        cv2.putText(bar, f"{sim:.3f} gap{new[0] - old[0]}f", (3, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(np.vstack([bar, body]))
    for c in caps.values():
        c.release()
    if not tiles:
        return 0
    drawn = len(tiles)                    # before blank tiles pad out the grid
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack([np.pad(t, ((4, 4), (4, 4), (0, 0))) for t in tiles[i:i + cols]])
            for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out_path), np.vstack(rows))
    return drawn


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    cache, clip_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    sims = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0.95]
    with open(cache, "rb") as f:
        cached = pickle.load(f)
    samples = cached[0]
    clips = cached[3] if len(cached) > 3 else None
    if clips is None:
        print("This cache has no clip names; rebuild it with measure_real_pairs.py --cache.")
        return 2
    last = []
    for m in sims:
        joins, attempts, people = replay(samples, m)
        print(f"threshold {m:.2f}: {len(joins)} joins from {attempts} attempts, "
              f"{people} journeys")
        last = joins
    n = contact_sheet(last, clip_dir, clips, out)
    if n:
        print(f"{n} joins at {sims[-1]:.2f} drawn -> {out}")
        print("Count the pairs that are visibly the same person before trusting "
              "this threshold.")
    else:
        print(f"no joins at {sims[-1]:.2f} to draw")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
