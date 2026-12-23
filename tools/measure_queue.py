# -*- coding: utf-8 -*-
"""In a crowd, is the wanted person compared before they are gone?

    python tools/measure_queue.py street.mp4 [--step 4] [--frames 1000]

More people want comparing with the watchlist than there are places
(IdentitySupervisor: three at a time, six a second), and whoever leaves the
picture first was never compared. This plays a clip once through the app's own
detector and tracker, examining one frame in --step as a slower machine would,
and stores what a comparison would take from everybody. Then everybody who can
be compared for three seconds or more is the wanted person once, enrolled from
the last six looks of their own track, and the real IdentitySupervisor runs
over the stored looks from the start of the clip to the moment they leave.
Twice: everybody in turn, and whoever looks like the wanted person first, as
the app does it.

  raised   of these people, how many came up as a candidate while in view, and
           how long after they could first be compared
  at best  how many would have, compared at every moment they were in view:
           what is missing between the two is lost in the queue, the rest is
           the matching
  others   how many people came up who were not the wanted one, and for certain
           not: they stood in the same picture at some time

It measures the order, not the matching. A picture from the same track, in the
same light, is the best picture there is: with one from another day fewer come
up, whatever the order (IDENTITY.md, section 0).
"""

from __future__ import annotations

import argparse
import os
import queue
import statistics
import sys
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
os.environ["CROWD_MASTER_HEADLESS"] = "1"

import crowd_master_v3 as cm                                # noqa: E402
import identity as idm                                      # noqa: E402

MIN_SEC, MIN_LOOKS, MIN_HEIGHT = 3.0, 12, 100.0


class Looks:
    """Stands where the app has its IdentitySupervisor, and only writes down."""

    def __init__(self, engine):
        self.engine, self.passes = engine, []

    def look(self, frame):
        pass

    def process(self, frame, boxes, track_ids, frame_id=0, **_):
        seen = []
        for box, tid in zip(boxes, track_ids if track_ids is not None else []):
            if int(tid) >= 0 and box[3] - box[1] >= idm.Capability.CLOTH_MIN_H:
                box = np.asarray(box, np.float32)
                seen.append((int(tid), box, self.engine.sighting(frame, box),
                             self.engine.signature(frame, box)))
        self.passes.append((frame_id, seen))
        return {}


def watch(clip: str, step: int, n_frames: int):
    """(frames a second, [(frame, [(track, box, looks, signature), ...]), ...])"""
    cfg = cm.Config()
    cfg.API_ENABLED = False
    cap = cv2.VideoCapture(clip)
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"cannot open {clip}")
    engine = idm.IdentityEngine(tempfile.mkdtemp(prefix="cm_queue_"), device=cfg.DEVICE,
                                enable_face=False)
    if "reid" not in engine.backends:
        sys.exit("ReID is not available here, and without it this would measure another matcher")
    looks, gates = Looks(engine), cm.GateManager(cfg)
    gates.gates = []
    worker = cm.DetectionWorker(
        queue.Queue(1), cm.DetectionResult(), cm.load_yolo(cfg.BODY_MODEL, cfg.DEVICE),
        cm.HeadDetector(cfg.HEAD_MODEL, cfg.DEVICE, cfg.HEAD_CONF_BASE, cfg.HEAD_IOU,
                        cfg.HEAD_PERSIST_FRAMES, predict_kw=cm.yolo_kw(cfg)),
        cm.DetectionFusion(cfg.FUSION_DIST),
        cm.SlicedInference(cfg.SLICE_ROWS, cfg.SLICE_COLS, cfg.SLICE_OVERLAP),
        cm.DensityEstimator(cfg.CROWD_THRESHOLD), cm.AdaptiveConfidence(cfg.BODY_CONF_BASE),
        gates, cm.NullOnlineLearner(), cfg, frame.shape[0], warmup_frame=frame,
        identity_sup=looks)
    i = 0
    while ok and (not n_frames or i < n_frames):
        if i % step == 0:
            worker._process(i, frame)
        i += 1
        ok = cap.grab()
        if ok and i % step == 0:
            ok, frame = cap.retrieve()
    return float(cap.get(cv2.CAP_PROP_FPS)) or 25.0, looks.passes


class Journeys:
    def observe(self, tid, *a, **k):
        return tid

    def person(self, uid):
        return None

    def on_match(self, *a):
        return 0


def replay(wanted, tracks, together, passes, fps):
    """The real scheduler over the stored looks, once for each wanted person."""
    now = [0.0]                                    # with a clock of its own
    idm.time = SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0],
                               strftime=lambda *a: "")
    after, others, at_best, rate, n = [], 0, 0, [], idm.IdentityEngine.TRACKLET_SIGHTINGS
    for w in wanted:
        seen_w = tracks[w]
        first, last = seen_w[0][0], seen_w[-n - 1][0]
        engine = idm.IdentityEngine(tempfile.mkdtemp(prefix="cm_queue_"), device="cpu",
                                    enable_face=False, enable_reid=False,
                                    enable_clothing=False)
        engine.backends = dict.fromkeys(("clothing", "reid"), idm.Backend())
        entry = idm.WatchlistEntry(person_id="w", label="w")
        for _, _, look in seen_w[-n:]:
            for kind, vec in look.items():
                entry.add_embedding(kind, vec)
        engine.watchlist["w"] = entry
        engine.reload_if_changed = lambda *a: False
        shown = {}
        engine.sighting = lambda frame, box, shown=shown: shown[box.tobytes()][0]
        engine.signature = lambda frame, box, shown=shown: shown[box.tobytes()][1]
        now[0] = 1000.0
        sup = idm.IdentitySupervisor(engine, journey=Journeys(), video_fps=fps)
        for f, seen in passes:
            if f > last:
                break
            now[0] = 1000.0 + f / fps
            shown.clear()
            shown.update({box.tobytes(): (look, sig) for _, box, look, sig in seen})
            sup.process(None, np.array([box for _, box, *_ in seen], np.float32).reshape(-1, 4),
                        np.array([tid for tid, *_ in seen], int), frame_id=f)
        hit = next((c for c in engine.candidates if c.track_id == w), None)
        if hit is not None:
            after.append((hit.frame_id - first) / fps)
        others += len({c.track_id for c in engine.candidates} & together[w])
        bursts = [[look for _, _, look in seen_w[i:i + n]] for i in range(len(seen_w) - 2 * n + 1)]
        at_best += any(engine.score_tracklet(b, entry)[0] >= engine.tracklet_thresholds["fused"]
                       for b in bursts)
        rate.append(sup.checks / max(last / fps, 1.0))
    return after, others, at_best, statistics.mean(rate)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--step", type=int, default=4, help="examine one frame in this many")
    ap.add_argument("--frames", type=int, default=1000, help="0 for the whole clip")
    args = ap.parse_args()

    fps, passes = watch(args.clip, args.step, args.frames)
    tracks = defaultdict(list)                     # track -> [(frame, height, looks)]
    together = defaultdict(set)                    # track -> everybody ever beside it
    for f, seen in passes:
        here = {tid for tid, *_ in seen}
        for tid, box, look, _ in seen:
            if "reid" in look:
                tracks[tid].append((f, float(box[3] - box[1]), look))
            together[tid] |= here - {tid}
    wanted = [t for t, v in tracks.items()
              if len(v) >= MIN_LOOKS and v[-1][0] - v[0][0] >= MIN_SEC * fps
              and statistics.median(h for _, h, _ in v) >= MIN_HEIGHT]
    k = len(wanted)
    if not k:
        sys.exit("nobody here is tall enough for long enough")

    in_view = statistics.median((tracks[w][-1][0] - tracks[w][0][0]) / fps for w in wanted)
    print(f"{Path(args.clip).name}, one frame in {args.step}: "
          f"{statistics.mean(len(s) for _, s in passes):.0f} people in a picture; {k} as the "
          f"wanted one, in view for {in_view:.1f} s (median)")
    usual = idm.IdentitySupervisor.ALIKE
    for name, alike in (("in turn", float("inf")), ("look-alikes first", usual)):
        idm.IdentitySupervisor.ALIKE = alike
        after, others, at_best, rate = replay(wanted, tracks, together, passes, fps)
        print(f"  {name:18s} raised {len(after)} ({len(after) / k:.0%})"
              + (f" after {statistics.median(after):.1f} s (median)" if after else "")
              + f"; others raised {others}; {rate:.1f} comparisons a second")
    print(f"  {'at best':18s} raised {at_best} ({at_best / k:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
