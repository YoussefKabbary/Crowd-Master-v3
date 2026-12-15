# -*- coding: utf-8 -*-
"""Measure appearance matching on real footage, with ground truth for free.

    python tools/measure_real_pairs.py clip1.mp4 clip2.mp4 ... [--reid] [--every 3]

Measuring a false-accept rate normally needs someone to label who is who. This
tool avoids that by using two facts that hold without labelling:

  * Two people detected in the SAME frame are different people. Every such pair
    is a guaranteed impostor pair. (Pairs whose boxes overlap heavily are
    skipped — those can be one person detected twice.)
  * The same tracker ID a short time later (0.5 - 2 s) is almost always the same
    person. These are the genuine pairs. "Almost": the tracker on this project's
    footage issues 8.47 IDs per person and sometimes hands one ID to a
    different person, so a pair whose box jumps or changes size implausibly is
    discarded. Any contamination that survives can only make the genuine
    scores look WORSE, never better — so the false-reject figures here are
    pessimistic, and the false-accept figures (which use only impostor pairs)
    are clean.

What it reports, for each method:

  * genuine and impostor score distributions
  * false accepts (strangers over the threshold) and false rejects (the same
    person under it) at several thresholds, including the configured one
  * the threshold that holds false accepts to 1% and to 0.1%, and what that
    costs in missed sightings
  * an upper bound on false candidates per hour at the live check rate

Also reports what the camera supports — person heights and eye distances — so
the numbers can be read against the capability gate.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import identity as idm                                      # noqa: E402


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def collect(videos, every, want_reid, pose_every):
    from ultralytics import YOLO
    cloth = idm.ClothingBackend()
    reid = None
    if want_reid:
        reid = idm.ReIDBackend(device="cuda", allow_cpu=True)
        if not reid.available:
            print("  ReID requested but unavailable; continuing without it")
            reid = None
    pose = YOLO(str(ROOT / "yolov8s-pose.pt"))

    samples = []          # dicts: clip, frame, tid, box, h, plain, wb, reid
    heights, iods = [], []
    for ci, path in enumerate(videos):
        det = YOLO(str(ROOT / "yolov8s.pt"))          # fresh tracker per clip
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"  cannot open {path}")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        idx = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            r = det.track(frame, classes=[0], persist=True, verbose=False,
                          tracker="bytetrack.yaml", conf=0.25, iou=0.45)[0]
            if idx % every:
                continue
            if r.boxes is None or r.boxes.id is None or len(r.boxes) == 0:
                continue
            boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
            ids = r.boxes.id.cpu().numpy().astype(int)
            posed = None
            if idx % pose_every == 0:
                pr = pose(frame, conf=0.15, verbose=False)[0]
                if pr.keypoints is not None and pr.keypoints.xy is not None:
                    posed = (pr.boxes.xyxy.cpu().numpy() if pr.boxes is not None else None,
                             pr.keypoints.xy.cpu().numpy(),
                             pr.keypoints.conf.cpu().numpy()
                             if pr.keypoints.conf is not None else None)
            for box, tid in zip(boxes, ids):
                h = float(box[3] - box[1])
                heights.append(h)
                if posed is not None:
                    d = idm.IdentitySupervisor._iod_for(box, posed, (1.0, 1.0))
                    if d > 0:
                        iods.append(d)
                if h < idm.Capability.CLOTH_MIN_H:
                    continue
                s = {"clip": ci, "frame": idx, "t": idx / fps, "tid": int(tid),
                     "box": box, "h": h,
                     "plain": cloth.embed(frame, box),
                     "wb": cloth.embed_balanced(frame, box),
                     "reid": None}
                if reid is not None and h >= idm.Capability.REID_MIN_H:
                    s["reid"] = reid.embed(frame, box)
                samples.append(s)
        cap.release()
        print(f"  {Path(path).name}: {idx + 1} frames read, "
              f"{sum(1 for s in samples if s['clip'] == ci)} person crops kept")
    # Fingerprints of the methods that made these embeddings: a calibration is
    # only valid for embeddings made the same way (identity.embedding_probes).
    probes = idm.embedding_probes({"clothing": cloth, **({"reid": reid} if reid else {})})
    return samples, heights, iods, probes


def pairs(samples, gap_lo, gap_hi):
    by_frame = defaultdict(list)
    by_track = defaultdict(list)
    for s in samples:
        by_frame[(s["clip"], s["frame"])].append(s)
        by_track[(s["clip"], s["tid"])].append(s)

    impostor = []
    for group in by_frame.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if iou(a["box"], b["box"]) > 0.3:
                    continue                   # possibly one person twice
                impostor.append((a, b))

    genuine = []
    for seq in by_track.values():
        seq.sort(key=lambda s: s["t"])
        for i, a in enumerate(seq):
            for b in seq[i + 1:]:
                gap = b["t"] - a["t"]
                if gap < gap_lo:
                    continue
                if gap > gap_hi:
                    break
                ratio = b["h"] / max(a["h"], 1.0)
                if not 0.75 <= ratio <= 1.33:
                    continue                   # size jumped: likely an ID swap
                ca = ((a["box"][0] + a["box"][2]) / 2, (a["box"][1] + a["box"][3]) / 2)
                cb = ((b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2)
                speed = math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / gap
                if speed > 1.5 * a["h"]:
                    continue                   # faster than a run: likely a swap
                genuine.append((a, b))
                break                          # one pair per start sample
    return genuine, impostor


def _mean_vec(vecs):
    vecs = [v for v in vecs if v is not None]
    if not vecs or any(v.shape != vecs[0].shape for v in vecs):
        return None
    m = np.mean([v / max(np.linalg.norm(v), 1e-9) for v in vecs], axis=0)
    n = float(np.linalg.norm(m))
    return (m / n).astype(np.float32) if n > 1e-9 else None


def tracklets(samples, k, stride=1):
    """Average each run of k consecutive sightings of a track into one vector.

    A single crop carries a single pose, a single occlusion and a single blur.
    Averaging over half a second of the same person cancels some of that, and
    it is how the live system could decide: on a short run of sightings rather
    than one frame.
    """
    by_track = defaultdict(list)
    for s in samples:
        by_track[(s["clip"], s["tid"])].append(s)
    out = []
    for (clip, tid), seq in by_track.items():
        seq.sort(key=lambda s: s["t"])
        span = (k - 1) * stride + 1
        for i in range(0, len(seq) - span + 1, span):
            win = seq[i:i + span:stride]
            mid = win[len(win) // 2]
            out.append({
                "clip": clip, "tid": tid, "t0": win[0]["t"], "t1": win[-1]["t"],
                "t": mid["t"], "box": mid["box"], "h": float(np.median([w["h"] for w in win])),
                "frames": {w["frame"]: w["box"] for w in win},
                "plain": _mean_vec([w["plain"] for w in win]),
                "wb": _mean_vec([w["wb"] for w in win]),
                "reid": _mean_vec([w["reid"] for w in win]),
            })
    return out


def tracklet_pairs(tls, gap_lo):
    genuine, impostor = [], []
    by_track = defaultdict(list)
    for t in tls:
        by_track[(t["clip"], t["tid"])].append(t)
    for seq in by_track.values():
        seq.sort(key=lambda t: t["t"])
        for a, b in zip(seq, seq[1:]):
            gap = b["t"] - a["t"]
            if gap < gap_lo:
                continue
            if not 0.75 <= b["h"] / max(a["h"], 1.0) <= 1.33:
                continue
            genuine.append((a, b))
    by_clip = defaultdict(list)
    for t in tls:
        by_clip[t["clip"]].append(t)
    for group in by_clip.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if a["tid"] == b["tid"]:
                    continue
                shared = set(a["frames"]) & set(b["frames"])
                if not shared:
                    continue             # not on screen together: could be one person
                f = next(iter(shared))
                if iou(a["frames"][f], b["frames"][f]) > 0.3:
                    continue
                impostor.append((a, b))
    return genuine, impostor


def scores(prs, key):
    out = []
    for a, b in prs:
        va, vb = a[key], b[key]
        if va is None or vb is None or va.shape != vb.shape:
            continue
        out.append(idm.Backend.similarity(va, vb))
    return np.asarray(out, np.float32)


def per_person(g_pairs, g_sc, i_pairs, i_sc, thr):
    """The operational question: who gets flagged at least once while visible?

    Pairwise rates count every comparison, but a live system raises one alert
    per stranger per suppression window, and the same stranger is compared
    many times. What matters is the share of distinct strangers who cross the
    threshold at least once — and the share of the real person's appearances
    in which they are caught at least once.
    """
    stranger_max = defaultdict(float)
    for (a, b), s in zip(i_pairs, i_sc):
        if s is None:
            continue
        key = (a["clip"], min(a["tid"], b["tid"]), max(a["tid"], b["tid"]))
        stranger_max[key] = max(stranger_max[key], s)
    person_max = defaultdict(lambda: -1e9)
    for (a, _b), s in zip(g_pairs, g_sc):
        if s is None:
            continue
        key = (a["clip"], a["tid"])
        person_max[key] = max(person_max[key], s)
    if not stranger_max or not person_max:
        return None
    flagged = float(np.mean([v >= thr for v in stranger_max.values()]))
    caught = float(np.mean([v >= thr for v in person_max.values()]))
    return flagged, caught, len(stranger_max), len(person_max)


def report(name, g, imp, configured, checks_per_sec=None, zscore=False,
           people=None):
    """Print one method's results. Returns the threshold that held false
    accepts to 1% (or None)."""
    print(f"\n=== {name} ===")
    if len(g) < 10 or len(imp) < 10:
        print(f"  too few pairs (genuine {len(g)}, impostor {len(imp)})")
        return None

    def d(label, a):
        print(f"  {label:9s} n={len(a):5d}  p5 {np.percentile(a, 5):.3f}  "
              f"median {np.median(a):.3f}  p95 {np.percentile(a, 95):.3f}  "
              f"p99 {np.percentile(a, 99):.3f}  max {a.max():.3f}")
    d("genuine", g)
    d("strangers", imp)
    sep = (np.mean(g) - np.mean(imp)) / math.sqrt(0.5 * (np.var(g) + np.var(imp)) + 1e-12)
    print(f"  separation d' = {sep:.2f}   (above ~3 separates well; under ~1.5 barely)")

    if not zscore:
        print(f"\n  {'threshold':>9s}  {'false accept':>13s}  {'false reject':>13s}")
        rows = sorted(set([0.80, 0.85, 0.90, 0.93, 0.95, 0.97, configured]))
        for t in rows:
            fa = float((imp >= t).mean())
            fr = float((g < t).mean())
            mark = "  <- configured" if abs(t - configured) < 1e-9 else ""
            print(f"  {t:9.3f}  {fa:12.2%}  {fr:12.2%}{mark}")

    def thr_for(far):
        return float(np.quantile(imp, 1.0 - far)) + 1e-6

    held = {}
    for far in (0.01, 0.001):
        t = thr_for(far)
        held[far] = t
        support = far * len(imp)
        caveat = (f"   (rests on ~{support:.0f} stranger pairs - too few to trust)"
                  if support < 10 else "")
        print(f"  false accepts held to {far:.1%}: threshold {t:.3f}, "
              f"real person missed {float((g < t).mean()):.1%}{caveat}")

    # Equal error rate: where false accepts and false rejects meet.
    lo_t = min(float(np.min(imp)), float(np.min(g)))
    hi_t = max(float(np.max(imp)), float(np.max(g)))
    ts = np.linspace(lo_t, hi_t, 501)
    far_c = np.array([(imp >= t).mean() for t in ts])
    frr_c = np.array([(g < t).mean() for t in ts])
    k = int(np.argmin(np.abs(far_c - frr_c)))
    print(f"  equal error rate ~{(far_c[k] + frr_c[k]) / 2:.1%} at {ts[k]:.3f}")

    if people is not None:
        r = people(held[0.01])
        if r is not None:
            flagged, caught, n_s, n_p = r
            print(f"\n  per person, at the 1% threshold ({held[0.01]:.3f}):")
            print(f"    strangers flagged at least once while visible: "
                  f"{flagged:.1%} of {n_s} stranger pairings")
            print(f"    the real person caught at least once:          "
                  f"{caught:.1%} of {n_p} appearances")

    if checks_per_sec and not zscore:
        fa_conf = float((imp >= configured).mean())
        per_hour = fa_conf * checks_per_sec * 3600
        print(f"\n  at the configured {configured:.2f}, one watchlist entry, "
              f"{checks_per_sec:.0f} single-frame checks/s:")
        print(f"  up to ~{per_hour:.0f} false candidates per hour, before the 30 s "
              f"per-track suppression")
    return held[0.01]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--pose-every", type=int, default=6)
    ap.add_argument("--gap", default="0.5,2.0", help="genuine pair time gap, seconds")
    ap.add_argument("--reid", action="store_true",
                    help="also measure ReID (slow on a CPU-only install)")
    ap.add_argument("--rate", type=float, default=6.0, help="live checks per second")
    ap.add_argument("--tracklet", type=int, default=0,
                    help="also score averages over this many consecutive sightings")
    ap.add_argument("--stride", type=int, default=1,
                    help="take every Nth sighting into a tracklet (spacing in samples)")
    ap.add_argument("--write-calibration", default="",
                    help="write the 1%%-false-accept tracklet thresholds to this "
                         "JSON file (e.g. DATA/identity_calibration.json)")
    ap.add_argument("--cache", default="",
                    help="pickle of collected crops; reused if it exists")
    a = ap.parse_args()
    lo, hi = (float(x) for x in a.gap.split(","))

    t0 = time.time()
    if a.cache and Path(a.cache).exists():
        import pickle
        with open(a.cache, "rb") as f:
            cached = pickle.load(f)
        samples, heights, iods = cached[:3]
        # The clips the crops came from, not whatever was typed this time.
        a.videos = cached[3] if len(cached) > 3 else a.videos
        probes = cached[4] if len(cached) > 4 else {}
        print(f"loaded {len(samples)} crops from {a.cache}")
    else:
        print("collecting person crops ...")
        samples, heights, iods, probes = collect(a.videos, a.every, a.reid, a.pose_every)
        if a.cache:
            import pickle
            with open(a.cache, "wb") as f:
                pickle.dump((samples, heights, iods, list(a.videos), probes), f)
    genuine, impostor = pairs(samples, lo, hi)
    print(f"\n{len(samples)} crops, {len(genuine)} genuine pairs, "
          f"{len(impostor)} impostor pairs  ({time.time() - t0:.0f}s)")

    H = np.asarray(heights, np.float32)
    print("\nwhat this camera supports:")
    print(f"  person height  median {np.median(H):.0f} px   "
          f">= 48 px (clothing) {np.mean(H >= 48):.0%}   "
          f">= 96 px (ReID) {np.mean(H >= 96):.0%}   >= 128 px {np.mean(H >= 128):.0%}")
    if iods:
        I = np.asarray(iods, np.float32)
        print(f"  eye distance   median {np.median(I):.1f} px   p90 "
              f"{np.percentile(I, 90):.1f} px   (face identification needs "
              f"{idm.Capability.FACE_MIN_IOD:.0f})")
    else:
        print("  eye distance   no eyes resolved by the pose model at all")

    thr = idm.IdentityEngine.THRESHOLDS

    def sim_of(key):
        def f(x, y):
            va, vb = x[key], y[key]
            if va is None or vb is None or va.shape != vb.shape:
                return None
            return idm.Backend.similarity(va, vb)
        return f

    def run(label, gp, ip, fn, configured, rate=None, zscore=False):
        gs = [fn(x, y) for x, y in gp]
        is_ = [fn(x, y) for x, y in ip]
        g = np.asarray([s for s in gs if s is not None], np.float32)
        i = np.asarray([s for s in is_ if s is not None], np.float32)
        return report(label, g, i, configured, rate, zscore,
                      people=lambda t: per_person(gp, gs, ip, is_, t))

    run("clothing (plain)", genuine, impostor, sim_of("plain"), thr["clothing"], a.rate)
    run("clothing (white-balanced)", genuine, impostor, sim_of("wb"), thr["clothing"], a.rate)
    if a.reid:
        run("ReID", genuine, impostor, sim_of("reid"), thr["reid"], a.rate)

    if a.tracklet > 1:
        tls = tracklets(samples, a.tracklet, a.stride)
        tg, ti = tracklet_pairs(tls, lo)
        print(f"\n\n##### decisions over {a.tracklet} sightings, "
              f"{a.stride * a.every} frames apart "
              f"({len(tls)} tracklets, {len(tg)} genuine, {len(ti)} impostor pairs)")
        calib = {}
        calib["clothing"] = run(f"clothing (plain), {a.tracklet}-sighting tracklets",
                                tg, ti, sim_of("plain"), thr["clothing"])
        calib["clothing_wb"] = run(f"clothing (white-balanced), {a.tracklet}-sighting tracklets",
                                   tg, ti, sim_of("wb"), thr["clothing"])
        stats = {}
        if a.reid:
            calib["reid"] = run(f"ReID, {a.tracklet}-sighting tracklets",
                                tg, ti, sim_of("reid"), thr["reid"])
            for key in ("wb", "reid", "plain"):
                s = np.asarray([v for v in (sim_of(key)(x, y) for x, y in ti)
                                if v is not None], np.float32)
                stats[key] = (float(s.mean()), float(s.std() + 1e-9))
            print(f"\n  fusion normalisers (stranger mean, sd): "
                  f"wb {stats['wb'][0]:.4f} {stats['wb'][1]:.4f}   "
                  f"reid {stats['reid'][0]:.4f} {stats['reid'][1]:.4f}")

            def fuse_fn(x, y):
                zs = []
                for key in ("wb", "reid"):
                    v = sim_of(key)(x, y)
                    if v is None:
                        return None
                    zs.append((v - stats[key][0]) / stats[key][1])
                return sum(zs) / 2.0
            print("  (fused scores are in z-units, not similarities)")
            calib["fused"] = run(
                f"ReID + white-balanced clothing fused, {a.tracklet}-sighting tracklets",
                tg, ti, fuse_fn, 0.0, zscore=True)

        if a.write_calibration:
            if a.tracklet != idm.IdentityEngine.TRACKLET_SIGHTINGS or a.stride != 1:
                print(f"\nNOT writing calibration: the live system decides on "
                      f"{idm.IdentityEngine.TRACKLET_SIGHTINGS} sightings taken "
                      f"{a.every} frames apart; measure with --tracklet "
                      f"{idm.IdentityEngine.TRACKLET_SIGHTINGS} --stride 1 so the "
                      f"thresholds describe the decisions they will gate.")
                return 1
            import json
            from datetime import datetime
            doc = {
                "source": (f"tools/measure_real_pairs.py on {len(a.videos)} clip(s), "
                           f"{len(samples)} crops, {len(ti)} stranger tracklet pairs, "
                           f"false accepts held to 1% per decision, "
                           f"{datetime.now():%Y-%m-%d}"),
                "clips": [str(v) for v in a.videos],
                "thresholds": {k: round(v, 4) for k, v in calib.items() if v is not None},
                "fusion_norm": ({"clothing_wb": [round(stats["wb"][0], 4),
                                                 round(stats["wb"][1], 4)],
                                 "reid": [round(stats["reid"][0], 4),
                                          round(stats["reid"][1], 4)],
                                 "clothing": [round(stats["plain"][0], 4),
                                              round(stats["plain"][1], 4)]}
                                if stats else {}),
                # The engine refuses this file if the methods have changed since.
                "probes": {k: [round(float(x), 6) for x in v] for k, v in probes.items()},
            }
            if not probes:
                print("\nnote: the cached crops predate embedding fingerprints, so this "
                      "file cannot be checked against later versions of the methods")
            Path(a.write_calibration).parent.mkdir(parents=True, exist_ok=True)
            Path(a.write_calibration).write_text(json.dumps(doc, indent=2),
                                                 encoding="utf-8")
            print(f"\ncalibration written -> {a.write_calibration}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
