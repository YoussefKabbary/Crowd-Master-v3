# -*- coding: utf-8 -*-
"""Measure what the identity and behaviour layers can do, scene by scene.

    python tools/measure_scenes.py clip1.mp4 clip2.webm ... [--out scenes.md]

Every number v3's documentation quoted until now came from 33 seconds of one
640x360 promenade. This runs the same measurements over any set of clips, one
pass per clip, and prints a table per scene so the question "does this hold on
another camera?" has an answer instead of an assumption:

  camera      people per frame, person height, eye distance (face capability)
  tracker     how long a tracker id survives, which bounds bursts, stitching
              and loitering
  matching    separation (d') of clothing, white-balanced clothing, ReID and
              ReID+clothing, per crop and per half-second burst; how the same
              person's score decays with time apart; how often the shipped
              thresholds would flag strangers here
  search      where the real person ranks among everyone else in the clip
  behaviour   running / fall / loitering flags raised on the footage, with the
              measurement behind each, and a contact sheet to judge them by eye

Ground truth needs no labelling, as in measure_real_pairs.py: two people in the
same frame are different people (impostors); the same tracker id seconds later
is almost always the same person (genuine). Tracker id swaps contaminate the
genuine side, so decay and miss rates are pessimistic; false-accept figures use
impostor pairs only and are clean.

Sightings are taken about every 1/12 s whatever the clip's frame rate, so a
six-sighting burst always spans about half a second. Clips run at 10 to 60 fps,
and a fixed frame step would make the same burst 0.2 s long on one and 1.2 s on
another.

Dense scenes are sampled: a fixed share of tracker ids is followed (chosen by id,
so a followed person stays followed), keeping about --max-people per frame.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import behaviour as bh                                       # noqa: E402
import identity as idm                                       # noqa: E402

KEYS = ("clothing", "clothing_wb", "reid")
GAPS = ((0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 10.0))


# ══════════════════════════════════════════════════════════════
#  collection: one pass over a clip
# ══════════════════════════════════════════════════════════════
def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _followed(tid: int, pct: int) -> bool:
    return (tid * 2654435761) % 100 < pct


def collect(path, eng, cloth, reid, max_people, pose_every_sec=0.5,
            limit_sec=0.0, behaviour_only=False):
    from ultralytics import YOLO
    det = YOLO(str(ROOT / "yolov8s.pt"))
    pose = YOLO(str(ROOT / "yolov8s-pose.pt"))
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(3)), int(cap.get(4))
    step = idm.burst_frame_step(fps)                # ~12 sightings a second
    pose_step = max(1, int(round(fps * pose_every_sec)))
    mon = bh.BehaviourMonitor(enabled=["running", "fall", "loitering"])
    samples, heights, iods, per_frame, life = [], [], [], [], {}
    events = []
    pct, warm = 100, []
    idx = -1
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        t = idx / fps
        if limit_sec and t > limit_sec:
            break
        r = det.track(frame, classes=[0], persist=True, verbose=False,
                      tracker="bytetrack.yaml", conf=0.25, iou=0.45)[0]
        if r.boxes is None or r.boxes.id is None or len(r.boxes) == 0:
            mon.update(np.zeros((0, 4)), np.array([], int), frame_id=idx, at=t, frame=frame)
            continue
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        ids = r.boxes.id.cpu().numpy().astype(int)
        per_frame.append(len(ids))
        for tid in ids:
            a, _ = life.get(int(tid), (t, t))
            life[int(tid)] = (a, t)
        for ev in mon.update(boxes, ids, frame_id=idx, at=t, frame=frame):
            events.append(ev)

        # decide the follow share once the scene's density is known
        if len(warm) < 10:
            warm.append(len(ids))
            if len(warm) == 10:
                pct = int(min(100, max(5, 100 * max_people / max(np.mean(warm), 1))))
        if idx % step:
            continue
        if behaviour_only:
            heights.extend(float(b[3] - b[1]) for b in boxes)
            continue

        posed = None
        if idx % pose_step == 0:
            pr = pose(frame, conf=0.15, verbose=False)[0]
            if pr.keypoints is not None and pr.keypoints.xy is not None and len(pr.keypoints.xy):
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
            if h < idm.Capability.CLOTH_MIN_H or not _followed(int(tid), pct):
                continue
            s = {"frame": idx, "t": t, "tid": int(tid), "box": box, "h": h,
                 "clothing": cloth.embed(frame, box),
                 "clothing_wb": cloth.embed_balanced(frame, box),
                 "reid": (reid.embed(frame, box)
                          if reid is not None and h >= idm.Capability.REID_MIN_H else None)}
            samples.append(s)
    cap.release()
    lifetimes = [b - a + 1.0 / fps for a, b in life.values()]
    return {
        "camera_moving": mon.frames_camera_moving / max(mon.frames_seen, 1),
        "path": str(path), "fps": fps, "size": (W, H), "frames": idx + 1,
        "seconds": (idx + 1) / fps, "step": step, "follow_pct": pct,
        "samples": samples, "heights": heights, "iods": iods,
        "per_frame": per_frame, "lifetimes": lifetimes, "events": events,
        "collect_sec": time.time() - t0,
    }


# ══════════════════════════════════════════════════════════════
#  analysis
# ══════════════════════════════════════════════════════════════
def _unit_mean(vecs):
    return idm._mean_unit(vecs)


def tracklets(samples, k=6):
    """Bursts of k consecutive sightings of one track (one sampling step apart)."""
    by = defaultdict(list)
    for s in samples:
        by[s["tid"]].append(s)
    out = []
    for tid, seq in by.items():
        seq.sort(key=lambda s: s["t"])
        for i in range(0, len(seq) - k + 1, k):
            win = seq[i:i + k]
            mid = win[len(win) // 2]
            out.append({"tid": tid, "t": mid["t"], "h": float(np.median([w["h"] for w in win])),
                        "box": mid["box"], "frames": {w["frame"]: w["box"] for w in win},
                        **{key: _unit_mean([w[key] for w in win]) for key in KEYS}})
    return out


def _sim(a, b):
    if a is None or b is None or a.shape != b.shape:
        return None
    return idm.Backend.similarity(a, b)


def _dprime(g, i):
    if len(g) < 10 or len(i) < 10:
        return None
    return float((np.mean(g) - np.mean(i)) / math.sqrt(0.5 * (np.var(g) + np.var(i)) + 1e-12))


def frame_pairs(samples, max_imp=200000, seed=0):
    by_frame, by_track = defaultdict(list), defaultdict(list)
    for s in samples:
        by_frame[s["frame"]].append(s)
        by_track[s["tid"]].append(s)
    imp = []
    for grp in by_frame.values():
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                if _iou(grp[i]["box"], grp[j]["box"]) <= 0.3:
                    imp.append((grp[i], grp[j]))
    if len(imp) > max_imp:
        rng = np.random.default_rng(seed)
        imp = [imp[k] for k in rng.choice(len(imp), max_imp, replace=False)]
    gen = []
    for seq in by_track.values():
        seq.sort(key=lambda s: s["t"])
        for i, a in enumerate(seq):
            for b in seq[i + 1:]:
                gap = b["t"] - a["t"]
                if gap < 0.5:
                    continue
                if gap > 2.0:
                    break
                if 0.75 <= b["h"] / max(a["h"], 1) <= 1.33:
                    gen.append((a, b))
                break
    return gen, imp


def tracklet_pairs(tls):
    by_track = defaultdict(list)
    for t in tls:
        by_track[t["tid"]].append(t)
    gen = []
    for seq in by_track.values():
        seq.sort(key=lambda t: t["t"])
        for i, a in enumerate(seq):
            for b in seq[i + 1:]:
                if 0.75 <= b["h"] / max(a["h"], 1) <= 1.33:
                    gen.append((a, b, b["t"] - a["t"]))
    # Impostors: bursts of different tracks on screen together. Sweep in time
    # order so each burst is only compared with bursts that overlap it — the
    # all-pairs version is quadratic in a dense scene.
    order = sorted(tls, key=lambda t: min(t["frames"]))
    span = [(min(t["frames"]), max(t["frames"])) for t in order]
    imp = []
    for i, a in enumerate(order):
        end_a = span[i][1]
        for j in range(i + 1, len(order)):
            if span[j][0] > end_a:
                break
            b = order[j]
            if a["tid"] == b["tid"]:
                continue
            shared = a["frames"].keys() & b["frames"].keys()
            if not shared:
                continue
            f = next(iter(shared))
            if _iou(a["frames"][f], b["frames"][f]) <= 0.3:
                imp.append((a, b))
    return gen, imp


def analyse(c, eng):
    out = {"scene": Path(c["path"]).name, "size": c["size"], "seconds": round(c["seconds"], 1),
           "fps": round(c["fps"], 2), "follow_pct": c["follow_pct"]}
    pf = np.asarray(c["per_frame"] or [0])
    H = np.asarray(c["heights"] or [0], np.float32)
    out["people_per_frame"] = {"median": float(np.median(pf)), "max": int(pf.max())}
    out["height"] = {"median": float(np.median(H)), "ge48": float(np.mean(H >= 48)),
                     "ge96": float(np.mean(H >= 96)), "ge128": float(np.mean(H >= 128))}
    if c["iods"]:
        I = np.asarray(c["iods"], np.float32)
        out["eye_px"] = {"median": float(np.median(I)), "p90": float(np.percentile(I, 90)),
                         "max": float(I.max()), "face_capable": float(np.mean(I >= 90)),
                         "n": len(I)}
    else:
        out["eye_px"] = None
    L = np.asarray(c["lifetimes"] or [0], np.float32)
    out["track_life"] = {"median": float(np.median(L)), "p90": float(np.percentile(L, 90)),
                         "max": float(L.max()), "n": len(L),
                         "ge60": float(np.mean(L >= 60))}

    # ── per crop ──
    gp, ip = frame_pairs(c["samples"])
    out["frame_dprime"] = {}
    for key in KEYS:
        g = [v for v in (_sim(a[key], b[key]) for a, b in gp) if v is not None]
        i = [v for v in (_sim(a[key], b[key]) for a, b in ip) if v is not None]
        out["frame_dprime"][key] = _dprime(np.asarray(g), np.asarray(i))
    out["pairs"] = {"frame_genuine": len(gp), "frame_impostor": len(ip)}

    # ── per burst ──
    tls = tracklets(c["samples"])
    tg, ti = tracklet_pairs(tls)
    short = [(a, b) for a, b, gap in tg if 0.5 <= gap <= 2.0]
    out["pairs"].update({"tracklets": len(tls), "burst_genuine": len(short),
                         "burst_impostor": len(ti)})
    out["burst_dprime"], imp_stats, imp_scores = {}, {}, {}
    T = eng.tracklet_thresholds
    for key in KEYS:
        g = np.asarray([v for v in (_sim(a[key], b[key]) for a, b in short) if v is not None])
        i = np.asarray([v for v in (_sim(a[key], b[key]) for a, b in ti) if v is not None])
        out["burst_dprime"][key] = _dprime(g, i)
        if len(i) >= 10:
            imp_stats[key] = (float(i.mean()), float(i.std() + 1e-9))
            imp_scores[key] = i

    def fused(a, b, norm):
        z = []
        for key in ("clothing_wb", "reid"):
            v = _sim(a[key], b[key])
            if v is None:
                return None
            z.append((v - norm[key][0]) / norm[key][1])
        return sum(z) / 2.0

    if "clothing_wb" in imp_stats and "reid" in imp_stats:
        g = np.asarray([v for v in (fused(a, b, imp_stats) for a, b in short) if v is not None])
        i = np.asarray([v for v in (fused(a, b, imp_stats) for a, b in ti) if v is not None])
        out["burst_dprime"]["fused"] = _dprime(g, i)
    else:
        out["burst_dprime"]["fused"] = None

    # ── do the shipped thresholds transfer? false accepts per burst decision ──
    out["shipped_threshold_fa"] = {}
    for key, tkey in (("clothing", "clothing"), ("clothing_wb", "clothing_wb"), ("reid", "reid")):
        if key in imp_scores:
            out["shipped_threshold_fa"][key] = float(np.mean(imp_scores[key] >= T[tkey]))
    if "clothing_wb" in imp_stats and "reid" in imp_stats:
        shipped = {"clothing_wb": eng.fusion_norm["clothing_wb"], "reid": eng.fusion_norm["reid"]}
        i = np.asarray([v for v in (fused(a, b, shipped) for a, b in ti) if v is not None])
        if len(i):
            out["shipped_threshold_fa"]["fused"] = float(np.mean(i >= T["fused"]))

    # ── decay: same person, shipped threshold, by time apart ──
    out["decay"] = {}
    for key, tkey in (("reid", "reid"), ("clothing_wb", "clothing_wb")):
        row = {}
        for lo, hi in GAPS:
            v = np.asarray([s for s in (_sim(a[key], b[key]) for a, b, gap in tg
                                        if lo <= gap < hi) if s is not None])
            row[f"{lo:g}-{hi:g}"] = (None if len(v) < 5 else
                                     {"over": float(np.mean(v >= T[tkey])), "n": len(v),
                                      "median": float(np.median(v))})
        out["decay"][key] = row

    # ── search: rank of the same person among every other track ──
    out["search"] = search(tls, tg, imp_stats)

    # ── behaviour ──
    kinds = defaultdict(int)
    for ev in c["events"]:
        kinds[ev.kind] += 1
    out["behaviour"] = {"counts": dict(kinds), "per_hour": {k: v * 3600 / c["seconds"]
                                                            for k, v in kinds.items()},
                        "camera_moving": c.get("camera_moving"),
                        "events": [{"kind": e.kind, "frame": e.frame_id, "track": e.track_id,
                                    "evidence": e.evidence,
                                    "box": [float(v) for v in e.box]} for e in c["events"]]}
    out["path"] = c["path"]
    return out


def search(tls, tg, imp_stats):
    """Rank the real person's later burst among the best burst of every other track."""
    use_fused = "clothing_wb" in imp_stats and "reid" in imp_stats
    key = "fused" if use_fused else "clothing_wb"
    n = len(tls)
    if n < 10:
        return None

    def matrix(k):
        V = np.zeros((n, 0))
        vecs = [t[k] for t in tls]
        dim = next((v.shape[0] for v in vecs if v is not None), None)
        if dim is None:
            return None, None
        V = np.zeros((n, dim), np.float32)
        ok = np.zeros(n, bool)
        for i, v in enumerate(vecs):
            if v is not None and v.shape[0] == dim:
                V[i] = v / max(np.linalg.norm(v), 1e-9)
                ok[i] = True
        return (V @ V.T) * 0.5 + 0.5, ok

    if use_fused:
        Sw, okw = matrix("clothing_wb")
        Sr, okr = matrix("reid")
        S = ((Sw - imp_stats["clothing_wb"][0]) / imp_stats["clothing_wb"][1]
             + (Sr - imp_stats["reid"][0]) / imp_stats["reid"][1]) / 2.0
        ok = okw & okr
    else:
        S, ok = matrix("clothing_wb")
        if S is None:
            return None
    index = {id(t): i for i, t in enumerate(tls)}
    by_track = defaultdict(list)
    for i, t in enumerate(tls):
        if ok[i]:
            by_track[t["tid"]].append(i)
    res = {"method": key}
    for lo, hi in GAPS:
        ranks, gal = [], []
        seen = set()
        for a, b, gap in tg:
            if not lo <= gap < hi or a["tid"] in seen:
                continue
            qa, qb = index[id(a)], index[id(b)]
            if not (ok[qa] and ok[qb]):
                continue
            seen.add(a["tid"])
            target = S[qa, qb]
            others = [S[qa, idxs].max() for tid, idxs in by_track.items() if tid != a["tid"]]
            if len(others) < 5:
                continue
            ranks.append(1 + int(np.sum(np.asarray(others) > target)))
            gal.append(len(others) + 1)
        if ranks:
            r = np.asarray(ranks)
            g = float(np.median(gal))
            res[f"{lo:g}-{hi:g}"] = {"n": len(r), "gallery": g,
                                     "top5": float(np.mean(r <= 5)), "top10": float(np.mean(r <= 10)),
                                     "chance5": min(1.0, 5 / g), "chance10": min(1.0, 10 / g)}
        else:
            res[f"{lo:g}-{hi:g}"] = None
    return res


# ══════════════════════════════════════════════════════════════
#  report
# ══════════════════════════════════════════════════════════════
def _f(v, fmt="{:.2f}", none="—"):
    return none if v is None else fmt.format(v)


def _pct(v):
    return _f(v, "{:.0%}")


def markdown(results):
    L = ["# Scenes", "", f"generated {time.strftime('%Y-%m-%d %H:%M')} by tools/measure_scenes.py", ""]
    L += ["## Camera and tracker", "",
          "| scene | size | s | people/frame (med/max) | height med | ≥96 px | eyes med / p90 px | face-capable | id life med / p90 / max s |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        e = r["eye_px"]
        L.append(f"| {r['scene'][:34]} | {r['size'][0]}×{r['size'][1]} | {r['seconds']} | "
                 f"{r['people_per_frame']['median']:.0f} / {r['people_per_frame']['max']} | "
                 f"{r['height']['median']:.0f} | {_pct(r['height']['ge96'])} | "
                 f"{_f(e and e['median'], '{:.1f}')} / {_f(e and e['p90'], '{:.1f}')} | "
                 f"{_pct(e and e['face_capable'])} | "
                 f"{r['track_life']['median']:.1f} / {r['track_life']['p90']:.1f} / {r['track_life']['max']:.1f} |")
    L += ["", "## Separation (d') — per crop and per half-second burst", "",
          "| scene | crop: clothing / wb / ReID | burst: clothing / wb / ReID / fused | burst pairs gen / imp |",
          "|---|---|---|---|"]
    for r in results:
        fd, bd = r["frame_dprime"], r["burst_dprime"]
        L.append(f"| {r['scene'][:34]} | {_f(fd['clothing'])} / {_f(fd['clothing_wb'])} / {_f(fd['reid'])} | "
                 f"{_f(bd['clothing'])} / {_f(bd['clothing_wb'])} / {_f(bd['reid'])} / {_f(bd['fused'])} | "
                 f"{r['pairs']['burst_genuine']} / {r['pairs']['burst_impostor']} |")
    L += ["", "## Do the shipped thresholds transfer? Stranger bursts over them", "",
          "Built-in thresholds were set to 1% on the promenade.", "",
          "| scene | clothing | wb | ReID | fused |", "|---|---|---|---|---|"]
    for r in results:
        s = r["shipped_threshold_fa"]
        L.append(f"| {r['scene'][:34]} | {_pct(s.get('clothing'))} | {_pct(s.get('clothing_wb'))} | "
                 f"{_pct(s.get('reid'))} | {_pct(s.get('fused'))} |")
    L += ["", "## Same person still over the shipped threshold, by time apart (ReID / wb)", "",
          "| scene | 0.5–1 s | 1–2 s | 2–4 s | 4–10 s |", "|---|---|---|---|---|"]
    for r in results:
        cells = []
        for g in ("0.5-1", "1-2", "2-4", "4-10"):
            a = r["decay"]["reid"].get(g)
            b = r["decay"]["clothing_wb"].get(g)
            cells.append(f"{_pct(a and a['over'])} / {_pct(b and b['over'])}"
                         f" (n {max((a or {}).get('n', 0), (b or {}).get('n', 0))})")
        L.append(f"| {r['scene'][:34]} | " + " | ".join(cells) + " |")
    L += ["", "## Search — the real person in the top 5 / top 10 (chance in brackets)", "",
          "| scene | method | 0.5–1 s | 1–2 s | 2–4 s | 4–10 s |", "|---|---|---|---|---|---|"]
    for r in results:
        s = r["search"]
        if not s:
            L.append(f"| {r['scene'][:34]} | — | — | — | — | — |")
            continue
        cells = []
        for g in ("0.5-1", "1-2", "2-4", "4-10"):
            c = s.get(g)
            cells.append("—" if not c else
                         f"{_pct(c['top5'])} / {_pct(c['top10'])} ({_pct(c['chance5'])} / {_pct(c['chance10'])}), n {c['n']}")
        L.append(f"| {r['scene'][:34]} | {s['method']} | " + " | ".join(cells) + " |")
    L += ["", "## Behaviour flags raised (nothing staged happened in any clip)", "",
          "| scene | running | fall | loitering | ids living ≥ 60 s | view moving (flags paused) |",
          "|---|---|---|---|---|---|"]
    for r in results:
        c = r["behaviour"]["counts"]
        L.append(f"| {r['scene'][:34]} | {c.get('running', 0)} | {c.get('fall', 0)} | "
                 f"{c.get('loitering', 0)} | {_pct(r['track_life']['ge60'])} | "
                 f"{_pct(r['behaviour'].get('camera_moving'))} |")
    total = sum(r["seconds"] for r in results)
    flags = sum(sum(r["behaviour"]["counts"].values()) for r in results)
    L += ["", f"Footage: {total:.0f} s across {len(results)} clips; {flags} flags in total."]
    return "\n".join(L)


def contact_sheet(results, out_path, limit=48):
    """Every behaviour flag as the person at that moment, from saved results."""
    tiles = []
    for r in results:
        evs = r["behaviour"]["events"]
        if not evs:
            continue
        cap = cv2.VideoCapture(r["path"])
        for ev in evs[:12]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, ev["frame"])
            ok, img = cap.read()
            if not ok:
                continue
            x1, y1, x2, y2 = [int(v) for v in ev["box"]]
            h, w = img.shape[:2]
            pad = int(0.5 * (y2 - y1))
            X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
            crop = img[Y1:Y2, X1:X2].copy()
            cv2.rectangle(crop, (x1 - X1, y1 - Y1), (x2 - X1, y2 - Y1), (0, 165, 255), 2)
            crop = cv2.resize(crop, (180, 220))
            bar = np.zeros((40, 180, 3), np.uint8)
            cv2.putText(bar, f"{ev['kind']} {Path(r['path']).stem[:12]} f{ev['frame']}", (3, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            cv2.putText(bar, ev["evidence"][:32], (3, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                        (190, 190, 190), 1)
            tiles.append(np.vstack([bar, crop]))
            if len(tiles) >= limit:
                break
        cap.release()
    if not tiles:
        return 0
    drawn, cols = len(tiles), 6
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack([np.pad(t, ((3, 3), (3, 3), (0, 0))) for t in tiles[i:i + cols]])
            for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out_path), np.vstack(rows))
    return drawn


def _save(path, results):
    Path(path).write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")


def main() -> int:
    # The report uses characters (≥, —) a Windows console's code page cannot
    # print; without this the run dies after measuring, before the sheet.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--max-people", type=int, default=30,
                    help="follow about this many people per frame in dense scenes")
    ap.add_argument("--limit-sec", type=float, default=0.0, help="stop each clip after this long")
    ap.add_argument("--no-reid", action="store_true")
    ap.add_argument("--behaviour-only", action="store_true",
                    help="track and run the behaviour monitor only: fast, no matching figures")
    ap.add_argument("--out", default="scenes.md")
    ap.add_argument("--json", default="scenes.json",
                    help="results are appended here clip by clip, so a crash loses one clip")
    ap.add_argument("--report-only", action="store_true",
                    help="measure nothing: rebuild the report from --json")
    ap.add_argument("--flags-sheet", default="")
    a = ap.parse_args()

    results = []
    if Path(a.json).exists():
        results = json.loads(Path(a.json).read_text(encoding="utf-8"))
    done = {r["path"] for r in results}

    if not a.report_only:
        eng = idm.IdentityEngine(str(ROOT / "DATA"), device="cuda", enable_face=False,
                                 enable_reid=False, enable_clothing=False)
        cloth = idm.ClothingBackend()
        reid = None
        if not a.no_reid:
            reid = idm.ReIDBackend(device="cuda", allow_cpu=True)
            if not reid.available:
                print("ReID unavailable — measuring clothing only")
                reid = None
        for v in a.videos:
            if str(v) in done:
                print(f"\n{Path(v).name}: already measured, skipped")
                continue
            print(f"\n{Path(v).name}")
            c = collect(v, eng, cloth, reid, a.max_people, limit_sec=a.limit_sec,
                        behaviour_only=a.behaviour_only)
            print(f"  {c['frames']} frames, {c['seconds']:.1f} s, {len(c['samples'])} sightings "
                  f"(following {c['follow_pct']}% of ids), {len(c['events'])} behaviour flags, "
                  f"{c['collect_sec']:.0f} s to collect")
            r = analyse(c, eng)
            results.append(r)
            _save(a.json, results)                 # one clip at a time
            print("  burst d' clothing/wb/reid/fused: "
                  + " / ".join(_f(r['burst_dprime'][k])
                               for k in ("clothing", "clothing_wb", "reid", "fused")))

    md = markdown(results)
    Path(a.out).write_text(md, encoding="utf-8")
    print("\n" + md)
    if a.flags_sheet:
        n = contact_sheet(results, a.flags_sheet)
        print(f"\n{n} behaviour flags drawn -> {a.flags_sheet}" if n else "\nno behaviour flags to draw")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
