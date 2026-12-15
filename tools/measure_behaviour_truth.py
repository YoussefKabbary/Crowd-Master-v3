# -*- coding: utf-8 -*-
"""Do the behaviour flags catch what they describe? Measured on labelled footage.

    python tools/measure_behaviour_truth.py --caviar DIR --urfd DIR --avenue DIR [--out report.md]
        [--cache DIR] [--run-speed 2.0] [--rate R [--live [--no-predict]]] [--tracker YAML]

tools/measure_behaviour.py can only count false alarms: nothing happens in
ordinary footage. This runs the same monitor, with the same detector and
tracker as the app, over two public datasets in which the events are labelled:

  CAVIAR, first set (INRIA lobby, 384x288, 25 fps). Every person in every
    frame is labelled walking / running / active / inactive, by hand, with a
    box. Some clips contain people fighting and running off, or falling down.
    http://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/  — the .mpg and the
    <name>.gt.xml beside it (saved as <Sequence>.gt.xml).
  UR Fall Detection (side camera, 30 fps): 30 clips with one fall each, 40
    clips of ordinary activity — sitting down, crouching, picking something
    up, lying down on a bed or a sofa. http://fenix.ur.edu.pl/~mkepski/ds/uf.html
    The cam0 .mp4 holds the depth image and the colour image side by side;
    only the colour half (320x240) is used.
  CUHK Avenue (campus avenue, fixed camera, 640x360, 25 fps): 21 test clips
    whose abnormal events are boxed frame by frame — people running, throwing
    things, walking the wrong way, pushing a bike.
    https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html
    The boxes say only "abnormal". Which events are people running was
    decided by looking at each one; that list is avenue_labels.json beside the
    videos (event id -> kind), and the events themselves, with fragments of
    one event joined, are avenue_merged.json. The 16 training clips hold
    ordinary walking only (a few outliers, per the authors) and count as
    footage where a flag is a false alarm unless checked otherwise.

For each flag it reports how many of the labelled events were caught, how
long after the event began, and how many flags fired on something else.

With --cache the detector's tracks are kept, one file per clip, and later runs
replay them: the frames are still read, for the monitor's camera-motion check,
but nothing is detected again, so trying another --run-speed (the running
flag's threshold, in body heights per second) costs minutes, not the GPU.
tools/measure_gait.py reads the same files.

--rate R replays those tracks examining only R frames a second, as the live
app does; the tracker still saw every frame. --live runs the tracker itself on
only those frames, as the live app does, telling it of the frames between
(gap_tracker.py); --no-predict leaves that out, as the app did
before. Their tracks are cached apart from the every-frame ones. --tracker
picks another ultralytics tracker; one that takes the time between frames
(ultralytics-tracker) is given the real time.

Ground truth taken from the labels:
  running   a CAVIAR person labelled "running" for at least RUN_MIN_SEC, or
            an Avenue event judged to be someone running; the event counts as
            caught when a running flag fires on a box that overlaps theirs
            while they are running (± 1 s)
  fall      a UR fall clip, or a CAVIAR person in a "drop down" scene (one
            who falls, slumps or lies down on the floor), from the frame their
            labels turn from moving to inactive until they move again;
            caught when a fall flag fires on them
  loitering a CAVIAR person whose labelled position stays within 1.5 body
            heights for the loitering limit
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import behaviour as bh                                       # noqa: E402
from gap_tracker import predict_skipped  # noqa: E402  (and registers bytetrack-gaps)

RUN_MIN_SEC = 0.6          # the flag's own hold time: shorter cannot be caught
MATCH_SLACK_SEC = 1.0
FLAGS = ["running", "fall", "loitering"]


@dataclass
class TruthEvent:
    kind: str
    clip: str
    obj: str
    f0: int
    f1: int
    boxes: Dict[int, np.ndarray] = field(default_factory=dict)   # frame -> xyxy
    height: float = 0.0
    fps: float = 25.0
    caught_at: Optional[int] = None
    visible: bool = True       # could the flag fire at all (size, time on the floor)


# ── ground truth ─────────────────────────────────────────────────────────────
def caviar_truth(xml_path: Path, fps: float, loiter_sec: float) -> List[TruthEvent]:
    """Running, falling and loitering events from CAVIAR's hand labels."""
    root = ET.parse(xml_path).getroot()
    tracks: Dict[str, List[Tuple[int, np.ndarray, str, str]]] = {}
    for fr in root.iter("frame"):
        f = int(fr.get("number"))
        for ob in fr.iter("object"):
            b = ob.find("box")
            mv = ob.find(".//movement")
            cx = ob.find(".//context")
            st = ob.find(".//situation")
            if b is None:
                continue
            xc, yc = float(b.get("xc")), float(b.get("yc"))
            w, h = float(b.get("w")), float(b.get("h"))
            box = np.array([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], np.float32)
            tracks.setdefault(ob.get("id"), []).append(
                (f, box, (mv.text or "").strip() if mv is not None else "",
                 ((cx.text or "").strip() if cx is not None else "")
                 + "|" + ((st.text or "").strip() if st is not None else "")))
    clip = xml_path.name.replace(".gt.xml", "")
    out: List[TruthEvent] = []
    for oid, seq in tracks.items():
        seq.sort(key=lambda r: r[0])
        # running: runs of frames labelled "running", gaps of up to 5 frames bridged
        run: List[Tuple[int, np.ndarray]] = []
        for f, box, mv, _ in seq + [(10 ** 9, None, "", "")]:
            if mv == "running" and (not run or f - run[-1][0] <= 5):
                run.append((f, box))
                continue
            if run and (run[-1][0] - run[0][0] + 1) / fps >= RUN_MIN_SEC:
                ev = TruthEvent("running", clip, oid, run[0][0], run[-1][0],
                                {g: b for g, b in run})
                ev.height = float(np.median([b[3] - b[1] for _, b in run]))
                ev.visible = ev.height >= bh.BehaviourMonitor.SPEED_MIN_HEIGHT_PX
                out.append(ev)
            run = [(f, box)] if mv == "running" else []
        # falls: in a "drop down" track, the person stops moving (on the floor)
        if any(r[3].startswith("drop down|") for r in seq):
            onset, stand_h = None, 0.0
            for k, (_, box, _, ctx) in enumerate(seq):
                situation = ctx.split("|", 1)[1]
                if onset is None:
                    if situation == "inactive" and k > 0:
                        onset = k
                    elif situation == "moving":
                        stand_h = float(box[3] - box[1])
                elif situation == "moving":
                    break
            if onset is not None:
                last = k if seq[k][3].split("|", 1)[1] != "moving" else k - 1
                down = [(r[0], r[1]) for r in seq[onset:last + 1]]
                ev = TruthEvent("fall", clip, oid, down[0][0], down[-1][0],
                                {g: b for g, b in down})
                ev.height = stand_h
                # The rule needs an upright box first. Seen from above, as in
                # this lobby, a standing person's labelled box is not upright.
                before = [b for g, b, _, _ in seq[:onset] if seq[onset][0] - g <= 2 * fps]
                aspect = float(np.median([(b[3] - b[1]) / max(b[2] - b[0], 1.0) for b in before])) \
                    if before else 0.0
                ev.visible = aspect >= bh.BehaviourMonitor.FALL_UPRIGHT_ASPECT
                ev.obj = f"{oid} (standing h/w {aspect:.1f})"
                out.append(ev)
        # loitering: stays within 1.5 body heights for the limit
        for i, (f0, b0, _, _) in enumerate(seq):
            c0 = ((b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2)
            h0 = max(b0[3] - b0[1], 1.0)
            j = i
            while j + 1 < len(seq):
                b = seq[j + 1][1]
                c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                if np.hypot(c[0] - c0[0], c[1] - c0[1]) > 1.5 * h0:
                    break
                j += 1
            if (seq[j][0] - f0 + 1) / fps >= loiter_sec:
                ev = TruthEvent("loitering", clip, oid, f0, seq[j][0],
                                {r[0]: r[1] for r in seq[i:j + 1]})
                ev.height = float(h0)
                out.append(ev)
                break
    return out


# ── running the monitor ──────────────────────────────────────────────────────
def run_clip(path: Path, loiter_sec: float, right_half: bool = False, cache: str = "",
             rate: float = 0.0, live: bool = False, predict: bool = True,
             tracker: str = "bytetrack.yaml"):
    live = bool(live and rate)
    tag = f"-live{rate:g}{'' if predict else '-nopredict'}" if live else ""
    if Path(tracker).stem != "bytetrack":
        tag += "-" + Path(tracker).stem
    cached = (Path(cache) / f"{path.parent.name}-{path.stem}{'-right' if right_half else ''}{tag}.tracks.npz"
              if cache else None)
    replay = None
    if cached is not None and cached.exists():
        d = np.load(cached)
        replay = defaultdict(list)
        for f, tid, box in zip(d["frame"], d["tid"], d["box"]):
            replay[int(f)].append((box, int(tid)))
    else:
        from ultralytics import YOLO
        det = YOLO(str(ROOT / "yolov8s.pt"))
        # A tracker that models time (ultralytics-tracker) reads it from the
        # source's frame rate, which a single image does not have: 1/30 s.
        det.add_callback("on_predict_start",
                         lambda p: setattr(p.dataset, "fps", 1.0 / det.frame_dt))
    kept_f, kept_t, kept_b = [], [], []
    mon = bh.BehaviourMonitor(enabled=FLAGS)
    mon.LOITER_SEC = loiter_sec
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not 5 <= fps <= 120:
        fps = 25.0
    events, idx = [], -1
    heights = []
    tracked_at = None                     # the last frame the tracker saw (--live)
    if replay is None:
        det.frame_dt = 1.0 / fps
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        # --rate: examine only as many frames a second as the live app manages.
        # Without --live the tracks still come from every frame, so ids are as
        # stable as at full rate: that isolates what the rules see. With it,
        # the tracker sees only the frames examined, as in the app.
        examine = not rate or idx == 0 or int(idx * rate / fps) != int((idx - 1) * rate / fps)
        if not examine and (replay is not None or live):
            continue
        if right_half:
            frame = np.ascontiguousarray(frame[:, frame.shape[1] // 2:])
        if replay is not None:
            rows = replay.get(idx, [])
            boxes = np.asarray([b for b, _ in rows], np.float32).reshape(-1, 4)
            ids = np.asarray([t for _, t in rows], int)
        else:
            trackers = getattr(getattr(det, "predictor", None), "trackers", None)
            if live and predict and trackers and tracked_at is not None:
                if hasattr(trackers[0], "frames"):       # gap_tracker: told, it does the rest
                    trackers[0].frames, trackers[0].fps = idx - tracked_at, fps
                else:
                    predict_skipped(trackers[0], idx - tracked_at - 1)
            det.frame_dt = (idx - tracked_at if live and predict and tracked_at is not None else 1) / fps
            tracked_at = idx
            r = det.track(frame, classes=[0], persist=True, verbose=False,
                          tracker=tracker, conf=0.25, iou=0.45)[0]
            if r.boxes is None or r.boxes.id is None:
                boxes, ids = np.zeros((0, 4), np.float32), np.zeros(0, int)
            else:
                boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                ids = r.boxes.id.cpu().numpy().astype(int)
            kept_f += [idx] * len(ids)
            kept_t += list(ids)
            kept_b += list(boxes)
            if not examine:
                continue                  # tracked on every frame, examined at the rate
        heights += list(boxes[:, 3] - boxes[:, 1])
        events += mon.update(boxes, ids, frame_id=idx, at=idx / fps, frame=frame)
    cap.release()
    if cached is not None and replay is None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cached, frame=np.asarray(kept_f, np.int32), tid=np.asarray(kept_t, np.int32),
                            box=np.asarray(kept_b, np.float32).reshape(-1, 4), fps=np.float32(fps))
    return events, fps, idx + 1, mon.stats(), heights


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _covers(a, b) -> bool:
    """Avenue's boxes mark the abnormal region, often wider than the person
    (a thrown bag, a swinging arm): accept a person box mostly inside it."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return small > 0 and inter / small >= 0.5


def match(flags, truth: List[TruthEvent], fps: float) -> List:
    """Mark truth events caught; return the flags that matched nothing."""
    slack = int(round(MATCH_SLACK_SEC * fps))
    false = []
    for ev in flags:
        hit = None
        for t in truth:
            if t.kind != ev.kind or not (t.f0 - slack <= ev.frame_id <= t.f1 + slack):
                continue
            near = [b for g, b in t.boxes.items() if abs(g - ev.frame_id) <= slack]
            if t.kind == "fall" and t.clip.startswith(("fall-", "adl-")):
                near = [ev.box]                       # UR: one person, clip-level truth
            if any(_iou(ev.box, b) >= 0.2 or (t.clip.startswith("avenue") and _covers(ev.box, b))
                   for b in near):
                hit = t
                break
        if hit is None:
            false.append(ev)
        elif hit.caught_at is None:
            hit.caught_at = ev.frame_id
    return false


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caviar", default="")
    ap.add_argument("--urfd", default="")
    ap.add_argument("--avenue", default="")
    ap.add_argument("--loiter-sec", type=float, default=bh.BehaviourMonitor.LOITER_SEC)
    ap.add_argument("--out", default="")
    ap.add_argument("--cache", default="", help="keep the tracks here and replay them on later runs")
    ap.add_argument("--rate", type=float, default=0.0,
                    help="replaying: examine only this many frames a second, as the live app does")
    ap.add_argument("--live", action="store_true",
                    help="with --rate: run the tracker on those frames only, as the live app does")
    ap.add_argument("--no-predict", action="store_true",
                    help="with --live: do not tell the tracker of the frames skipped (the app before)")
    ap.add_argument("--tracker", default="bytetrack.yaml",
                    help="ultralytics tracker config (name or path)")
    ap.add_argument("--run-speed", type=float, default=bh.BehaviourMonitor.RUN_HEIGHTS_PER_SEC,
                    help="the running flag's threshold, body heights per second")
    a = ap.parse_args()
    bh.BehaviourMonitor.RUN_HEIGHTS_PER_SEC = a.run_speed

    lines: List[str] = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    truth_all: List[TruthEvent] = []
    false_all: List = []
    seconds = {"caviar": 0.0, "urfd_fall": 0.0, "urfd_adl": 0.0, "avenue": 0.0}
    t_start = time.perf_counter()

    if a.caviar:
        for mpg in sorted(Path(a.caviar).glob("*.mpg")):
            xml = mpg.with_name(mpg.stem + ".gt.xml")
            flags, fps, n, st, hts = run_clip(mpg, a.loiter_sec, cache=a.cache, rate=a.rate,
                                               live=a.live, predict=not a.no_predict,
                                               tracker=a.tracker)
            truth = caviar_truth(xml, fps, a.loiter_sec) if xml.exists() else []
            for t in truth:
                t.fps = fps
            false = match(flags, truth, fps)
            truth_all += truth
            false_all += [(mpg.stem, f) for f in false]
            seconds["caviar"] += n / fps
            say(f"  {mpg.stem:22s} {n / fps:5.1f} s  people median {np.median(hts) if hts else 0:4.0f} px"
                f"  truth {', '.join(f'{t.kind}:{t.obj}' for t in truth) or '-':30s}"
                f"  flags {len(flags)} ({len(false)} unmatched)  view moving "
                f"{st.get('frames_camera_moving', 0)}/{st.get('frames_seen', 0)}")

    if a.urfd:
        import csv
        urfd_lying: Dict[str, int] = {}
        for row in csv.reader(open(Path(a.urfd) / "urfall-cam0-falls.csv")):
            if len(row) > 2 and row[2].strip() == "1":
                urfd_lying[row[0]] = urfd_lying.get(row[0], 0) + 1
        for mp4 in sorted(Path(a.urfd).glob("*-cam0.mp4")):
            flags, fps, n, st, hts = run_clip(mp4, a.loiter_sec, right_half=True, cache=a.cache, rate=a.rate,
                                               live=a.live, predict=not a.no_predict,
                                               tracker=a.tracker)
            name = mp4.stem
            truth = []
            if name.startswith("fall-"):
                t = TruthEvent("fall", name, "person", 0, n - 1, fps=fps)
                # The clips stop soon after the fall: the flag needs the
                # person on the floor for FALL_HOLD_SEC before the footage ends.
                lying = urfd_lying.get(name.replace("-cam0", ""), 0) / fps
                t.visible = lying >= bh.BehaviourMonitor.FALL_HOLD_SEC
                t.obj = f"on the floor {lying:.1f} s"
                truth = [t]
                seconds["urfd_fall"] += n / fps
            else:
                seconds["urfd_adl"] += n / fps
            falls = [f for f in flags if f.kind == "fall"]
            false = match(falls, truth, fps) + [f for f in flags if f.kind != "fall"]
            truth_all += truth
            false_all += [(name, f) for f in false]
            say(f"  {name:22s} {n / fps:5.1f} s  people median {np.median(hts) if hts else 0:4.0f} px"
                f"  fall flags {len(falls)}  other flags {len(flags) - len(falls)}")

    if a.avenue:
        import json
        A = Path(a.avenue)
        events = json.load(open(A / "avenue_merged.json"))
        kinds = json.load(open(A / "avenue_labels.json"))
        clips = ([(p, "test") for p in sorted((A / "testing_videos").glob("*.avi"))]
                 + [(p, "train") for p in sorted((A / "training_videos").glob("*.avi"))])
        for avi, part in clips:
            flags, fps, n, st, hts = run_clip(avi, a.loiter_sec, cache=a.cache, rate=a.rate,
                                               live=a.live, predict=not a.no_predict,
                                               tracker=a.tracker)
            name = f"avenue-{part}-{avi.stem}"
            truth, maybe = [], []
            if part == "test":
                byid = {e["id"]: e for e in events if e["video"] == int(avi.stem)}
                for i, e in byid.items():           # "same:N": a fragment of event N
                    k = kinds.get(str(i), "")
                    if k.startswith("same:") and int(k[5:]) in byid:
                        byid[int(k[5:])]["boxes"] += e["boxes"]
                for i, e in byid.items():
                    k = kinds.get(str(i), "")
                    if k not in ("running", "unclear"):
                        continue
                    fs = sorted(f for f, _ in e["boxes"])
                    t = TruthEvent("running", name, f"#{i}", fs[0], fs[-1],
                                   {f: np.asarray(b, np.float32) for f, b in e["boxes"]}, fps=fps)
                    t.height = float(np.median([b[3] - b[1] for _, b in e["boxes"]]))
                    # too short to judge, or not clearly running: a flag on it
                    # is neither a catch nor a false alarm
                    if k == "unclear" or (fs[-1] - fs[0] + 1) / fps < RUN_MIN_SEC:
                        maybe.append(t)
                    else:
                        t.visible = t.height >= bh.BehaviourMonitor.SPEED_MIN_HEIGHT_PX
                        truth.append(t)
            false = match(match(flags, truth, fps), maybe, fps)
            truth_all += truth
            false_all += [(name, f) for f in false]
            seconds["avenue"] += n / fps
            say(f"  {name:22s} {n / fps:5.1f} s  people median {np.median(hts) if hts else 0:4.0f} px"
                f"  running events {len(truth)}  flags {len(flags)} ({len(false)} unmatched)  view moving "
                f"{st.get('frames_camera_moving', 0)}/{st.get('frames_seen', 0)}")

    say()
    say(f"## Behaviour flags against labelled events  ({time.perf_counter() - t_start:.0f} s to run)")
    say()
    say(f"Running threshold {a.run_speed:g} body heights/s, loitering after {a.loiter_sec:g} s.")
    say()
    say("| flag | labelled events | caught | caught, of those it can see | median delay | "
        "flags on something else |")
    say("|---|---|---|---|---|---|")
    total_sec = sum(seconds.values())
    for kind in FLAGS:
        ts = [t for t in truth_all if t.kind == kind]
        seen = [t for t in ts if t.visible]
        caught = [t for t in ts if t.caught_at is not None]
        caught_seen = [t for t in seen if t.caught_at is not None]
        delays = [(t.caught_at - t.f0) / t.fps for t in caught]
        nf = sum(1 for _, f in false_all if f.kind == kind)
        say(f"| {kind} | {len(ts)} | {len(caught)} | {len(caught_seen)} of {len(seen)} | "
            f"{np.median(delays):.1f} s | {nf} in {total_sec / 60:.1f} min |"
            if ts else f"| {kind} | 0 | — | — | — | {nf} in {total_sec / 60:.1f} min |")
    say()
    say("Missed events:")
    for t in truth_all:
        if t.caught_at is None:
            say(f"  {t.clip} {t.kind} object {t.obj} frames {t.f0}-{t.f1} height {t.height:.0f} px")
    say()
    say("Flags that matched no labelled event:")
    for clip, f in false_all:
        say(f"  {clip} frame {f.frame_id} {f.kind} track {f.track_id}  {f.evidence}")
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
