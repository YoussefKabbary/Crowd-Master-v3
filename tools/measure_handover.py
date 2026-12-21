"""Measure the hand-over between cameras on ChokePoint, end to end.

Two cameras of a site, played one after the other the way recordings are:

  camera A  every labelled person who walks through is flagged once, about a
            second after they come into view (as a behaviour flag would be);
  camera B  a different camera, filmed in another session, looks for them.

Everything in between is the real code: the detector and tracker the app uses
at the rate it runs them, the identity engine's body and clothing numbers,
handover.py writing and reading the shared folder. Where B puts somebody
forward, the operator is played by the ground truth (ChokePoint labels every
person's eyes): yes if it is the person flagged at A, no if not. A "no" puts
the next best forward, as it does on screen.

    venv\\Scripts\\python.exe -I tools\\measure_handover.py
    venv\\Scripts\\python.exe -I tools\\measure_handover.py --scale 0.25

--scale shrinks the frames before the hand-over looks at them, to the sizes
people are at a ceiling camera's (detection runs at full size, as it would on
a large frame with small people in it). Several scales can be given.

ChokePoint (Wong et al., 2011, CC BY-NC 4.0) is not in this repository; put it
in ../crowd-master-v3-footage/chokepoint (frames and groundtruth/*.xml) or say
where with --footage.
"""

from __future__ import annotations

import argparse
import collections
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2                                                # noqa: E402
import numpy as np                                        # noqa: E402

PAIRS = ("P1E_S1_C1:P1E_S2_C2", "P1E_S1_C2:P1E_S2_C3", "P1E_S1_C3:P1E_S2_C1")
FPS = 30.0
STEP = 4                    # 7.5 frames a second examined, the rate the app runs at
FLAG_AFTER = 8              # frames in view before the flag (about a second)
T0 = 1_800_000_000.0        # site time of camera A's first frame


def labels(footage: Path, seq: str):
    """frame -> [(person, eye x, eye y)] from the ground truth."""
    out = collections.defaultdict(list)
    for fr in ET.parse(footage / "groundtruth" / f"{seq}.xml").getroot().iter("frame"):
        for p in fr.iter("person"):
            le, re_ = p.find("leftEye"), p.find("rightEye")
            if le is not None and re_ is not None:
                out[int(fr.get("number"))].append(
                    (p.get("id"), (float(le.get("x")) + float(re_.get("x"))) / 2,
                     (float(le.get("y")) + float(re_.get("y"))) / 2))
    return out


def detect(det, footage: Path, seq: str):
    """Boxes and track ids of every examined frame, and who each track is."""
    lab = labels(footage, seq)
    tr = getattr(getattr(det, "predictor", None), "trackers", None)
    if tr:
        for t in tr:
            t.reset()
    frames, who, last = [], collections.defaultdict(collections.Counter), None
    for f in sorted((footage / seq).glob("*.jpg")):
        n = int(f.stem)
        if n % STEP:
            continue
        im = cv2.imread(str(f))
        tr = getattr(getattr(det, "predictor", None), "trackers", None)
        if tr and last is not None and hasattr(tr[0], "frames"):
            tr[0].frames, tr[0].fps = max(1, n - last), FPS
        last = n
        r = det.track(im, classes=[0], persist=True, verbose=False, conf=0.25, iou=0.45,
                      imgsz=640, tracker=str(ROOT / "trackers" / "bytetrack-gaps.yaml"))[0]
        if r.boxes is None or r.boxes.id is None:
            frames.append((f, n, np.zeros((0, 4), np.float32), np.zeros(0, int)))
            continue
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        ids = r.boxes.id.int().cpu().numpy()
        for b, tid in zip(boxes, ids):
            for pid, ex, ey in lab.get(n, []):     # labelled eyes in the top third of the box
                if b[0] < ex < b[2] and b[1] < ey < b[1] + 0.35 * (b[3] - b[1]):
                    who[int(tid)][pid] += 1
        frames.append((f, n, boxes, ids))
    names = {t: c.most_common(1)[0][0] for t, c in who.items()}
    return frames, names


def play(ho_mod, eng, site: str, name: str, start: float, frames, scale: float,
         on_frame=None, on_suggest=None):
    """One camera: feed its frames to a HandOver. Returns it and the cost per frame."""
    ho = ho_mod.HandOver(site, name, engine=eng, live=False, start=start, threaded=False,
                         on_suggest=on_suggest)
    cost = []
    for f, n, boxes, ids in frames:
        im = cv2.imread(str(f))
        if scale != 1.0:
            im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            boxes = boxes * scale
        t0 = time.perf_counter()
        ho.update(im, boxes, ids, n / FPS)
        cost.append((time.perf_counter() - t0) * 1000)
        ho.board.turn()
        if on_frame is not None:
            on_frame(ho, n, ids)
    ho.board.turn()                               # what the last frame said, written
    return ho, cost


def measure(eng, ho_mod, fa, names_a, fb, names_b, a_seq: str, b_seq: str, scale: float):
    site = tempfile.mkdtemp(prefix="handover_")
    try:
        # Camera A: flag each labelled person once, a second into view.
        seen = collections.Counter()
        flagged = {}                              # person -> case
        heights = []

        def flag_a(ho, n, ids):
            for tid in ids:
                tid = int(tid)
                seen[tid] += 1
                pid = names_a.get(tid)
                if pid and pid not in flagged and seen[tid] >= FLAG_AFTER:
                    cid = ho.flag("running", track=tid, evidence="measure_handover")
                    if cid:
                        flagged[pid] = cid
        a, _ = play(ho_mod, eng, site, "A", T0, fa, scale, flag_a)
        a.stop()
        for _, _, boxes, _ in fa:
            heights += [float(b[3] - b[1]) * scale for b in boxes]

        # Camera B, later: whoever it puts forward is answered from the labels,
        # a frame later, as an operator would answer the card.
        start_b = T0 + fa[-1][1] / FPS + 20.0
        asked, log = [], []

        def answer(ho, n, ids):
            while asked:
                case, sg = asked.pop(0)
                tid = int(sg.person[1:]) if sg.person.startswith("t") else -1
                truth = next((p for p, c in flagged.items() if c == case.id), None)
                same = names_b.get(tid) is not None and names_b.get(tid) == truth
                log.append((case.id, truth, names_b.get(tid), same, n / FPS))
                ho.decide(case.id, sg.id, same, operator="measure_handover")

        b, cost = play(ho_mod, eng, site, "B", start_b, fb, scale, answer,
                       on_suggest=lambda case, sg: asked.append((case, sg)))
        b.stop()
    finally:
        shutil.rmtree(site, ignore_errors=True)

    first_b = {}
    for _, n, _, ids in fb:
        for tid in ids:
            p = names_b.get(int(tid))
            if p and p not in first_b:
                first_b[p] = n / FPS
    cases = {p: c for p, c in flagged.items() if p in first_b}
    right = {truth for _, truth, _, same, _ in log if same}
    wrong = sum(1 for *_, same, _ in log if not same)
    late = [t - first_b[truth] for _, truth, _, same, t in log if same and truth in first_b]
    return {"pair": f"{a_seq} -> {b_seq}", "scale": scale,
            "people_a": len(set(names_a.values())), "flagged": len(flagged),
            "also_at_b": len(cases), "right": len(right & set(cases)), "wrong": wrong,
            "late_s": float(np.median(late)) if late else float("nan"),
            "height_px": float(np.median(heights)) if heights else 0.0,
            "cost_ms": float(np.mean(cost)), "cost_p95": float(np.percentile(cost, 95))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--footage", default=str(ROOT.parent / "crowd-master-v3-footage" / "chokepoint"))
    ap.add_argument("--pairs", nargs="*", default=list(PAIRS), help="A:B sequence pairs")
    ap.add_argument("--scale", type=float, nargs="+", default=[1.0])
    a = ap.parse_args()

    import gap_tracker                                    # noqa: F401  (registers the tracker)
    import handover as ho_mod
    import identity as idm
    from ultralytics import YOLO
    footage = Path(a.footage)
    det = YOLO(str(ROOT / "yolov8s.pt"))
    eng = idm.IdentityEngine(tempfile.mkdtemp(prefix="measure_eng_"), enable_face=False,
                             enable_gait=False)
    if "reid" not in eng.backends:
        print("The body network is not available: this would measure clothes alone.")
    rows = []
    for pair in a.pairs:
        a_seq, b_seq = pair.split(":")
        fa, names_a = detect(det, footage, a_seq)
        fb, names_b = detect(det, footage, b_seq)
        for scale in a.scale:
            t0 = time.time()
            r = measure(eng, ho_mod, fa, names_a, fb, names_b, a_seq, b_seq, scale)
            rows.append(r)
            print(f"{r['pair']} at x{r['scale']}: {r['flagged']} flagged, {r['also_at_b']} of them "
                  f"at B; right person put forward for {r['right']} ({100 * r['right'] / max(1, r['also_at_b']):.0f}%), "
                  f"{r['wrong']} wrong ({r['wrong'] / max(1, r['also_at_b']):.2f} a case); median "
                  f"{r['late_s']:.1f} s after they came into view; people {r['height_px']:.0f} px "
                  f"high; B's hand-over cost {r['cost_ms']:.1f} ms a frame (95th: {r['cost_p95']:.1f}) "
                  f"[{time.time() - t0:.0f} s]", flush=True)
    for scale in a.scale:
        sel = [r for r in rows if r["scale"] == scale]
        n = sum(r["also_at_b"] for r in sel)
        print(f"\nAll at x{scale} (people about {np.median([r['height_px'] for r in sel]):.0f} px "
              f"high): right person put forward for {sum(r['right'] for r in sel)} of {n} "
              f"({100 * sum(r['right'] for r in sel) / max(1, n):.0f}%), "
              f"{sum(r['wrong'] for r in sel) / max(1, n):.2f} wrong suggestions a case.")


if __name__ == "__main__":
    main()
