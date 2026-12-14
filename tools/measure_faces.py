# -*- coding: utf-8 -*-
"""How well does face matching work, and from how many pixels between the eyes?

    python tools/measure_faces.py --chokepoint DIR [--gallery P1E_S1_C1]
                                  [--probe P1E_S2_C2,P1E_S2_C1,P1E_S2_C3]
                                  [--out report.md]

Measured on ChokePoint (NICTA; CC BY-NC 4.0; zenodo.org/records/815657):
people walk through a portal towards a camera above a door, so every person
is seen from far (a few pixels between the eyes) to near. Every frame is
labelled with who is in it and where their eyes are. Two recordings of the
same 25 people, made one after the other, are compared: each person is
enrolled from the gallery recording, and every labelled face in the probe
recordings is matched against everyone enrolled. Of the three cameras over
the door, the dataset names one per recording as the most frontal (S1_C1,
S2_C2); the other two see faces from further to the side, as CCTV usually
does.

It runs the same code the app runs — identity.FaceBackend: YuNet finds the
face and its landmarks in the head region of the person's box, the face is
aligned, ArcFace embeds it — and reports, by inter-ocular distance (IOD):

  found       how often the detector finds the labelled face at all
  rank-1      how often the most similar enrolled person is the right one
  TAR @ FAR   how often the right person scores above a threshold that lets
              through a given share of wrong people (impostor comparisons)

The thresholds are chosen on the impostor scores and reported on the app's
similarity scale (cosine mapped to 0..1, as identity.Backend.similarity).
"""

from __future__ import annotations

import argparse
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import identity as idn                                       # noqa: E402

BINS = [(0, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 1e9)]
ENROL_FRAMES = 5          # per person: the gallery frames with the most detail


def labels(xml_path: Path) -> List[Tuple[str, str, np.ndarray]]:
    """(frame, person, eyes[2x2]) for every labelled face."""
    out = []
    for fr in ET.parse(xml_path).getroot().iter("frame"):
        for p in fr.iter("person"):
            le, re = p.find("leftEye"), p.find("rightEye")
            if le is None or re is None:
                continue
            eyes = np.array([[float(le.get("x")), float(le.get("y"))],
                             [float(re.get("x")), float(re.get("y"))]], np.float32)
            out.append((fr.get("number"), p.get("id"), eyes))
    return out


def body_box(eyes: np.ndarray) -> np.ndarray:
    """A plausible person box around labelled eyes: the app searches the top
    of the person's box for the face, so give it the box a detector would."""
    iod = float(np.linalg.norm(eyes[1] - eyes[0]))
    cx, ey = float(eyes[:, 0].mean()), float(eyes[:, 1].mean())
    return np.array([cx - 4 * iod, ey - 2.2 * iod, cx + 4 * iod, ey + 25 * iod], np.float32)


def embed_all(face: idn.FaceBackend, seq_dir: Path, items) -> List[dict]:
    """Detect, check it is the labelled face, align and embed every item."""
    rows, by_frame = [], defaultdict(list)
    for frame_no, pid, eyes in items:
        by_frame[frame_no].append((pid, eyes))
    t_det = t_emb = 0.0
    n_emb = 0
    for frame_no in sorted(by_frame):
        img = cv2.imread(str(seq_dir / f"{frame_no}.jpg"))
        if img is None:
            continue
        for pid, eyes in by_frame[frame_no]:
            iod = float(np.linalg.norm(eyes[1] - eyes[0]))
            t0 = time.perf_counter()
            found = face.detect(img, body_box(eyes))
            t_det += time.perf_counter() - t0
            row = {"frame": frame_no, "pid": pid, "iod": iod, "emb": None}
            if found is not None:
                pts, _ = found
                # it must be this person's face: detected eyes on the labelled ones
                det_eyes = pts[:2]
                err = min(np.linalg.norm(det_eyes - eyes, axis=1).max(),
                          np.linalg.norm(det_eyes[::-1] - eyes, axis=1).max())
                if err <= 0.5 * max(iod, 4.0):
                    t0 = time.perf_counter()
                    row["emb"] = face.embed_aligned([idn.align_face(img, pts)])[0]
                    t_emb += time.perf_counter() - t0
                    n_emb += 1
            rows.append(row)
    n = max(len(rows), 1)
    print(f"  {seq_dir.name}: {len(rows)} labelled faces, found {sum(r['emb'] is not None for r in rows)}"
          f"  ({1000 * t_det / n:.1f} ms detect, {1000 * t_emb / max(n_emb, 1):.1f} ms embed per face)")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chokepoint", required=True)
    ap.add_argument("--gallery", default="P1E_S1_C1")
    ap.add_argument("--probe", default="P1E_S2_C2,P1E_S2_C1,P1E_S2_C3")
    ap.add_argument("--out", default="")
    ap.add_argument("--save", default="", help="write the scores to this .npz")
    a = ap.parse_args()

    root = Path(a.chokepoint)
    face = idn.FaceBackend(device="cuda")
    if not face.available:
        print("face models missing —", idn.FaceBackend.install_hint())
        return 1
    print(f"face backend: {face.how}")

    gal = embed_all(face, root / a.gallery, labels(root / "groundtruth" / f"{a.gallery}.xml"))
    prb = []
    for seq in a.probe.split(","):
        rows = embed_all(face, root / seq, labels(root / "groundtruth" / f"{seq}.xml"))
        for r in rows:
            r["seq"] = seq
        prb += rows

    refs: Dict[str, np.ndarray] = {}
    for pid in sorted({r["pid"] for r in gal}):
        mine = sorted((r for r in gal if r["pid"] == pid and r["emb"] is not None),
                      key=lambda r: -r["iod"])[:ENROL_FRAMES]
        if mine:
            refs[pid] = np.stack([r["emb"] for r in mine])
    ids = sorted(refs)

    def sim(e: np.ndarray, pid: str) -> float:          # app scale, best reference
        return float(np.max(refs[pid] @ e) * 0.5 + 0.5)

    genuine, impostor = [], []
    for r in prb:
        r["gen"], r["imp"], r["rank1"] = None, [], False
        if r["emb"] is None or r["pid"] not in refs:
            continue
        scores = {pid: sim(r["emb"], pid) for pid in ids}
        r["gen"] = scores[r["pid"]]
        r["imp"] = [s for pid, s in scores.items() if pid != r["pid"]]
        r["rank1"] = max(scores, key=scores.get) == r["pid"]
        genuine.append(r["gen"])
        impostor += r["imp"]
    G, I = np.asarray(genuine), np.asarray(impostor)

    lines: List[str] = []

    def say(s=""):
        print(s)
        lines.append(s)

    say()
    say(f"## Face matching on ChokePoint: enrolled from {a.gallery}, probed with {a.probe}")
    say()
    say(f"{len(ids)} people enrolled ({ENROL_FRAMES} gallery frames each, the closest). "
        f"{len(prb)} labelled probe faces; {len(G)} genuine and {len(I)} impostor comparisons. "
        f"Backend: {face.how}.")
    thr = {}
    for far in (0.01, 0.001):
        thr[far] = float(np.quantile(I, 1 - far)) if len(I) else 1.0
    say()
    say(f"Thresholds from the impostor scores: FAR 1% at {thr[0.01]:.3f}, "
        f"FAR 0.1% at {thr[0.001]:.3f} (the app's current face threshold: "
        f"{idn.IdentityEngine.THRESHOLDS['face']:.2f}, which lets through "
        f"{np.mean(I >= idn.IdentityEngine.THRESHOLDS['face']):.1%} of impostor comparisons).")
    app_thr = idn.IdentityEngine.THRESHOLDS["face"]

    def table(rows_all, title):
        say()
        say(f"**{title}**")
        say()
        say("| IOD (px) | labelled faces | found | rank-1 | TAR @ FAR 1% | TAR @ FAR 0.1% "
            "| TAR @ app threshold | lowest genuine | highest impostor | d′ |")
        say("|---|---|---|---|---|---|---|---|---|---|")
        for lo, hi in BINS:
            rows = [r for r in rows_all if lo <= r["iod"] < hi]
            if not rows:
                continue
            got = [r for r in rows if r.get("gen") is not None]
            g = np.asarray([r["gen"] for r in got])
            im = np.asarray([s for r in got for s in r["imp"]])
            dprime = ((g.mean() - im.mean()) / np.sqrt(0.5 * (g.var() + im.var()))
                      if len(g) > 1 and len(im) > 1 else float("nan"))
            name = f"{lo:.0f}–{hi:.0f}" if hi < 1e8 else f"{lo:.0f}+"
            say(f"| {name} | {len(rows)} | {len(got) / len(rows):.0%} | "
                f"{np.mean([r['rank1'] for r in got]) if got else 0:.0%} | "
                f"{np.mean(g >= thr[0.01]) if len(g) else 0:.0%} | "
                f"{np.mean(g >= thr[0.001]) if len(g) else 0:.0%} | "
                f"{np.mean(g >= app_thr) if len(g) else 0:.0%} | "
                f"{g.min() if len(g) else float('nan'):.3f} | "
                f"{im.max() if len(im) else float('nan'):.3f} | {dprime:.2f} |")

    for seq in a.probe.split(","):
        table([r for r in prb if r["seq"] == seq], f"Probe {seq}")
    table(prb, "All probes together")
    iods = np.asarray([r["iod"] for r in prb])
    say()
    say(f"Probe IOD: median {np.median(iods):.0f} px, largest {iods.max():.0f} px. "
        f"Gallery faces enrolled at IOD {np.median([r['iod'] for r in gal if r['emb'] is not None]):.0f} px median.")
    if a.save:
        ok = [r for r in prb if r.get("gen") is not None]
        np.savez(a.save, iod=np.asarray([r["iod"] for r in ok]),
                 seq=np.asarray([r["seq"] for r in ok]),
                 gen=np.asarray([r["gen"] for r in ok]),
                 imp=np.asarray([r["imp"] for r in ok]))
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
