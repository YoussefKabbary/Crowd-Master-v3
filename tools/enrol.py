# -*- coding: utf-8 -*-
"""Add, list and remove people on the watchlist.

    python tools/enrol.py add --id p1 --label "Name" photo1.jpg photo2.jpg
    python tools/enrol.py list
    python tools/enrol.py remove --id p1
    python tools/enrol.py check photo.jpg          # what would this photo support?

What this tool will and will not do
-----------------------------------
It builds embeddings from reference photos and writes them to the watchlist. It
reports, per photo, which methods it could actually extract — and this is the
part worth reading, because a photo that yields nothing is the normal outcome
when the reference is a low-resolution crop.

Two rules are enforced here rather than left to the operator:

  * Clothing and ReID signatures are only taken from a full-body photo. From
    a head-and-shoulders mugshot the histogram would describe skin, hair and
    background, the body embedding a face, and both would then be compared
    with whole people.
  * Face embeddings need the face models placed next to identity.py
    (face_detection_yunet_2023mar.onnx and w600k_r50.onnx, see IDENTITY.md),
    deliberately not bundled. Face identification is the highest-consequence
    part of this system and it should be switched on by a decision, not by a
    default. The face must be at least 30 px between the eyes in the photo.

The reference photo is copied to DATA/watchlist_refs/<id>.jpg so the alert
banner can show the operator the reference beside the live crop. Comparing two
images is the only thing that actually settles a candidate; a number never does.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import identity as idm                                    # noqa: E402

REF_DIR = "watchlist_refs"


def _data_dir(explicit: str = "") -> Path:
    """Where the watchlist is: --data-dir, else the site folder the cameras
    share (CROWD_MASTER_SITE), else CROWD_MASTER_DATA_DIR, else DATA."""
    if explicit:
        return Path(explicit)
    if os.getenv("CROWD_MASTER_SITE", "").strip():
        return Path(os.getenv("CROWD_MASTER_SITE").strip())
    return Path(os.getenv("CROWD_MASTER_DATA_DIR", ROOT / "DATA"))


def _engine(data_dir: Path, backends: bool = True) -> idm.IdentityEngine:
    """Open the watchlist.

    `backends=False` skips loading the embedding models entirely. Listing and
    removing entries only needs the JSON, and loading the ReID network for that
    costs several seconds and prints a wall of unrelated warnings.
    """
    device = os.getenv("CROWD_MASTER_DEVICE", "cpu")
    return idm.IdentityEngine(str(data_dir), device=device,
                              enable_face=backends, enable_reid=backends,
                              enable_clothing=backends, enable_gait=False)


def _load(paths) -> list:
    images, bad = [], []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            bad.append(str(p))
        else:
            images.append((str(p), img))
    for b in bad:
        print(f"  ! could not read {b}")
    return images


def cmd_add(args) -> int:
    data = _data_dir(args.data_dir)
    eng = _engine(data)
    if not eng.backends:
        print("No matching backends are available — nothing could be enrolled.")
        print(f"  {idm.FaceBackend.install_hint()}")
        return 2

    images = _load(args.photos)
    if not images:
        print("No readable photos.")
        return 2

    print(f"backends available: {', '.join(sorted(eng.backends))}")
    for path, img in images:
        h, w = img.shape[:2]
        full_body = h >= 1.5 * w
        print(f"\n{Path(path).name}  {w}x{h}"
              f"  {'full-body' if full_body else 'head-and-shoulders'}")
        if not full_body:
            print("  clothing and ReID skipped — they need a full-body photo")

    counts = eng.enrol(args.id, args.label, [img for _, img in images],
                       note=args.note)
    if not counts:
        print("\nNothing was extracted from these photos. Nothing was enrolled.")
        print("  A face embedding needs a clear, reasonably large face;")
        print("  a ReID embedding needs a full person at least ~96 px tall.")
        return 1

    # Keep the first photo as the reference the operator will be shown.
    ref_dir = data / REF_DIR
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_path = ref_dir / f"{_slug(args.id)}.jpg"
    try:
        shutil.copyfile(images[0][0], ref_path)
    except Exception:
        cv2.imwrite(str(ref_path), images[0][1])

    print(f"\nEnrolled {args.id} ({args.label}):")
    for method, n in sorted(counts.items()):
        print(f"  {method:9s} {n} embedding(s)   "
              f"threshold {eng.THRESHOLDS.get(method, '?')}"
              f"   — {eng.EVIDENCE.get(method, '')}")
    print(f"  reference photo -> {ref_path}")
    if "face" not in counts:
        print("\n  NOTE: no face embedding. On a camera where faces are large "
              "enough,\n  face matching is the only method that identifies "
              "rather than resembles.")
    print("\n  The face threshold is calibrated on public footage, the others on this"
          "\n  project's; none on this camera. Measure the false-accept rate here,"
          "\n  with people who are NOT on the watchlist, before anyone acts on a"
          "\n  candidate.")
    return 0


def cmd_list(args) -> int:
    data = _data_dir(args.data_dir)
    eng = _engine(data, backends=False)
    if not eng.watchlist:
        print("Watchlist is empty.")
        return 0
    print(f"{len(eng.watchlist)} entr{'y' if len(eng.watchlist) == 1 else 'ies'}:")
    for e in eng.watchlist.values():
        methods = ", ".join(f"{m}x{len(v)}" for m, v in sorted(e.embeddings.items()))
        print(f"  {e.person_id:12s} {e.label:24s} added {e.added}  [{methods or 'none'}]")
        if e.note:
            print(f"               note: {e.note}")
    return 0


def cmd_remove(args) -> int:
    data = _data_dir(args.data_dir)
    eng = _engine(data, backends=False)
    if eng.remove(args.id):
        ref = data / REF_DIR / f"{_slug(args.id)}.jpg"
        if ref.exists():
            ref.unlink()
        print(f"Removed {args.id}. The audit log keeps the record of it.")
        return 0
    print(f"No entry with id {args.id}.")
    return 1


def cmd_check(args) -> int:
    """Say what a photo — or a camera at a given size — could support."""
    for path in args.photos:
        img = cv2.imread(str(path))
        if img is None:
            print(f"{path}: unreadable")
            continue
        h, w = img.shape[:2]
        cap = idm.Capability(iod=0.0, height=float(h), track_frames=0)
        print(f"\n{Path(path).name}  {w}x{h}")
        print(f"  person height {h} px")
        print(f"  reid      {'yes' if cap.reid else 'no'}"
              f"   (needs {idm.Capability.REID_MIN_H:.0f} px)")
        print(f"  clothing  {'yes' if cap.clothing else 'no'}"
              f"   (needs {idm.Capability.CLOTH_MIN_H:.0f} px,"
              f" full-body photo only)")
        print(f"  face      measured from the live camera, not from this photo —"
              f" needs {idm.Capability.FACE_MIN_IOD:.0f} px between the eyes")
    return 0


def cmd_add_from_video(args) -> int:
    """Enrol someone from a frame of this camera's own footage.

    Preferred over a photo whenever footage of the person exists: the reference
    shares the camera's optics, and the clothing signature can be stored
    white-balanced — measured to keep the match alive under warm indoor light
    (0.983) where a photo-only reference drops to about 0.55.
    """
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        print(f"cannot open {args.video}")
        return 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        print(f"could not read frame {args.frame}")
        return 2
    h, w = frame.shape[:2]

    if args.box:
        try:
            box = [float(v) for v in args.box.split(",")]
            assert len(box) == 4 and box[2] > box[0] and box[3] > box[1]
        except Exception:
            print("--box must be x1,y1,x2,y2 in pixels of the original frame")
            return 2
    else:
        from ultralytics import YOLO
        res = YOLO(str(ROOT / "yolov8s.pt"))(frame, classes=[0], conf=0.35,
                                             verbose=False)[0]
        found = ([] if res.boxes is None
                 else res.boxes.xyxy.cpu().numpy().tolist())
        if len(found) != 1:
            # Guessing which of several people is the wanted one is exactly the
            # mistake this system exists not to make.
            print(f"frame {args.frame} has {len(found)} people. Pass --box to say "
                  f"which one:")
            for b in found:
                print(f"  --box {int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])}")
            return 1
        box = found[0]

    import numpy as np
    box = np.asarray(box, dtype=np.float32)
    data = _data_dir(args.data_dir)
    eng = _engine(data)

    # Follow the chosen person through the next few frames, the same way the
    # live system samples a burst, so the reference is built like the
    # sightings it will be compared with. Matched by overlap with the previous
    # box; if they are lost, enrol from what was collected.
    burst = _follow(args.video, args.frame, box, eng.TRACKLET_SIGHTINGS)
    if len(burst) < 2:
        burst = [(frame, box)]
    counts = eng.enrol_from_frames(args.id, args.label, burst, note=args.note)
    if not counts:
        print("Nothing could be extracted from that person. Nothing was enrolled.")
        return 1
    print(f"followed the person through {len(burst)} sighting(s), "
          f"{2 * (len(burst) - 1)} frames")

    ref_dir = data / REF_DIR
    ref_dir.mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = [int(v) for v in box]
    ref_path = ref_dir / f"{_slug(args.id)}.jpg"
    cv2.imwrite(str(ref_path), frame[max(0, y1):y2, max(0, x1):x2])

    print(f"Enrolled {args.id} ({args.label}) from frame {args.frame} of "
          f"{Path(args.video).name} ({w}x{h}):")
    for method, n in sorted(counts.items()):
        print(f"  {method:12s} {n} embedding(s)")
    if "clothing_wb" not in counts:
        print("\n  No white-balanced signature: the person fills too much of the "
              "frame\n  to judge the light from. Matching will be sensitive to "
              "lighting changes.")
    print(f"  reference crop -> {ref_path}")
    return 0


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _follow(video, start, box, n, step=None, min_iou=0.3):
    """(frame, box) for the same person at start, start+step, ... up to n times.

    The step defaults to the live system's burst interval at this clip's frame
    rate, so the reference is sampled the way live sightings will be.
    """
    import numpy as np
    from ultralytics import YOLO
    det = YOLO(str(ROOT / "yolov8s.pt"))
    cap = cv2.VideoCapture(str(video))
    if step is None:
        step = idm.burst_frame_step(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    out, prev = [], np.asarray(box, np.float32)
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start + k * step)
        ok, fr = cap.read()
        if not ok:
            break
        if k == 0:
            out.append((fr, prev))
            continue
        res = det(fr, classes=[0], conf=0.3, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            break
        cands = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        best = max(cands, key=lambda b: _iou(b, prev))
        if _iou(best, prev) < min_iou:
            break                       # lost them, or another person stepped in
        out.append((fr, best))
        prev = best
    cap.release()
    return out


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s))[:40]


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Manage the watchlist. Candidates it produces are "
                    "suggestions for a human to confirm, never assertions.")
    ap.add_argument("--data-dir", default="", help="defaults to DATA/")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="enrol a person from reference photos")
    a.add_argument("--id", required=True)
    a.add_argument("--label", required=True)
    a.add_argument("--note", default="")
    a.add_argument("photos", nargs="+")
    a.set_defaults(func=cmd_add)

    v = sub.add_parser("add-from-video",
                       help="enrol a person from a frame of this camera's footage "
                            "(preferred: survives lighting changes)")
    v.add_argument("--id", required=True)
    v.add_argument("--label", required=True)
    v.add_argument("--note", default="")
    v.add_argument("--video", required=True)
    v.add_argument("--frame", type=int, required=True)
    v.add_argument("--box", default="",
                   help="x1,y1,x2,y2 — required when the frame has several people")
    v.set_defaults(func=cmd_add_from_video)

    l = sub.add_parser("list", help="show the watchlist")
    l.set_defaults(func=cmd_list)

    r = sub.add_parser("remove", help="delete an entry")
    r.add_argument("--id", required=True)
    r.set_defaults(func=cmd_remove)

    c = sub.add_parser("check", help="what would this photo support?")
    c.add_argument("photos", nargs="+")
    c.set_defaults(func=cmd_check)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
