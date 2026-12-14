"""What the identity layer must do, and — more importantly — must not do.

Run:  venv\\Scripts\\python.exe tests\\test_identity.py

Four things are checked here. The first three are correctness. The fourth is the
one that matters operationally, and it is the one the HANDOFF calls for by name:
the false-accept rate against people who are *not* on the watchlist. A matcher
that flags everybody is worse than no matcher at all, because it produces
confident-looking output about strangers.

Real pixels are used throughout — people cropped out of the ultralytics sample
image — rather than synthetic blobs. Colour histograms on synthetic blobs prove
nothing about colour histograms on people.
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ASSETS = ROOT / "venv/Lib/site-packages/ultralytics/assets"
if not ASSETS.exists():                 # v3 runs against the v2 virtualenv
    ASSETS = ROOT.parent / "crowd-master-v2/venv/Lib/site-packages/ultralytics/assets"
if not ASSETS.exists():
    import ultralytics
    ASSETS = Path(ultralytics.__file__).parent / "assets"

import identity as idm                                       # noqa: E402
import journey as jry                                        # noqa: E402

FAILURES = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))
    if not ok:
        FAILURES.append(name)


# ══════════════════════════════════════════════════════════════
def test_capability_gate() -> None:
    """The gate must refuse face matching on the footage this project has."""
    print("\n1. capability gate")

    # Measured on this project's own 640x360 clip: 3.2 px between the eyes,
    # median person 94 px tall.
    real = idm.Capability(iod=3.2, height=94.0, track_frames=40)
    check("face refused on the project's measured 640x360 footage",
          real.face is False and real.best != "face", f"iod={real.iod}")
    check("reid refused at 94 px (needs 96)", real.reid is False)
    check("clothing offered at 94 px", real.clothing is True)
    check("methods() lists clothing only", real.methods() == ["clothing"],
          str(real.methods()))

    # A person close to a 4K camera.
    near = idm.Capability(iod=95.0, height=420.0, track_frames=40)
    check("face allowed when the eyes are 95 px apart", near.face is True)
    check("best is face when everything is available", near.best == "face")

    # A borderline face must not sneak through.
    edge = idm.Capability(iod=idm.Capability.FACE_MIN_IOD - 0.1, height=420.0, track_frames=40)
    check("face refused one pixel below the threshold", edge.face is False)

    # No pixels at all.
    blind = idm.Capability(iod=0.0, height=20.0, track_frames=0)
    check("nothing offered on a 20 px person", blind.methods() == [])
    check("reason() explains itself rather than staying silent",
          len(blind.reason()) > 20, blind.reason()[:60])


# ══════════════════════════════════════════════════════════════
def _people_crops():
    """Distinct real people, cropped out of the sample image."""
    src = cv2.imread(str(ASSETS / "bus.jpg"))
    if src is None:
        print(f"  SKIP — sample image not found under {ASSETS}")
        return []
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "yolov8s.pt"))
    res = model(src, classes=[0], conf=0.5, verbose=False)
    boxes = res[0].boxes
    if boxes is None or len(boxes) < 3:
        print("  SKIP — need at least 3 people in the sample image")
        return []
    out = []
    for b in boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = b.astype(int)
        crop = src[max(0, y1):y2, max(0, x1):x2]
        if crop.size and crop.shape[0] >= 96:
            out.append(crop)
    return out


def test_matching_and_false_accepts() -> None:
    """An enrolled person is found; the others are not falsely flagged."""
    print("\n2. matching, and the false-accept rate that matters")
    crops = _people_crops()
    if len(crops) < 3:
        return

    with tempfile.TemporaryDirectory() as d:
        eng = idm.IdentityEngine(d, device="cpu", enable_face=False,
                                 enable_reid=False, enable_clothing=True,
                                 enable_gait=False)
        if "clothing" not in eng.backends:
            print("  SKIP — clothing backend unavailable")
            return

        target, others = crops[0], crops[1:]
        counts = eng.enrol("p1", "Enrolled Person", [target])
        check("enrolling a full-body crop yields a clothing signature",
              counts.get("clothing", 0) == 1, str(counts))

        cap = idm.Capability(iod=0.0, height=float(target.shape[0]),
                             track_frames=40)
        box = np.array([0, 0, target.shape[1], target.shape[0]], np.float32)

        # The same person, same crop, must match.
        hit = eng.check(target, box, track_id=1, cap=cap)
        check("the enrolled person matches themselves", hit is not None,
              f"score={hit.score:.3f}" if hit else "no candidate")

        # Everyone else must not. This is the false-accept measurement.
        false_accepts, scores = 0, []
        for i, other in enumerate(others):
            ocap = idm.Capability(iod=0.0, height=float(other.shape[0]),
                                  track_frames=40)
            obox = np.array([0, 0, other.shape[1], other.shape[0]], np.float32)
            cand = eng.check(other, obox, track_id=100 + i, cap=ocap)
            # Score it manually too, so the report shows how close it came
            # rather than only whether it crossed.
            vec = eng.backends["clothing"].embed(other, obox)
            ref = eng.watchlist["p1"].vectors("clothing")[0]
            if vec is not None:
                scores.append(idm.Backend.similarity(vec, ref))
            if cand is not None:
                false_accepts += 1

        margin = (idm.IdentityEngine.THRESHOLDS["clothing"] - max(scores)
                  if scores else float("nan"))
        print(f"       non-enrolled people tested: {len(others)}")
        print(f"       highest similarity to the enrolled person: "
              f"{max(scores):.3f}" if scores else "")
        print(f"       threshold: {idm.IdentityEngine.THRESHOLDS['clothing']}"
              f"   margin: {margin:+.3f}")
        check("no stranger was flagged", false_accepts == 0,
              f"{false_accepts}/{len(others)} false accepts")

        # Nothing may be emitted when the pixels support no method at all.
        tiny = cv2.resize(target, (12, 30))
        nocap = idm.Capability(iod=0.0, height=30.0, track_frames=40)
        check("silent when the pixels support nothing",
              eng.check(tiny, np.array([0, 0, 12, 30], np.float32),
                        track_id=7, cap=nocap) is None)


def test_mugshot_is_refused_for_clothing() -> None:
    """A head-and-shoulders photo must not become a clothing reference."""
    print("\n3. enrolment guards")
    crops = _people_crops()
    if not crops:
        return
    head = crops[0][:crops[0].shape[0] // 3]          # wide, not tall
    with tempfile.TemporaryDirectory() as d:
        eng = idm.IdentityEngine(d, device="cpu", enable_face=False,
                                 enable_reid=False, enable_clothing=True,
                                 enable_gait=False)

        class _AnyBody(idm.Backend):          # would embed anything it is given
            name = "reid"
            available = True

            def embed(self, frame, box):
                return np.ones(8, np.float32)

        eng.backends["reid"] = _AnyBody()
        counts = eng.enrol("p2", "Mugshot Only", [head])
        check("no clothing signature from a head-and-shoulders photo",
              counts.get("clothing", 0) == 0, str(counts))
        check("no ReID embedding from a head-and-shoulders photo",
              counts.get("reid", 0) == 0, str(counts))


# ══════════════════════════════════════════════════════════════
def test_journey_stitching() -> None:
    """A person split across two tracker ids becomes one journey — and two
    people who merely stand near each other do not."""
    print("\n4. journeys across a tracker break")
    jt = jry.JourneyTracker()
    red = np.zeros(384, np.float32); red[10] = 1.0
    blue = np.zeros(384, np.float32); blue[200] = 1.0
    box = lambda x: np.array([x, 100, x + 40, 260], np.float32)

    for i in range(5):
        jt.observe(7, box(100 + i * 10), i, zone="Entrance Door",
                   signature=red, at=i * 0.1)
    jt.on_gate(7, 1, "entry", at=0.5)
    for i in range(5):
        jt.observe(7, box(200 + i * 10), i, zone="Prayer Hall Front",
                   signature=red, at=1.0 + i * 0.1)
    # The tracker loses him and reissues a new id two seconds later.
    for i in range(5):
        jt.observe(31, box(280 + i * 10), i, zone="Prayer Hall Front",
                   signature=red, at=3.5 + i * 0.1)
    jt.on_gate(31, 2, "exit", at=4.2)
    # Someone dressed differently, in the same place, must stay separate.
    jt.observe(44, box(300), 0, zone="Corridor B", signature=blue, at=4.5)

    people = list(jt.people.values())
    check("two fragments of one person became one journey", len(people) == 2,
          f"{len(people)} journeys")
    joined = [p for p in people if len(p.track_ids) == 2]
    check("the joined journey carries both track ids", len(joined) == 1)
    if joined:
        p = joined[0]
        gates = [e.detail for e in p.gates()]
        check("the journey spans entry and exit",
              gates == ["Gate 1 entry", "Gate 2 exit"], str(gates))
        check("the join similarity is recorded for audit", len(p.joins) == 1,
              f"joins={[round(j, 3) for j in p.joins]}")

    # A stitch must not happen across an implausible distance.
    jt2 = jry.JourneyTracker()
    for i in range(3):
        jt2.observe(1, box(50), i, signature=red, at=i * 0.1)
    jt2.observe(2, box(50000), 0, signature=red, at=2.0)
    check("no stitch across an impossible distance", len(jt2.people) == 2,
          f"{len(jt2.people)} journeys")


# ══════════════════════════════════════════════════════════════
def _tint(img: np.ndarray, gains) -> np.ndarray:
    return np.clip(img.astype(np.float32) * np.array(gains, np.float32),
                   0, 255).astype(np.uint8)


def test_lighting_change() -> None:
    """The wanted person must survive a change of light — without strangers
    starting to match, and without breaking photo enrolment."""
    print("\n5. a change of lighting between gates")
    src = cv2.imread(str(ASSETS / "bus.jpg"))
    if src is None:
        print("  SKIP — sample image not found")
        return
    from ultralytics import YOLO
    boxes = YOLO(str(ROOT / "yolov8s.pt"))(src, classes=[0], conf=0.5,
                                           verbose=False)[0].boxes
    if boxes is None or len(boxes) < 3:
        print("  SKIP — need at least 3 people in the sample image")
        return
    people = [b.astype(np.float32) for b in boxes.xyxy.cpu().numpy()
              if b[3] - b[1] >= 96]
    target, strangers = people[0], people[1:]
    warm = _tint(src, (0.80, 0.95, 1.10))       # whole scene, lamp-lit

    def cap_for(b):
        return idm.Capability(iod=0.0, height=float(b[3] - b[1]), track_frames=40)

    with tempfile.TemporaryDirectory() as d:
        eng = idm.IdentityEngine(d, device="cpu", enable_face=False,
                                 enable_reid=False, enable_clothing=True,
                                 enable_gait=False)
        counts = eng.enrol_from_frame("p1", "Target", src, target)
        check("enrolling from a frame stores a balanced signature too",
              counts.get("clothing_wb", 0) == 1, str(counts))

        # Measured before the correction: 0.551 for this kind of change.
        hit = eng.check(warm, target, track_id=1, cap=cap_for(target))
        check("the same person is still found under warm light",
              hit is not None, f"score={hit.score:.3f}" if hit else "missed")

        fa = 0
        for n, scene in (("same light", src), ("warm light", warm)):
            for i, b in enumerate(strangers):
                if eng.check(scene, b, track_id=100 + i + (50 if n == "warm light" else 0),
                             cap=cap_for(b)) is not None:
                    fa += 1
        check("no stranger matches, in either light", fa == 0,
              f"{fa}/{2 * len(strangers)} false accepts")

    # Photo enrolment has no scene to balance, so it must keep working exactly
    # as before — the naive correction measured 1.000 -> 0.633 on this case.
    with tempfile.TemporaryDirectory() as d:
        eng = idm.IdentityEngine(d, device="cpu", enable_face=False,
                                 enable_reid=False, enable_clothing=True,
                                 enable_gait=False)
        x1, y1, x2, y2 = target.astype(int)
        photo = src[y1:y2, x1:x2].copy()
        counts = eng.enrol("p2", "Photo only", [photo])
        check("a standalone photo stores no balanced signature",
              counts.get("clothing_wb", 0) == 0, str(counts))
        hit = eng.check(src, target, track_id=2, cap=cap_for(target))
        check("photo enrolment still matches the person in the scene",
              hit is not None, f"score={hit.score:.3f}" if hit else "missed")


# ══════════════════════════════════════════════════════════════
class _FakeReID(idm.Backend):
    """Stands in for the ReID network, which is skipped on a CPU-only install.

    Returns whatever vector it is told to, so the decision rules can be tested
    without the 26 s model load — the network itself is measured elsewhere.
    """
    name = "reid"
    available = True

    def __init__(self):
        self.vec = None

    def embed(self, frame, box):
        return None if self.vec is None else self.vec.copy()


def test_burst_decisions() -> None:
    """Decisions are made on a burst of sightings, by the strongest evidence."""
    print("\n6. decisions over a burst of sightings")
    src = cv2.imread(str(ASSETS / "bus.jpg"))
    if src is None:
        print("  SKIP — sample image not found")
        return
    from ultralytics import YOLO
    boxes = YOLO(str(ROOT / "yolov8s.pt"))(src, classes=[0], conf=0.5,
                                           verbose=False)[0].boxes
    people = [b.astype(np.float32) for b in boxes.xyxy.cpu().numpy()
              if b[3] - b[1] >= 96]
    if len(people) < 3:
        print("  SKIP — need at least 3 people in the sample image")
        return
    target, stranger = people[0], people[1]

    def jitter(b, k):
        d = np.array([(k % 3) - 1, (k // 3) - 1, (k % 3) - 1, (k // 3) - 1],
                     np.float32) * 3.0
        return b + d

    with tempfile.TemporaryDirectory() as d:
        eng = idm.IdentityEngine(d, device="cpu", enable_face=False,
                                 enable_reid=False, enable_clothing=True,
                                 enable_gait=False)
        K = eng.TRACKLET_SIGHTINGS
        eng.enrol_from_frames("p1", "Target",
                              [(src, jitter(target, k)) for k in range(K)])
        live = [eng.sighting(src, jitter(target, k + 2)) for k in range(K)]

        check(f"no decision on fewer than {K} sightings",
              eng.decide_tracklet(1, live[:K - 1]) is None)
        hit = eng.decide_tracklet(1, live)
        check("a full burst of the enrolled person is a candidate",
              hit is not None, f"{hit.method} {hit.score:.3f}" if hit else "missed")
        strange = [eng.sighting(src, jitter(stranger, k)) for k in range(K)]
        check("a full burst of a stranger is not",
              eng.decide_tracklet(2, strange) is None)

    # With ReID present, the fused score decides alone. Identical clothing must
    # not be allowed to carry a burst whose body appearance disagrees.
    rng = np.random.default_rng(0)
    a = rng.normal(size=512).astype(np.float32)
    b = rng.normal(size=512).astype(np.float32)
    b -= a * (np.dot(a, b) / np.dot(a, a))          # orthogonal: similarity 0.5
    with tempfile.TemporaryDirectory() as d:
        eng = idm.IdentityEngine(d, device="cpu", enable_face=False,
                                 enable_reid=False, enable_clothing=True,
                                 enable_gait=False)
        fake = _FakeReID()
        eng.backends["reid"] = fake
        K = eng.TRACKLET_SIGHTINGS
        fake.vec = a
        eng.enrol_from_frames("p1", "Target",
                              [(src, jitter(target, k)) for k in range(K)])

        fake.vec = b                                 # same clothes, other body
        burst = [eng.sighting(src, jitter(target, k + 2)) for k in range(K)]
        check("fused score refuses when the body disagrees, clothing alone "
              "does not overrule it", eng.decide_tracklet(3, burst) is None)

        fake.vec = a                                 # same clothes, same body
        burst = [eng.sighting(src, jitter(target, k + 2)) for k in range(K)]
        hit = eng.decide_tracklet(4, burst)
        check("fused score accepts when both agree",
              hit is not None and hit.method == "reid+clothing",
              f"{hit.method} {hit.score:.2f} sd" if hit else "missed")

    # A burst is a span of time, not a number of frames: the thresholds were
    # measured on sightings 1/12 s apart, and cameras here run at 10-60 fps.
    steps = {fps: idm.burst_frame_step(fps) for fps in (10, 24, 30, 60)}
    spans = {fps: 5 * st / fps for fps, st in steps.items()}   # six sightings
    check("a six-sighting burst spans about half a second at any frame rate",
          all(0.3 <= sp <= 0.6 for sp in spans.values()),
          ", ".join(f"{f} fps {sp:.2f} s" for f, sp in spans.items()))


# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 68)
    print("IDENTITY LAYER — what it does, and what it refuses to do")
    print("=" * 68)
    test_capability_gate()
    test_matching_and_false_accepts()
    test_mugshot_is_refused_for_clothing()
    test_journey_stitching()
    test_lighting_change()
    test_burst_decisions()

    print("\n" + "=" * 68)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: " + ", ".join(FAILURES))
        raise SystemExit(1)
    print("all checks passed")
    print("\nNote: passing here says the plumbing is correct. It says nothing")
    print("about the false-accept rate on YOUR camera, which depends on the")
    print("lighting, the crowd and what people are wearing. Measure it there")
    print("with a watchlist of people who are not in the footage.")
    raise SystemExit(0)
