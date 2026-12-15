"""Face alignment, the face gate, and the path that runs face matching live.

No models are loaded: a stand-in face backend returns a fixed embedding, so
these run on a machine with no GPU and no downloaded weights.
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import identity as idn                                       # noqa: E402


def test_similarity_transform_recovers_a_known_transform():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 100, (5, 2)).astype(np.float32)
    ang, scale, shift = 0.3, 1.7, np.array([12.0, -5.0])
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = (scale * src @ R.T + shift).astype(np.float32)
    M = idn.similarity_transform(src, dst)
    np.testing.assert_allclose(src @ M[:, :2].T + M[:, 2], dst, atol=1e-3)


def test_align_face_puts_the_landmarks_on_the_template():
    # five dots where a face's eyes, nose and mouth corners would be, larger,
    # shifted and turned; after alignment each must sit on its template point
    ang = np.deg2rad(12)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    pts = (idn.ARCFACE_TEMPLATE * 2.5) @ R.T + np.array([60.0, 40.0])
    for k in range(5):
        img = np.zeros((400, 400, 3), np.uint8)
        cv2.circle(img, (int(round(pts[k, 0])), int(round(pts[k, 1]))), 4, (255, 255, 255), -1)
        out = idn.align_face(img, pts.astype(np.float32))[:, :, 0].astype(np.float32)
        assert out.shape == (112, 112)
        ys, xs = np.nonzero(out > 64)
        w = out[ys, xs]
        centre = np.array([np.sum(xs * w) / w.sum(), np.sum(ys * w) / w.sum()])
        assert np.linalg.norm(centre - idn.ARCFACE_TEMPLATE[k]) < 1.0


def test_the_gate_is_the_measured_one():
    assert idn.Capability(29.9, 400, 30).face is False
    assert idn.Capability(30.0, 400, 30).face is True
    assert idn.IdentityEngine.THRESHOLDS["face"] == 0.72


class _FakeFace(idn.Backend):
    name = "face"

    def __init__(self, vec):
        self.available = True
        self.vec = vec
        self.calls = 0

    def embed(self, frame, box):
        self.calls += 1
        return self.vec


def _supervisor(vec):
    engine = idn.IdentityEngine(tempfile.mkdtemp(prefix="cm_face_"), device="cpu",
                                enable_face=False, enable_reid=False,
                                enable_clothing=False, enable_gait=False)
    face = _FakeFace(vec)
    engine.backends["face"] = face
    entry = idn.WatchlistEntry(person_id="p1", label="TEST")
    entry.add_embedding("face", vec)
    engine.watchlist["p1"] = entry
    return idn.IdentitySupervisor(engine, video_fps=25.0), face


def _pose_with_eyes(box, iod):
    """A pose detection on this box with its eyes iod pixels apart."""
    kps = np.zeros((17, 2), np.float32)
    cx, ey = (box[0] + box[2]) / 2, box[1] + 0.08 * (box[3] - box[1])
    kps[1] = (cx - iod / 2, ey)
    kps[2] = (cx + iod / 2, ey)
    kps[0] = (cx, ey + iod / 2)
    conf = np.ones(17, np.float32)
    return np.array([box], np.float32), np.array([kps]), np.array([conf])


def test_a_face_the_gate_lets_in_is_matched():
    # Regression: the live path re-measured the eye distance on its crop
    # without the pose keypoints, got 0 px, and so never ran face matching.
    vec = np.random.default_rng(1).normal(size=512).astype(np.float32)
    sup, face = _supervisor(vec)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    box = np.array([800, 100, 1000, 700], np.float32)
    out = sup.process(frame, np.array([box]), np.array([7]),
                      pose=_pose_with_eyes(box, 40.0), frame_id=1)
    assert face.calls == 1
    assert out["candidates"] == 1
    assert sup.engine.candidates[-1].method == "face"


def test_a_face_below_the_gate_is_not_looked_at():
    vec = np.random.default_rng(2).normal(size=512).astype(np.float32)
    sup, face = _supervisor(vec)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    box = np.array([800, 100, 1000, 700], np.float32)
    out = sup.process(frame, np.array([box]), np.array([7]),
                      pose=_pose_with_eyes(box, 12.0), frame_id=1)
    assert face.calls == 0
    assert out["candidates"] == 0


def test_search_ranks_by_face_alone_when_both_sides_have_one():
    rng = np.random.default_rng(5)
    eng = idn.IdentityEngine(tempfile.mkdtemp(prefix="cm_face_"), device="cpu",
                             enable_face=False, enable_reid=False,
                             enable_clothing=False, enable_gait=False)
    face, other_face, shirt = (rng.normal(size=n).astype(np.float32) for n in (512, 512, 64))
    entry = idn.WatchlistEntry(person_id="p1", label="TEST")
    entry.add_embedding("face", face)
    entry.add_embedding("clothing", shirt)
    k = eng.TRACKLET_SIGHTINGS
    same = eng.score_tracklet([{"face": face, "clothing": shirt}] * k, entry)
    # a stranger in the same shirt: the face decides, the shirt does not lift them
    stranger = eng.score_tracklet([{"face": other_face, "clothing": shirt}] * k, entry)
    # nobody close enough for a face: appearance, as before
    far = eng.score_tracklet([{"clothing": shirt}] * k, entry)
    assert same[1] == "face" and same[0] > 7
    assert stranger[1] == "face" and stranger[0] < 3
    assert far[1] == "clothing"
