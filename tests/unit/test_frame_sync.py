# -*- coding: utf-8 -*-
"""Each frame drawn with the boxes found on it (frame_sync.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from frame_sync import FrameSync, detector_boxes  # noqa: E402

FPS = 25.0
DT = 1.0 / FPS
FRAME = np.zeros((4, 4, 3), np.uint8)


def runner(fid, speed=40.0, h=300.0, x0=100.0):
    """A 300-px person moving right at `speed` px per frame."""
    x = x0 + speed * fid
    return np.array([x, 200.0, x + h / 2.5, 200.0 + h])


def feed(sync, last, every=3, latency=0.1, ids=(7,), boxes=runner):
    """Frames 1..last at video pace; a detection every `every` frames, out `latency` s later."""
    for fid in range(1, last + 1):
        sync.add_frame(fid, FRAME, fid * DT)
        if fid % every == 0:
            sync.add_detection(fid, fid * DT + latency,
                               np.array([boxes(fid) for _ in ids]), list(ids), [0.9] * len(ids))


def test_a_frame_between_detections_gets_the_box_of_that_frame():
    s = FrameSync(FPS)
    feed(s, 12)
    b, i, _ = s.boxes_for(4)                     # detections at 3 and 6
    assert list(i) == [7] and np.allclose(b[0], runner(4))
    b, i, _ = s.boxes_for(6)
    assert np.allclose(b[0], runner(6))


def test_the_picture_is_held_back_by_how_long_detection_takes():
    s = FrameSync(FPS)
    feed(s, 60, every=3, latency=0.1)
    # frame f waits for the next detection (up to 2 frames later) plus 0.1 s
    assert abs(s.hold - (2 * DT + 0.1)) < 0.02
    assert s.next_frame(30 * DT + s.hold - 1e-3)[0] == 29   # 30 is not due yet
    assert s.next_frame(30 * DT + s.hold + 1e-3)[0] == 30


def test_the_hold_is_capped():
    s = FrameSync(FPS)
    feed(s, 60, every=3, latency=3.0)
    assert s.hold == FrameSync.MAX_HOLD_SEC


def test_a_late_frame_is_drawn_with_boxes_carried_forward():
    s = FrameSync(FPS)
    feed(s, 9)                                    # detections at 3, 6, 9
    s.add_frame(10, FRAME, 10 * DT)
    s.add_frame(11, FRAME, 11 * DT)
    b, _, _ = s.boxes_for(11)                     # nothing at or after 11 yet
    assert np.allclose(b[0], runner(11))


def test_a_standing_person_is_not_carried():
    s = FrameSync(FPS)
    rng = np.random.default_rng(1)
    feed(s, 9, boxes=lambda fid: runner(0, speed=0.0) + rng.normal(0, 0.4, 4))
    s.add_frame(10, FRAME, 10 * DT)
    b, _, _ = s.boxes_for(10)
    assert np.allclose(b[0], s._dets[-1].boxes[0])


def test_a_track_seen_on_one_side_is_drawn_only_near_it():
    s = FrameSync(FPS)
    for fid in range(1, 13):
        s.add_frame(fid, FRAME, fid * DT)
    s.add_detection(3, 0.2, [runner(3)], [7], [0.9])
    s.add_detection(9, 0.5, np.zeros((0, 4)), [], [])     # the runner has left
    assert len(s.boxes_for(4)[0]) == 1                     # one frame after it was seen
    assert len(s.boxes_for(7)[0]) == 0                     # nearer the empty detection


def test_a_track_that_ends_moves_on_while_it_is_still_drawn():
    s = FrameSync(FPS)
    for fid in range(1, 16):
        s.add_frame(fid, FRAME, fid * DT)
    s.add_detection(3, 0.2, [runner(3)], [7], [0.9])
    s.add_detection(6, 0.3, [runner(6)], [7], [0.9])
    s.add_detection(12, 0.6, np.zeros((0, 4)), [], [])     # the track ended
    b, i, _ = s.boxes_for(8)
    assert list(i) == [7] and np.allclose(b[0], runner(8))


def test_a_loop_starts_afresh():
    s = FrameSync(FPS)
    feed(s, 30)
    s.add_frame(1, FRAME, 31 * DT)                          # the video looped
    s.add_detection(30, 32 * DT, [runner(30)], [7], [0.9])  # late, from the last pass
    assert len(s.boxes_for(1)[0]) == 0
    s.add_detection(1, 32 * DT, [runner(1)], [7], [0.9])
    assert np.allclose(s.boxes_for(1)[0][0], runner(1))


def test_heads_move_with_their_body():
    s = FrameSync(FPS)
    for fid in range(1, 8):
        s.add_frame(fid, FRAME, fid * DT)
    for fid in (3, 6):
        b = runner(fid)
        s.add_detection(fid, fid * DT, [b], [4], [0.9],
                        heads=[((b[0] + b[2]) / 2, b[1] + 20)], orphans=[(5.0, 5.0)])
    heads, orphans = s.heads_for(5)                         # nearest detection: 6
    b = runner(5)
    assert np.allclose(heads[0], ((b[0] + b[2]) / 2, b[1] + 20))
    assert orphans == [(5.0, 5.0)]


def test_the_buffer_is_bounded():
    s = FrameSync(FPS)
    big = np.zeros((1080, 1920, 3), np.uint8)
    for fid in range(1, 200):
        s.add_frame(fid, big, fid * DT)
    assert len(s._frames) * big.nbytes <= FrameSync.MAX_BUFFER_BYTES


def test_detector_boxes_are_paired_by_confidence():
    tracked = np.array([[100, 100, 200, 400], [500, 100, 600, 400], [900, 100, 1000, 400]], float)
    conf = [0.81, 0.62, 0.55]
    det = np.array([
        [540, 100, 640, 400, 0.62, 0],        # the second person, 40 px ahead of the tracker
        [130, 100, 230, 400, 0.81, 0],        # the first, 30 px ahead
        [140, 100, 240, 400, 0.30, 0],        # someone else overlapping the first
    ], float)
    out = detector_boxes(tracked, conf, det)
    assert np.allclose(out[0], det[1, :4]) and np.allclose(out[1], det[0, :4])
    assert np.allclose(out[2], tracked[2])   # no detection of its own: tracker's box
    assert np.allclose(detector_boxes(tracked, conf, None), tracked)


def test_no_hold_shows_each_frame_at_once():
    s = FrameSync(FPS, max_hold=0.0)
    feed(s, 9)                                    # detections at 3, 6, 9, 0.1 s late
    assert s.hold == 0.0
    s.add_frame(10, FRAME, 10 * DT)
    assert s.next_frame(10 * DT)[0] == 10
    b, _, _ = s.boxes_for(10)                     # carried forward from frame 9
    assert np.allclose(b[0], runner(10))
