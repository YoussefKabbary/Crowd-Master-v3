# -*- coding: utf-8 -*-
"""ByteTrack told how many frames passed between detections (gap_tracker.py)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gap_tracker import GapAwareByteTrack, predict_skipped  # noqa: E402
from ultralytics.engine.results import Boxes  # noqa: E402
from ultralytics.trackers.byte_tracker import BYTETracker  # noqa: E402
from ultralytics.utils import YAML, IterableSimpleNamespace  # noqa: E402

ARGS = IterableSimpleNamespace(**YAML.load(ROOT / "trackers" / "bytetrack-gaps.yaml"))
FPS = 25.0
SHAPE = (1080, 1920)


def person(fid, speed, h=300.0, x0=100.0, y0=200.0):
    """A person h px tall walking or running right at `speed` body heights a second."""
    x = x0 + speed * h / FPS * fid
    return [x, y0, x + h / 2.5, y0 + h]


def ids_over(tracker, frames, *people):
    """The id reported for each person at each frame (None: not reported).

    people: functions fid -> box. The tracker's first update is special
    (everything is confirmed at once), so it is spent on an empty frame."""
    tracker.update(Boxes(np.zeros((0, 6), np.float32), SHAPE))
    out, last = [], None
    for fid in frames:
        gap = 1 if last is None else fid - last
        last = fid
        if isinstance(tracker, GapAwareByteTrack):
            tracker.frames, tracker.fps = gap, FPS
        else:
            predict_skipped(tracker, gap - 1)
        rows = np.array([[*p(fid), 0.9, 0.0] for p in people], np.float32).reshape(-1, 6)
        res = tracker.update(Boxes(rows, SHAPE))
        found = []
        for p in people:
            box = np.asarray(p(fid))
            hit = [int(r[4]) for r in res if np.abs(r[:4] - box).max() < 0.3 * (box[3] - box[1])]
            found.append(hit[0] if hit else None)
        out.append(found if len(people) > 1 else found[0])
    return out


def test_a_confirmed_runner_is_kept_across_skipped_frames():
    run = lambda f: person(f, speed=4.0)
    frames = list(range(1, 9)) + list(range(11, 42, 3))      # every frame, then every 3rd
    stock = BYTETracker(ARGS)
    stock.update(Boxes(np.zeros((0, 6), np.float32), SHAPE))
    lost = []
    for fid in frames:                                       # not told of the skipped frames
        res = stock.update(Boxes(np.array([[*run(fid), 0.9, 0.0]], np.float32), SHAPE))
        lost.append(int(res[0, 4]) if len(res) else None)
    # Untold, the tracker loses the runner once detection skips frames. If this
    # ever stops failing, the tracker has learnt about skipped frames itself
    # and predict_skipped would predict them twice.
    assert set(lost[8:]) == {None}
    told = ids_over(BYTETracker(ARGS), frames, run)
    assert told[1:] == [told[1]] * (len(told) - 1) and told[1] is not None


def test_a_runner_first_seen_between_skipped_frames_is_tracked():
    for speed in (1.7, 2.5, 3.3):                            # a jog to a sprint
        frames = range(3, 80, 4)                             # every 4th frame from the start
        stock = ids_over(BYTETracker(ARGS), frames, lambda f, s=speed: person(f, s))
        assert set(stock) == {None}, speed                   # never confirmed
        gaps = ids_over(GapAwareByteTrack(ARGS), frames, lambda f, s=speed: person(f, s))
        assert gaps[0] is None and set(gaps[1:]) == {gaps[1]} and gaps[1] is not None, speed


def test_a_new_track_is_not_confirmed_by_someone_of_another_size():
    t = GapAwareByteTrack(ARGS)
    adult = person(4, 2.0)
    child = person(8, 2.0, h=150.0, y0=350.0)                # within reach, half the height
    t.update(Boxes(np.zeros((0, 6), np.float32), SHAPE))
    t.frames = 4
    t.update(Boxes(np.array([[*adult, 0.9, 0.0]], np.float32), SHAPE))
    t.frames = 4
    res = t.update(Boxes(np.array([[*child, 0.9, 0.0]], np.float32), SHAPE))
    assert len(res) == 0


def test_a_step_beyond_a_sprint_is_someone_else():
    for speed, confirmed in ((3.5, True), (5.0, False)):     # MAX_SPEED is 4 body heights/s
        t = GapAwareByteTrack(ARGS)
        t.update(Boxes(np.zeros((0, 6), np.float32), SHAPE))
        t.frames = 4
        t.update(Boxes(np.array([[*person(4, speed), 0.9, 0.0]], np.float32), SHAPE))
        t.frames = 4
        res = t.update(Boxes(np.array([[*person(8, speed), 0.9, 0.0]], np.float32), SHAPE))
        assert (len(res) == 1) == confirmed, speed


def test_detected_every_frame_it_tracks_like_bytetrack():
    walkers = [lambda f, x=x, s=s: person(f, s, h=200.0, x0=x, y0=300.0)
               for x, s in ((100, 0.5), (700, -0.4), (1300, 0.8))]
    frames = range(1, 60)
    stock = ids_over(BYTETracker(ARGS), frames, *walkers)
    gaps = ids_over(GapAwareByteTrack(ARGS), frames, *walkers)
    assert stock == gaps
