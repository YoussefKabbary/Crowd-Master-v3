"""Things left behind (left_objects.py), on scenes drawn here: a floor, one
person, one bag. Each test is one short story, played at 8 frames a second,
and says what should and should not come of it."""

import cv2
import numpy as np

import left_objects as lo

W, H, FPS = 640, 360, 8.0
BODY_W, BODY_H, FEET = 40, 120, 320
BAG = (346, 298, 372, 318)                 # 26 x 20 px: 0.22 body heights
DARK = (28, 26, 30)
# Walks in, crosses, comes back, stands at x=300 from 12 s to 15 s, leaves left.
LEAVES = [(0, -40), (9, 600), (12, 300), (15, 300), (19, -60)]
STAYS = [(0, -40), (9, 600), (12, 300), (40, 300)]
PASSES = [(0, -40), (9, 600)]


def _floor(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = rng.normal(128, 10, (H // 12, W // 12, 3)).astype(np.float32)
    big = cv2.resize(coarse, (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(big, 0, 255).astype(np.uint8)


def _box(path, t):
    """The person's box at time t, None when they are not in the picture."""
    if t < path[0][0] or t > path[-1][0]:
        return None
    for (t0, x0), (t1, x1) in zip(path, path[1:]):
        if t0 <= t <= t1:
            x = x0 + (x1 - x0) * (t - t0) / max(t1 - t0, 1e-9)
            break
    a, b = max(0.0, x), min(float(W), x + BODY_W)
    if b - a < 8:
        return None
    return (a, FEET - BODY_H, b, FEET)


def story(seconds=40.0, path=LEAVES, things=((13.0, 99.0, BAG),), light=None,
          moving=False, look=None, left_sec=10.0, seed=3):
    """Play it. things: (from, to, box) of dark things lying on the floor.
    Returns [(time, object)] of what was flagged, and the monitor."""
    noise = np.random.default_rng(seed + 1)
    floor = _floor(seed)
    m = lo.LeftObjects(left_sec=left_sec, look=look)
    flags = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        im = floor.copy()
        for t0, t1, (x1, y1, x2, y2) in things:
            if t0 <= t < t1:
                cv2.rectangle(im, (x1, y1), (x2, y2), DARK, -1)
        boxes = []
        box = _box(path, t)
        if box is not None:
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            cv2.rectangle(im, (x1, y1), (x2, y2), (150, 60, 40), -1)
            cv2.rectangle(im, (x1 + 10, y1), (max(x1 + 11, x2 - 10), y1 + 22), (120, 150, 200), -1)
            boxes.append(box)
        if light is not None and t >= light[0]:
            im = np.clip(im.astype(np.float32) * light[1], 0, 255).astype(np.uint8)
        im = np.clip(im.astype(np.int16) + noise.normal(0, 2, im.shape).astype(np.int16),
                     0, 255).astype(np.uint8)
        for obj in m.update(im, np.asarray(boxes, np.float32).reshape(-1, 4), t, moving=moving):
            flags.append((t, obj))
    return flags, m


def _on_bag(obj) -> bool:
    return lo._overlap(obj.box, BAG) >= 0.5


def test_a_bag_left_behind_is_flagged_once():
    flags, m = story()
    assert len(flags) == 1, flags
    t, obj = flags[0]
    assert _on_bag(obj)
    # It appeared at 13 s and nobody was by it once it was found (15.5 s):
    # flagged after left_sec, give or take the three seconds it takes to settle.
    assert 22.0 <= t <= 27.0, t
    assert 12.5 <= obj.since <= 14.0, obj.since
    assert lo.LeftObjects.MIN_SIZE <= obj.size <= lo.LeftObjects.MAX_SIZE, obj.size
    assert [o.box for o in m.present()] == [obj.box]


def test_nothing_while_somebody_stands_by_it():
    flags, _ = story(path=STAYS)
    assert flags == []


def test_nothing_before_left_sec():
    flags, _ = story(seconds=40.0, left_sec=30.0)
    assert flags == []


def test_too_big_for_something_carried():
    flags, _ = story(things=((13.0, 99.0, (346, 210, 500, 318)),))      # 1.3 body heights
    assert flags == []


def test_judged_again_as_it_is_when_it_would_be_flagged():
    # The bag is found, then a large dark patch grows over it before its time
    # is up: what would be flagged is no longer the size of anything carried.
    grows = ((13.0, 99.0, BAG), (19.0, 99.0, (360, 250, 530, 318)))
    flags, m = story(things=grows)
    assert flags == []
    assert any(o.why_not == "too big" for o in m.objects)


def test_nothing_appears_by_itself():
    # Something dark shows up at 20 s with nobody anywhere near it.
    flags, _ = story(path=PASSES, things=((20.0, 99.0, BAG),))
    assert flags == []


def test_a_change_of_light_is_not_an_object():
    flags, m = story(path=PASSES, things=(), light=(20.0, 1.2))
    assert flags == [] and m.objects == []


def test_nothing_while_the_camera_moves():
    flags, _ = story(moving=True)
    assert flags == []


def test_the_close_up_can_say_it_is_a_person():
    def look(crop):
        return [("person", 0.9, (0.0, 0.0, float(crop.shape[1]), float(crop.shape[0])))]
    flags, m = story(look=look)
    assert flags == []
    assert any(o.why_not == "person" for o in m.objects)


def test_the_close_up_names_it():
    def look(crop):
        return [("suitcase", 0.6, (0.0, 0.0, float(crop.shape[1]), float(crop.shape[0])))]
    flags, _ = story(look=look)
    assert len(flags) == 1
    assert (flags[0][1].name, flags[0][1].name_conf) == ("suitcase", 0.6)


def test_a_restarted_clock_starts_again():
    m = lo.LeftObjects(left_sec=10.0)
    im = _floor()
    for i in range(100):
        m.update(im, np.zeros((0, 4), np.float32), i / FPS)
    m.update(im, np.zeros((0, 4), np.float32), 0.0)
    assert m._t_start == 0.0 and m.objects == []
