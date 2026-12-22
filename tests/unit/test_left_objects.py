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
CROSSES = [(0, -40), (6, 640), (11, -40), (18, 640)]     # is by the bag's place at 14.5 s, walking
# There from 12 s to 15 s, and again from 28 s to 30 s.
TWICE = [(0, -40), (9, 600), (12, 300), (15, 300), (19, -60), (24, -60), (28, 300), (30, 300), (34, -60)]
SEATED = (410, 215, 462, 322)              # somebody on a bench there, all along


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
          moving=False, look=None, left_sec=10.0, seed=3, seated=None, seated_till=1e9,
          missed=(), wearing=(60, 90, 60), shade=None):
    """Play it. things: (from, to, box) of dark things lying on the floor.
    seated: the box of somebody who sits there all along, or up to seated_till;
    missed: (from, to) when the detector does not see them. shade: (from, box,
    factor), a part of the floor in another light. Returns [(time, object)] of
    what was flagged, and the monitor."""
    rng = np.random.default_rng(seed + 1)
    noise = [rng.normal(0, 2, (H, W, 3)).astype(np.int16) for _ in range(13)]      # taken in turn
    floor = _floor(seed)
    m = lo.LeftObjects(left_sec=left_sec, look=look)
    flags = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        im = floor.copy()
        if shade is not None and t >= shade[0]:
            x1, y1, x2, y2 = shade[1]
            im[y1:y2, x1:x2] = (im[y1:y2, x1:x2] * shade[2]).astype(np.uint8)
        for t0, t1, (x1, y1, x2, y2) in things:
            if t0 <= t < t1:
                cv2.rectangle(im, (x1, y1), (x2, y2), DARK, -1)
        boxes = []
        if seated is not None and t < seated_till:
            x1, y1, x2, y2 = seated
            cv2.rectangle(im, (x1, y1), (x2, y2), wearing, -1)
            if not any(a <= t < b for a, b in missed):
                boxes.append(seated)
        box = _box(path, t)
        if box is not None:
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            cv2.rectangle(im, (x1, y1), (x2, y2), (150, 60, 40), -1)
            cv2.rectangle(im, (x1 + 10, y1), (max(x1 + 11, x2 - 10), y1 + 22), (120, 150, 200), -1)
            boxes.append(box)
        if light is not None and t >= light[0]:
            im = np.clip(im.astype(np.float32) * light[1], 0, 255).astype(np.uint8)
        im = cv2.add(im, noise[i % len(noise)], dtype=cv2.CV_8U)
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


def test_the_floor_where_a_bag_was_taken_away_is_not_a_thing():
    flags, m = story(things=((0.0, 13.0, BAG),))
    assert flags == [] and m.present() == []


def test_a_bag_put_where_another_was_taken_away():
    # One lay there from the start and was taken at 13 s; at 29 s comes another.
    flags, _ = story(things=((0.0, 13.0, BAG), (29.0, 99.0, BAG)), path=TWICE, seconds=50)
    assert len(flags) == 1
    t, o = flags[0]
    assert lo._overlap(o.box, BAG) >= 0.8 and 28.5 <= o.since <= 32.5 and t >= o.since + 10


def test_a_chair_shown_by_whoever_gets_up_is_not_a_thing():
    # Somebody dressed like the floor sits on it from the start, and the detector loses them for
    # a second and a half, three times. It never saw the chair before they got up.
    flags, m = story(things=((0.0, 99.0, (498, 288, 522, 312)),), seated=(484, 262, 536, 322),
                     wearing=(126, 128, 128), seated_till=18.0, missed=((3.0, 4.5), (8.0, 9.5), (13.0, 14.5)))
    assert flags == [] and m.objects == []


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


def test_a_stranger_who_sat_there_already_is_not_with_it():
    flags, _ = story(seated=SEATED)
    assert len(flags) == 1 and _on_bag(flags[0][1]), flags


def test_the_bag_of_the_one_who_sits_there():
    # Nobody else came near it: it may be theirs, and they are by it.
    flags, m = story(path=PASSES, seated=SEATED)
    assert flags == [] and len(m.objects) == 1


def test_somebody_who_only_walked_past_did_not_bring_it():
    flags, m = story(path=CROSSES, seated=SEATED)
    assert flags == [] and len(m.objects) == 1


def test_whoever_brought_it_is_with_it():
    flags, m = story(path=STAYS, seated=SEATED)
    assert flags == [] and len(m.objects) == 1


def test_a_shadow_is_not_a_thing():
    # The same place in the same story, but only darker: 0.6 of what it was.
    flags, m = story(things=(), shade=(13.0, BAG, 0.6))
    assert flags == []
    assert [o.why_not for o in m.objects] == ["another light"]


def test_daylight_that_creeps_over_the_floor_does_not_hide_it():
    # The sun comes out while its time runs: a strip of the floor that takes in half
    # the bag's place is 1.3 times as bright. The bag is where it was.
    flags, _ = story(shade=(17.5, (358, 296, 620, 340), 1.3))
    assert len(flags) == 1, flags
    t, obj = flags[0]
    assert t <= 27.0 and lo._overlap(obj.box, BAG) >= 0.8
    assert obj.box[2] - obj.box[0] <= 1.6 * (BAG[2] - BAG[0]), obj.box


def test_two_things_that_the_same_light_reaches_stay_two():
    other = (430, 300, 456, 320)
    flags, _ = story(things=((13.0, 99.0, BAG), (13.0, 99.0, other)), shade=(17.5, (358, 296, 620, 340), 1.3))
    assert len(flags) == 2, flags
    assert all(max(lo._overlap(obj.box, b) for b in (BAG, other)) >= 0.7 for _, obj in flags), flags


def test_a_chair_in_the_sun_did_not_come():
    # It stood there all along. The sun reaches the floor seen through its frame,
    # 1.7 times as bright: every edge of the chair stands out more, by as much.
    frame = [(366, 286, 406, 290), (366, 318, 406, 322), (366, 286, 370, 322), (402, 286, 406, 322)]
    legs = [(x, 291, x + 1, 317) for x in (378, 386, 394)]
    flags, _ = story(things=[(0.0, 99.0, r) for r in frame + legs], shade=(14.0, (371, 291, 402, 318), 1.7))
    assert flags == []


def test_nothing_is_left_up_on_a_wall():
    # People stand right under it, and nobody's feet are ever near it.
    flags, m = story(things=((13.0, 99.0, (346, 150, 372, 170)),))
    assert flags == [] and m.objects == []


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
    assert (flags[0][1].name, flags[0][1].name_conf) == ("bag", 0.6)


def test_a_person_must_be_one_in_the_wider_picture_too():
    # Close up, a bag under the dark back of a bench looked like a person.
    def look(crop):
        whole = (0.0, 0.0, float(crop.shape[1]), float(crop.shape[0]))
        return [("person", 0.6, whole)] if crop.shape[1] < 100 else [("handbag", 0.4, whole)]
    flags, _ = story(look=look)
    assert [(o.name, o.name_conf) for _, o in flags] == [("bag", 0.4)]


def test_a_restarted_clock_starts_again():
    m = lo.LeftObjects(left_sec=10.0)
    im = _floor()
    for i in range(100):
        m.update(im, np.zeros((0, 4), np.float32), i / FPS)
    m.update(im, np.zeros((0, 4), np.float32), 0.0)
    assert m._t_start == 0.0 and m.objects == []
