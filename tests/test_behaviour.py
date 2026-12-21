"""Behaviour flags: each one must fire on what it describes and stay quiet on
ordinary movement.

Run:  venv\\Scripts\\python.exe tests\\test_behaviour.py

Synthetic trajectories are used here on purpose — they test the definitions,
which is all a unit test can do. How often each flag fires on real footage is a
separate question, answered by tools/measure_behaviour.py.
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import behaviour as bh                                       # noqa: E402

FAILURES = []
FPS = 25.0


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))
    if not ok:
        FAILURES.append(name)


def person(cx, cy, h=100.0, aspect=2.5):
    w = h / aspect
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], np.float32)


def run(mon, frames, zone_of=None, clock=None):
    """frames: list of lists of (tid, box). Returns all events."""
    out = []
    for i, people in enumerate(frames):
        if people:
            boxes = np.array([b for _, b in people], np.float32)
            ids = np.array([t for t, _ in people])
        else:
            boxes, ids = np.zeros((0, 4), np.float32), np.array([], int)
        out += mon.update(boxes, ids, frame_id=i, zone_of=zone_of,
                          at=i / FPS, clock=clock)
    return out


def kinds(events):
    return sorted({e.kind for e in events})


def test_frame_rate_too_low_is_reported():
    mon = bh.BehaviourMonitor()
    slow = [[(1, person(100 + 3 * i, 300))] for i in range(16)]
    for i, people in enumerate(slow):            # 2 frames a second for 8 s
        mon.update(np.array([b for _, b in people]), np.array([1]), at=i / 2.0)
    st = mon.stats()
    check("2 frames a second: running is reported blind, falls are not",  # needs 5 and 2
          st["blind"] == ["running"], f"rate {st['rate']}, blind {st['blind']}")
    mon = bh.BehaviourMonitor()
    run(mon, [[(1, person(100 + i, 300))] for i in range(100)])
    check("every frame (25 a second): nothing is blind",
          mon.stats()["blind"] == [], f"{mon.stats()['blind']}")


def test_running():
    print("\n1. running")
    mon = bh.BehaviourMonitor(enabled=["running"])
    walk = [[(1, person(100 + 50 * i / FPS, 200))] for i in range(75)]   # 0.5 h/s
    check("a walk (0.5 body heights/s) is not running", not run(mon, walk))
    mon = bh.BehaviourMonitor(enabled=["running"])
    jog = [[(1, person(100 + 300 * i / FPS, 200))] for i in range(75)]   # 3 h/s
    ev = run(mon, jog)
    check("a run (3 body heights/s) is flagged", kinds(ev) == ["running"],
          ev[0].evidence if ev else "nothing")
    check("and flagged once, not every frame", len(ev) == 1, f"{len(ev)} events")
    mon = bh.BehaviourMonitor(enabled=["running"])
    # 3 h/s at half the size. (At 25 px the height floor applies instead: box
    # jitter alone reads as running there — see test_camera_motion.)
    far = [[(1, person(100 + 150 * i / FPS, 200, h=50))] for i in range(75)]
    check("the same speed in body heights is flagged far from the camera",
          kinds(run(mon, far)) == ["running"])
    mon = bh.BehaviourMonitor(enabled=["running"])
    jump = [[(1, person(100 if i < 30 else 400, 200))] for i in range(60)]
    check("a single box jump (tracker glitch) is not running",
          not run(mon, jump))


def test_running_at_the_live_frame_rate():
    # The live app examines 6-10 frames a second; the rule was measured on
    # every frame. The same runner must be flagged at either, and a walker not.
    rng = np.random.default_rng(7)
    for fps in (25, 8, 6):
        for speed, want in ((2.6, True), (1.2, False)):
            mon, ev = bh.BehaviourMonitor(), []
            for i in range(int(3 * fps)):
                b = person(100 + speed * 100 * i / fps + rng.normal(0, 1), 300 + rng.normal(0, 1))
                ev += mon.update(np.array([b]), np.array([1]), at=i / fps)
            check(f"{speed} body heights/s at {fps} frames a second: "
                  f"{'running' if want else 'not running'}", bool(kinds(ev)) == want, kinds(ev))
    # Seen in 4 of the 15 frames of a window at 25 a second: too scattered to judge.
    mon, ev = bh.BehaviourMonitor(), []
    for i in range(75):
        people = [(1, person(100 + 3.0 * 100 * i / FPS, 300))] if i % 4 == 0 else []
        boxes = np.array([b for _, b in people], np.float32).reshape(-1, 4)
        ev += mon.update(boxes, np.array([t for t, _ in people], int), at=i / FPS)
    check("a track seen in one frame of four at 25 a second is not judged", not ev, kinds(ev))


def test_fallen_twitch_is_not_running():
    # After a fall the box on the floor is short and jittery. Divided by its
    # own height that read as 2-3 body heights/s on UR Fall footage.
    mon = bh.BehaviourMonitor(enabled=["running"])
    rng = np.random.default_rng(3)
    frames = ([[(1, person(300, 200, h=150))] for _ in range(50)]
              + [[(1, person(300 + rng.uniform(-5, 5), 260 + rng.uniform(-5, 5), h=55, aspect=0.4))]
                 for _ in range(40)])
    ev = run(mon, frames)
    check("a fallen person twitching on the floor is not running", not ev,
          ev[0].evidence if ev else "")


def test_fall():
    print("\n2. fall")
    mon = bh.BehaviourMonitor(enabled=["fall"])
    frames = [[(1, person(300, 200, h=100, aspect=2.5))] for _ in range(60)]
    frames += [[(1, person(300, 240, h=40, aspect=0.4))] for _ in range(60)]
    ev = run(mon, frames)
    check("upright, then wide and still for 2 s, is a fall",
          kinds(ev) == ["fall"], ev[0].evidence if ev else "nothing")
    mon = bh.BehaviourMonitor(enabled=["fall"])
    stand = [[(1, person(300, 200))] for _ in range(150)]
    check("standing still is not a fall", not run(mon, stand))
    mon = bh.BehaviourMonitor(enabled=["fall"])
    stoop = [[(1, person(300, 200, aspect=2.5 if (i // 10) % 2 else 1.2))]
             for i in range(150)]
    check("bending down and up again is not a fall", not run(mon, stoop))

    # The tracker loses the person as they fall and finds them again lying
    # down, under a new id (UR Fall, fall-01). The fall must survive that.
    mon = bh.BehaviourMonitor(enabled=["fall"])
    fall_id_switch = ([[(1, person(300, 200, h=150))] for _ in range(75)]
                      + [[(1, person(300, 215, h=120, aspect=1.4))] for _ in range(5)]
                      + [[] for _ in range(8)]
                      + [[(2, person(300, 250, h=50, aspect=0.4))] for _ in range(60)])
    ev = run(mon, fall_id_switch)
    check("a fall survives the tracker giving the person a new id",
          kinds(ev) == ["fall"] and ev[0].track_id == 2, ev[0].evidence if ev else "nothing")
    # The same, with fall-01's real boxes: he goes down at the bottom edge of
    # the picture, so his last box is squashed and cut off, and the box he is
    # found in lying down sits higher than its middle.
    mon = bh.BehaviourMonitor(enabled=["fall"])
    descent = [(151, 152, 123, 1.98), (141, 183, 114, 1.67), (138, 195, 90, 1.41), (128, 200, 80, 1.21)]
    fall_01 = ([[(1, person(180, 108, h=143, aspect=2.6))] for _ in range(50)]
               + [[(1, person(*p[:2], h=p[2], aspect=p[3]))] for p in descent for _ in range(3)]
               + [[] for _ in range(7)]
               + [[(2, person(138, 191, h=98, aspect=0.81))] for _ in range(60)])
    ev = run(mon, fall_01)
    check("a fall at the edge of the picture survives a new id",
          kinds(ev) == ["fall"] and ev[0].track_id == 2, ev[0].evidence if ev else "nothing")
    # Someone else standing where a person vanished is not handed their history.
    mon = bh.BehaviourMonitor(enabled=["fall"])
    swap = ([[(1, person(300, 200, h=150))] for _ in range(75)]
            + [[(2, person(305, 200, h=150))] for _ in range(60)])
    run(mon, swap)
    check("an upright newcomer does not inherit a vanished track",
          len(mon._hist[2]) == 60, f"{len(mon._hist[2])} points")
    # Behind a crowd barrier a spectator shows only head and shoulders: a box
    # about as wide as it is tall, which reads as lying down. On the Berlin
    # marathon one was found the moment a runner 730 px tall left the picture
    # in front of it, took over the runner's history and was flagged as
    # running. These are those boxes. Nobody lies down in a box a tenth as
    # long as they stood tall.
    mon = bh.BehaviourMonitor(enabled=["running", "fall"])
    runner = [[(1, np.array([1500 - 80 * i, 284, 1828 - 80 * i, 1014], np.float32))]
              for i in range(19)]                               # ends at x 60-388
    spectator = [[(2, np.array([244, 560, 307, 616], np.float32))] for _ in range(30)]
    ev = run(mon, runner + [[] for _ in range(4)] + spectator)
    check("a head and shoulders where a runner left is not the runner, fallen",
          len(mon._hist[2]) == 30 and not [e for e in ev if e.track_id == 2],
          f"{len(mon._hist[2])} points; flags on it: "
          + "; ".join(e.evidence for e in ev if e.track_id == 2))


def test_loitering():
    print("\n3. loitering")
    mon = bh.BehaviourMonitor(enabled=["loitering"])
    mon.LOITER_SEC = 4.0
    stay = [[(1, person(300 + 5 * np.sin(i / 5), 200))] for i in range(150)]
    ev = run(mon, stay)
    check("staying within a small area past the limit is flagged",
          kinds(ev) == ["loitering"], ev[0].evidence if ev else "nothing")
    mon = bh.BehaviourMonitor(enabled=["loitering"])
    mon.LOITER_SEC = 4.0
    walk = [[(1, person(50 + 4 * i, 200))] for i in range(150)]      # 1 h/s
    check("walking through is not loitering", not run(mon, walk))
    mon = bh.BehaviourMonitor(enabled=["loitering"])
    mon.LOITER_SEC = 4.0
    arrive = ([[(1, person(50 + 4 * i, 200))] for i in range(75)]
              + [[(1, person(350, 200))] for _ in range(150)])
    check("walking in and then standing still is flagged",
          kinds(run(mon, arrive)) == ["loitering"])


def test_counter_flow():
    print("\n4. counter-flow")
    zone = lambda b: "Corridor"
    mon = bh.BehaviourMonitor(enabled=["counter_flow"])
    against = [[(1, person(500 - 100 * i / FPS, 200))] for i in range(60)]
    check("off unless a zone is declared one-way",
          not run(mon, against, zone_of=zone))
    mon = bh.BehaviourMonitor(enabled=["counter_flow"],
                              one_way_zones={"Corridor": (1, 0)})
    check("moving against a one-way zone is flagged",
          kinds(run(mon, against, zone_of=zone)) == ["counter_flow"])
    mon = bh.BehaviourMonitor(enabled=["counter_flow"],
                              one_way_zones={"Corridor": (1, 0)})
    along = [[(1, person(100 + 100 * i / FPS, 200))] for i in range(60)]
    check("moving with it is not", not run(mon, along, zone_of=zone))


def test_tailgating():
    print("\n5. tailgating")
    mon = bh.BehaviourMonitor(enabled=["tailgating"])
    ev = mon.update(np.zeros((0, 4)), None, crossings=[(1, 2, "entry")], at=0.0)
    ev += mon.update(np.zeros((0, 4)), None, crossings=[(2, 2, "entry")], at=0.4)
    check("off unless the gate is declared controlled", not ev)
    mon = bh.BehaviourMonitor(enabled=["tailgating"], controlled_gates=[2])
    ev = mon.update(np.zeros((0, 4)), None, crossings=[(1, 2, "entry")], at=0.0)
    ev += mon.update(np.zeros((0, 4)), None, crossings=[(2, 2, "entry")], at=0.4)
    check("two entries 0.4 s apart through a controlled gate are flagged",
          kinds(ev) == ["tailgating"], ev[0].evidence if ev else "nothing")
    mon = bh.BehaviourMonitor(enabled=["tailgating"], controlled_gates=[2])
    ev = mon.update(np.zeros((0, 4)), None, crossings=[(1, 2, "entry")], at=0.0)
    ev += mon.update(np.zeros((0, 4)), None, crossings=[(2, 2, "entry")], at=3.0)
    check("3 s apart is not", not ev)


def test_intrusion():
    print("\n6. intrusion")
    import zones
    zone = lambda b: "Store room"
    frames = [[(1, person(300, 200))] for _ in range(25)]          # one second
    mon = bh.BehaviourMonitor(enabled=["intrusion"],
                              restricted_zones={"Store room": ("22:00", "06:00")})
    check("inside the restricted hours (02:30) is flagged",
          kinds(run(mon, frames, zone, datetime(2026, 1, 1, 2, 30))) == ["intrusion"])
    mon = bh.BehaviourMonitor(enabled=["intrusion"],
                              restricted_zones={"Store room": ("22:00", "06:00")})
    check("outside them (14:00) is not",
          not run(mon, frames, zone, datetime(2026, 1, 1, 14, 0)))

    # A drawn area, judged by where the feet are. Frame 640x360; the area is
    # the right half of the floor below y = 250.
    area = zones.Area("Store room", [[0.5, 0.69], [1, 0.69], [1, 1], [0.5, 1]])

    def areas_run(boxes, clock=datetime(2026, 1, 1, 2, 30)):
        mon = bh.BehaviourMonitor(enabled=["intrusion"], areas=zones.RestrictedAreas(areas=[area]))
        out = []
        for i, b in enumerate(boxes):
            out += mon.update(np.array([b], np.float32), np.array([1]), at=i / FPS,
                              clock=clock, size=(640, 360))
        return out
    stand = [person(480, 230)] * 25                          # feet at y 280: inside
    ev = areas_run(stand)
    check("feet in a drawn area for a second are flagged", kinds(ev) == ["intrusion"],
          ev[0].evidence if ev else "nothing")
    check("...after half a second, not at once", bool(ev) and ev[0].at >= 0.6)
    check("the event names the area", bool(ev) and ev[0].zone == "Store room")
    front = [person(480, 150)] * 25                          # feet at y 200: in front of it
    check("a body over the area with the feet outside is not", not areas_run(front))
    jump = [person(480, 150)] * 10 + [person(480, 230)] * 3 + [person(480, 150)] * 12
    check("a box jumping in for three frames is not", not areas_run(jump))
    check("an area restricted always is restricted at 14:00 too",
          kinds(areas_run(stand, datetime(2026, 1, 1, 14, 0))) == ["intrusion"])
    area = zones.Area("Yard", [[0.5, 0.69], [1, 0.69], [1, 1], [0.5, 1]], ("22:00", "06:00"))
    check("an area restricted 22:00-06:00 is restricted at 02:30",
          kinds(areas_run(stand)) == ["intrusion"])
    check("...and open at 14:00", not areas_run(stand, datetime(2026, 1, 1, 14, 0)))
    both = zones.RestrictedAreas(areas=[
        zones.Area("A", [[0.5, 0.69], [1, 0.69], [1, 1], [0.5, 1]]),
        zones.Area("B", [[0.7, 0.5], [1, 0.5], [1, 1], [0.7, 1]])])
    check("overlapping areas: a person in both is in both",
          [a.name for a in both.at(person(600, 230), 640, 360)] == ["A", "B"])


def _texture(h=360, w=640, seed=0):
    rng = np.random.default_rng(seed)
    import cv2
    img = (rng.random((h, w)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)


def _shifted(img, dx):
    import cv2
    m = np.float32([[1, 0, dx], [0, 1, 0]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]),
                          borderMode=cv2.BORDER_REFLECT)


def test_camera_motion():
    print("\n7. a moving camera, and people too small to measure")
    base = _texture()
    cam = bh.CameraMotion()
    still = [cam.update(base, None, k / 12.0) for k in range(12)]
    check("a still view is not moving", not any(still))
    cam = bh.CameraMotion()
    pan = [cam.update(_shifted(base, 8 * k), None, k / 12.0) for k in range(12)]
    check("a pan of 8 px per 1/12 s is moving", all(pan[2:]),
          f"last shift {cam.last_shift:.2%} of width")

    # a big, clearly fast person while the camera pans: nothing is flagged
    mon = bh.BehaviourMonitor(enabled=["running"])
    frames = [_shifted(base, 8 * i) for i in range(40)]
    ev = []
    for i in range(40):
        box = person(100 + 300 * i / FPS, 200)
        ev += mon.update(np.array([box]), np.array([1]), frame_id=i,
                         at=i / FPS, frame=frames[i])
    check("no running flag while the camera pans", not ev,
          f"{mon.frames_camera_moving} of {mon.frames_seen} frames gated")

    # the same runner with the camera still is flagged as before
    mon = bh.BehaviourMonitor(enabled=["running"])
    ev = []
    for i in range(40):
        box = person(100 + 300 * i / FPS, 200)
        ev += mon.update(np.array([box]), np.array([1]), frame_id=i,
                         at=i / FPS, frame=base)
    check("the same runner with a still camera is flagged", kinds(ev) == ["running"])

    mon = bh.BehaviourMonitor(enabled=["running"])
    tiny = [[(1, person(100 + 75 * i / FPS, 200, h=25))] for i in range(75)]   # 3 h/s
    check("a 25-px person is too small to judge speed on", not run(mon, tiny))


def test_queue():
    print("\n8. the review queue")
    mon = bh.BehaviourMonitor(enabled=["running"])
    run(mon, [[(1, person(100 + 300 * i / FPS, 200)),
               (2, person(100 + 600 * i / FPS, 300))] for i in range(40)])
    q = mon.pending()
    check("strongest first", len(q) == 2 and q[0].severity >= q[1].severity,
          ", ".join(f"{e.kind} {e.severity:.2f}" for e in q))
    check("a verdict needs an operator name", not mon.review(0, False, ""))
    check("a verdict is recorded", mon.review(0, False, "tester")
          and mon.stats()["reviewed"] == 1)
    check("nothing in the queue claims to be a prediction",
          all(e.to_dict()["is_prediction"] is False for e in mon.queue))


if __name__ == "__main__":
    print("=" * 68)
    print("BEHAVIOUR FLAGS — fire on what they describe, quiet otherwise")
    print("=" * 68)
    test_frame_rate_too_low_is_reported()
    test_running()
    test_running_at_the_live_frame_rate()
    test_fall()
    test_fallen_twitch_is_not_running()
    test_loitering()
    test_counter_flow()
    test_tailgating()
    test_intrusion()
    test_camera_motion()
    test_queue()
    print("\n" + "=" * 68)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: " + ", ".join(FAILURES))
        raise SystemExit(1)
    print("all checks passed")
    raise SystemExit(0)
