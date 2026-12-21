"""Two cameras sharing a folder: a flag at one is looked for at the other.

No GPU and no models: people are random vectors, each look one of them plus a
little noise, and both cameras run in this process, one after the other, the
way recordings are played on a single machine.
"""

import json

import numpy as np

import handover as ho

RNG = np.random.default_rng(7)
PEOPLE = {k: RNG.normal(size=64) for k in range(10)}


def look_of(who, spacing=100):
    """A look function for a camera whose person i stands in box i."""
    def look(frame, box):
        v = PEOPLE[who[int(box[0]) // spacing]] + RNG.normal(scale=0.35, size=64)
        return {"reid": v / np.linalg.norm(v), "clothing_wb": v / np.linalg.norm(v)}
    return look


def camera(tmp_path, name, who, start, spacing=100, **kw):
    kw.setdefault("live", False)
    return ho.HandOver(str(tmp_path / "site"), name, look=look_of(who, spacing), start=start,
                       threaded=False, data_dir=str(tmp_path / name), **kw)


def frames(cam, n_people, seconds, t0=0.0, fps=8, spacing=100):
    frame = np.zeros((360, 1280, 3), np.uint8)
    frame[:] = 90
    boxes = np.array([[spacing * i + 10, 100, spacing * i + 70, 300] for i in range(n_people)],
                     np.float32)
    ids = np.arange(1, n_people + 1)
    for k in range(int(seconds * fps)):
        cam.update(frame, boxes, ids, t0 + k / fps)
        cam.board.turn()


def test_a_flag_is_handed_on_and_only_the_right_person_put_forward(tmp_path):
    a = camera(tmp_path, "gate", who=[3, 1, 2], start=1_000_000.0, to=["hall"])
    frames(a, 3, 2.0)
    case = a.flag("intrusion", track=1, evidence="feet in Store room for 0.8 s")
    assert case
    frames(a, 3, 3.0, t0=2.0)                      # still in view: more looks go out
    a.stop()

    b = camera(tmp_path, "hall", who=[5, 6, 3, 7, 8], start=1_000_020.0)
    frames(b, 5, 3.0)
    b.board.turn()
    assert [c.id for c in b.looking_for()] == [case]
    shown = b.card()
    assert shown is not None
    c, s = shown
    assert s.person == "t3"                        # the third box here is person 3
    assert sum(1 for x in c.sightings.values() if x.camera == "hall") == 1
    assert b.tracks()[3][0].startswith("looks like gate")
    b.stop()


def test_the_first_camera_hears_the_answer(tmp_path):
    a = camera(tmp_path, "gate", who=[4], start=2_000_000.0)
    frames(a, 1, 2.0)
    case = a.flag("running", track=1, evidence="2.4 body heights/s")
    a.board.turn()
    b = camera(tmp_path, "hall", who=[9, 4], start=2_000_010.0)
    frames(b, 2, 3.0)
    _, s = b.card()
    assert b.decide(case, s.id, True, operator="") is False     # nobody's name: no decision
    assert b.decide(case, s.id, True, operator="Mona")
    b.board.turn()
    a._t = 30.0                                    # gate's clock moves past hall's notices
    a.board.turn()
    got = a.book.cases[case].sightings[s.id]
    assert got.same is True and got.operator == "Mona"
    # Confirmed at the hall: the gate is one of the places to look again.
    assert a.book.cases[case].wanted_at("gate")


def test_a_false_alarm_stops_the_search_everywhere(tmp_path):
    a = camera(tmp_path, "gate", who=[2], start=3_000_000.0)
    frames(a, 1, 2.0)
    case = a.flag("loitering", track=1, evidence="60 s within 0.4 body heights")
    assert a.judge(case, right=False, operator="Mona")
    a.board.turn()
    b = camera(tmp_path, "hall", who=[2], start=3_000_005.0)
    frames(b, 1, 2.0)
    assert b.looking_for() == [] and b.card() is None


def test_one_of_two_flags_wrong_keeps_the_other(tmp_path):
    a = camera(tmp_path, "gate", who=[2], start=3_500_000.0)
    frames(a, 1, 2.0)
    case = a.flag("loitering", track=1)
    a.flag("intrusion", track=1)
    a.judge(case, right=False, operator="Mona", kind="loitering")
    assert a.book.cases[case].kinds == ["intrusion"] and not a.book.cases[case].closed


def test_nobody_is_looked_for_after_the_window(tmp_path):
    a = camera(tmp_path, "gate", who=[1], start=4_000_000.0)
    frames(a, 1, 2.0)
    a.flag("fall", track=1)
    a.board.turn()
    b = camera(tmp_path, "hall", who=[1], start=4_000_000.0 + 400, window_sec=300)
    frames(b, 1, 2.0)
    assert b.looking_for() == [] and b.card() is None


def test_a_camera_that_is_not_next_does_not_look(tmp_path):
    a = camera(tmp_path, "gate", who=[1], start=5_000_000.0, to=["hall"])
    frames(a, 1, 2.0)
    a.flag("running", track=1)
    a.board.turn()
    c = camera(tmp_path, "car_park", who=[1], start=5_000_010.0)
    frames(c, 1, 2.0)
    assert c.looking_for() == []


def test_notices_are_read_line_by_line_and_bad_lines_skipped(tmp_path):
    a = camera(tmp_path, "gate", who=[1], start=6_000_000.0)
    frames(a, 1, 2.0)
    case = a.flag("running", track=1)
    a.board.turn()
    with open(a.board.file, "a", encoding="utf-8") as f:
        f.write("not json\n")
        f.write(json.dumps({"id": "x1", "type": "close", "case": case, "camera": "gate",
                            "at": 6_000_001.0, "operator": "Ali"})[:30])    # half a line
    b = camera(tmp_path, "hall", who=[1], start=6_000_002.0)
    b.board.turn()
    assert case in b.book.cases and not b.book.cases[case].closed


def test_a_second_process_with_the_same_name_gets_another(tmp_path):
    a = ho.SiteBoard(str(tmp_path / "site"), "gate", clock=lambda: 0.0, on_message=lambda m: True)
    a._beat()
    b = ho.SiteBoard(str(tmp_path / "site"), "gate", clock=lambda: 0.0, on_message=lambda m: True)
    assert a.camera == "gate" and b.camera == "gate-2"


def test_who_stood_by_a_spot(tmp_path):
    a = camera(tmp_path, "gate", who=[1, 2, 3], start=7_000_000.0, spacing=400)
    frames(a, 3, 2.0, spacing=400)
    bag = [480.0, 270.0, 520.0, 300.0]             # at the feet of the second, a step away
    assert a.who_was_at(bag, t=1.0) == "t2"
    assert a.who_was_at(bag, t=60.0) == ""         # nobody was there then
    assert a.who_was_at([0, 0, 1280, 360], t=1.0) == ""      # all three: it says nobody


def test_vectors_survive_the_folder():
    v = {"reid": np.random.default_rng(1).normal(size=512).astype(np.float32)}
    v["reid"] /= np.linalg.norm(v["reid"])
    back = ho.unpack(json.loads(json.dumps(ho.pack(v))))
    assert abs(float(back["reid"] @ v["reid"]) - 1.0) < 1e-3


def test_a_card_drawn_before_its_picture_is_on_disk_is_drawn_again(tmp_path):
    """This camera's pictures reach the shared folder a moment after the card
    can be shown. A card drawn in between kept an empty picture for good."""
    from PIL import ImageFont
    a = camera(tmp_path, "gate", who=[3, 1, 2], start=1_000_000.0, to=["hall"])
    frames(a, 3, 2.0)
    a.flag("intrusion", track=1, evidence="feet in Store room for 0.8 s")
    frames(a, 3, 3.0, t0=2.0)
    a.stop()
    b = camera(tmp_path, "hall", who=[5, 6, 3, 7, 8], start=1_000_020.0)
    frames(b, 5, 3.0)
    c, s = b.card()
    here = b.board.folder / s.picture
    assert s.picture and here.exists()
    kept = here.read_bytes()
    here.unlink()                                  # as it is before the writer gets to it
    b._pictures.clear()

    view = ho.HandOverView(lambda weight, size: ImageFont.load_default())
    frame = np.zeros((720, 1280, 3), np.uint8)
    view.draw(frame, b)
    empty = view._cache["card"][1].copy()
    here.write_bytes(kept)
    view.draw(frame, b)
    assert not np.array_equal(view._cache["card"][1], empty)
    b.stop()
