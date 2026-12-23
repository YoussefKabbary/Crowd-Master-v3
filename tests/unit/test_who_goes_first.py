"""Who is compared with the watchlist first, when there are more people than places.

No models: everybody is a vector, and the clock is the test's own.
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import identity as idn                                       # noqa: E402

FRAME = np.zeros((720, 1280, 3), np.uint8)
STEP = 3                       # 25 frames a second, one in three examined


def _vec(who, cos):
    """A look whose cosine with the wanted person's (axis 0) is `cos`."""
    v = np.zeros(64, np.float32)
    v[0], v[1 + who] = cos, np.sqrt(1.0 - cos * cos)
    return v


class _Looks(idn.Backend):
    """The left edge of a box says who stands there."""

    def __init__(self, looks):
        self.available, self.looks = True, looks

    def embed(self, frame, box):
        return self.looks[int(box[0])]

    embed_balanced = embed


class _Journeys:
    def observe(self, tid, *a, **k):
        return tid

    def person(self, uid):
        return None

    def on_match(self, *a):
        return 0


@pytest.fixture
def street(monkeypatch):
    """street({who: (clothes, body)}) -> a supervisor, and walk(seconds, people)."""
    now = [100.0]
    monkeypatch.setattr(idn, "time", SimpleNamespace(
        monotonic=lambda: now[0], time=lambda: now[0], strftime=lambda *a: ""))

    def build(people):
        engine = idn.IdentityEngine(tempfile.mkdtemp(prefix="cm_first_"), device="cpu",
                                    enable_face=False, enable_reid=False,
                                    enable_clothing=False, enable_gait=False)
        engine.backends["clothing"] = _Looks({w: _vec(w, c) for w, (c, _) in people.items()})
        engine.backends["reid"] = _Looks({w: _vec(w, r) for w, (_, r) in people.items()})
        entry = idn.WatchlistEntry(person_id="w", label="WANTED")
        for kind in ("clothing", "clothing_wb", "reid"):
            entry.add_embedding(kind, _vec(0, 1.0))
        engine.watchlist["w"] = entry
        decided = []
        decide = engine.decide_tracklet
        engine.decide_tracklet = lambda tid, *a: (decided.append(tid), decide(tid, *a))[1]
        sup = idn.IdentitySupervisor(engine, journey=_Journeys(), video_fps=25.0)
        frame = [0]

        def walk(seconds, here):
            boxes = np.array([[w, 100, w + 60, 300] for w in here], np.float32)
            for _ in range(int(round(seconds * 25 / STEP))):
                sup.process(FRAME, boxes, np.array(here), frame_id=frame[0])
                frame[0] += STEP
                now[0] += STEP / 25
        return sup, walk, decided
    return build


def test_whoever_looks_like_the_wanted_one_does_not_wait_in_line(street):
    # Regression: twenty others stood before her, and only a few can be compared
    # at once. She could walk out of the picture before her second turn: played
    # eight times, the same street raised the alarm in four.
    people = {w: (0.3, 0.3) for w in range(1, 21)}
    people[21] = (1.0, 1.0)
    sup, walk, decided = street(people)
    walk(2.0, list(people))
    assert 21 in decided
    assert [c.track_id for c in sup.engine.candidates] == [21]


def test_many_look_alikes_do_not_keep_the_others_waiting(street):
    # Dressed alike, built differently: worth comparing first, and no match.
    alike, others = list(range(1, 11)), list(range(11, 15))
    people = {**{w: (0.8, 0.3) for w in alike}, **{w: (0.3, 0.3) for w in others}}
    sup, walk, decided = street(people)
    walk(8.0, list(people))
    assert set(others) <= set(decided)
    assert sum(w in alike for w in decided) > sum(w in others for w in decided)
    assert not sup.engine.candidates                 # going first decides nothing


def test_whoever_left_does_not_hold_a_place(street):
    first, second = [1, 2, 3], [4, 5, 6]
    assert len(first) == len(second) == idn.IdentitySupervisor.MAX_BURSTS
    sup, walk, _ = street({w: (0.3, 0.3) for w in range(1, 10)})
    walk(1.5, [9])                                   # checks saved up meanwhile
    walk(0.12, first)
    assert set(first) <= set(sup._bursts)
    walk(0.48, second)                               # the first gone, their second not over
    assert set(second) <= set(sup._bursts)


def test_likeness_follows_the_list(street):
    sup, _, _ = street({1: (0.3, 0.3)})
    engine, wanted, other = sup.engine, _vec(0, 1.0), _vec(9, 0.0)
    assert engine.likeness(wanted) > 2.0 > sup.ALIKE > engine.likeness(other)
    assert engine.likeness(None) == float("-inf")
    # another person in place of the first, with as many pictures
    del engine.watchlist["w"]
    entry = idn.WatchlistEntry(person_id="x", label="ANOTHER")
    entry.add_embedding("clothing_wb", other)
    engine.watchlist["x"] = entry
    assert engine.likeness(other) > 2.0 > sup.ALIKE > engine.likeness(wanted)
    # an entry with nothing to compare clothing with puts nobody first
    engine.watchlist["x"] = idn.WatchlistEntry(person_id="x", label="FACE ONLY")
    assert engine.likeness(other) == float("-inf")
