"""Journeys: a signature of another kind must not break a person's journey."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import journey  # noqa: E402

BOX = np.array([100, 100, 150, 250], np.float32)


def test_a_signature_of_another_length_is_ignored_not_raised():
    jt = journey.JourneyTracker()
    clothing = np.full(384, 0.05, np.float32)
    uid = jt.observe(1, BOX, 0, signature=clothing, at=0.0)
    # The same person then gets a 512-value vector. Blending it used to raise
    # "operands could not be broadcast together", inside the identity pass.
    jt.observe(1, BOX, 1, signature=np.ones(512, np.float32), at=0.04)
    person = jt.person(uid)
    assert person.signature.shape == (384,)
    assert np.allclose(person.signature, clothing)


def test_signatures_of_the_same_kind_are_blended():
    jt = journey.JourneyTracker()
    uid = jt.observe(1, BOX, 0, signature=np.zeros(384, np.float32), at=0.0)
    jt.observe(1, BOX, 1, signature=np.ones(384, np.float32), at=0.04)
    assert np.allclose(jt.person(uid).signature, 0.1)


def test_an_alarm_tells_the_route_so_far():
    # The banner said "still inside, or lost" of somebody standing in the picture.
    person = journey.Person(uid=1)
    person.events.append(journey.Event("gate", "Gate 1 entry", 1.0))
    assert person.summary(so_far=True) == "Gate 1 entry"
    assert person.summary().endswith("still inside, or lost")
    person.events.append(journey.Event("gate", "Gate 2 exit", 9.0))
    assert person.summary(so_far=True) == person.summary() == "Gate 1 entry  |  Gate 2 exit"
