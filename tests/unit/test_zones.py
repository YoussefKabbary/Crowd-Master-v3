"""Restricted areas: the polygon, the file, and drawing one with the mouse."""

import json
from datetime import datetime

import cv2
import numpy as np
import pytest

import zones

L_SHAPE = [[0.1, 0.1], [0.6, 0.1], [0.6, 0.4], [0.3, 0.4], [0.3, 0.9], [0.1, 0.9]]


def test_inside_an_l_shaped_area():
    a = zones.Area("L", L_SHAPE)
    assert a.contains(0.2, 0.8)            # the foot of the L
    assert a.contains(0.5, 0.2)            # its arm
    assert not a.contains(0.5, 0.7)        # the corner it leaves out
    assert not a.contains(0.9, 0.9)


def test_feet_not_centre():
    rs = zones.RestrictedAreas(areas=[zones.Area("floor", [[0, 0.8], [1, 0.8], [1, 1], [0, 1]])])
    standing_in = [100, 200, 140, 300]      # 640x320 frame: feet at y 300 (0.94)
    above = [100, 100, 140, 200]            # feet at y 200 (0.62)
    assert [a.name for a in rs.at(standing_in, 640, 320)] == ["floor"]
    assert rs.at(above, 640, 320) == []


def test_hours():
    night = zones.Area("yard", L_SHAPE, ("22:00", "06:00"))
    day = zones.Area("office", L_SHAPE, ("09:00", "17:00"))
    always = zones.Area("vault", L_SHAPE)
    at = lambda h, m=0: datetime(2026, 3, 1, h, m)
    assert night.restricted(at(23)) and night.restricted(at(2)) and not night.restricted(at(12))
    assert day.restricted(at(9)) and not day.restricted(at(17)) and not day.restricted(at(8, 59))
    assert always.restricted(at(12)) and always.hours() == "always"


def test_bad_areas_are_refused():
    with pytest.raises(ValueError):
        zones.Area("two corners", [[0, 0], [1, 1]])
    with pytest.raises(ValueError):
        zones.Area("pixels", [[0, 0], [640, 0], [640, 360]])     # fractions, not pixels
    with pytest.raises(ValueError):
        zones.Area("hours", L_SHAPE, ("10pm", "6am"))


def test_saved_and_read_back(tmp_path):
    path = tmp_path / "restricted_areas.json"
    rs = zones.RestrictedAreas(str(path))
    rs.start_drawing(scale=0.5, size=(1280, 720))   # shown at half size
    for x, y in [(64, 36), (320, 36), (320, 180), (64, 180)]:
        rs.mouse(cv2.EVENT_LBUTTONDOWN, x, y)
    rs.mouse(cv2.EVENT_LBUTTONDOWN, 64, 180)        # a double click adds nothing
    rs.key(8)                                       # Backspace: take the last back
    rs.mouse(cv2.EVENT_LBUTTONDOWN, 64, 180)
    area = rs.key(13, name="Store room", closed=("22:00", "06:00"))
    assert area is not None and len(area.points) == 4
    np.testing.assert_allclose(area.points[2], [0.5, 0.5], atol=1e-3)
    again = zones.RestrictedAreas(str(path))
    assert [(a.name, a.closed) for a in again.areas] == [("Store room", ("22:00", "06:00"))]
    assert json.loads(path.read_text())[0]["points"][0] == [0.1, 0.1]


def test_escape_and_too_few_corners(tmp_path):
    rs = zones.RestrictedAreas(str(tmp_path / "a.json"))
    rs.start_drawing(1.0, (100, 100))
    rs.mouse(cv2.EVENT_LBUTTONDOWN, 10, 10)
    rs.key(27)
    assert rs.drawing is None and rs.areas == []
    rs.start_drawing(1.0, (100, 100))
    rs.mouse(cv2.EVENT_LBUTTONDOWN, 10, 10)
    rs.mouse(cv2.EVENT_LBUTTONDOWN, 50, 10)
    assert rs.key(13) is None and rs.areas == []


def test_a_broken_file_is_an_error_not_no_areas(tmp_path):
    path = tmp_path / "restricted_areas.json"
    path.write_text("[{\"name\": \"x\", \"points\": [[0, 0]]}]")
    with pytest.raises(ValueError):
        zones.RestrictedAreas(str(path))


def test_the_older_rectangles():
    out = zones.from_rectangles({"Store room": [0.6, 0.4, 0.95, 0.9]},
                                {"Store room": ["22:00", "06:00"]})
    assert out[0].contains(0.8, 0.6) and not out[0].contains(0.5, 0.6)
    with pytest.raises(ValueError):
        zones.from_rectangles({}, {"Store room": ["22:00", "06:00"]})


def test_drawn_on_the_frame():
    rs = zones.RestrictedAreas(areas=[zones.Area("vault", [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9]])])
    frame = np.zeros((200, 200, 3), np.uint8)
    rs.draw(frame, datetime(2026, 1, 1, 12), occupied=["vault"])
    assert frame[170, 170, 2] > frame[170, 170, 0]      # reddish inside
    assert not frame[20:80, 20:80].any()                 # nothing far from it


def test_the_name_of_an_area_can_be_read():
    # On a strip of its own and written once: OpenCV 5 spaces thick letters
    # wider, so a thick dark copy underneath made it unreadable. In the top
    # right corner it moves in, whole.
    def letters(x0):
        rs = zones.RestrictedAreas(areas=[zones.Area("vault", [[x0, 0.0], [x0 + 0.1, 0.0], [x0 + 0.1, 0.4]])])
        frame = np.zeros((360, 640, 3), np.uint8)
        rs.draw(frame, datetime(2026, 1, 1, 12))
        ys, xs = np.nonzero(frame[..., 0] > 100)         # white on red
        return frame[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    middle, corner = letters(0.3), letters(0.9)
    assert np.array_equal(middle, corner)
    assert (middle[..., 2] > 100).all()                  # no black in it
