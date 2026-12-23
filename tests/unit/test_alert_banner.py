"""The banner of a watchlist alarm: what is on it can be read, whatever is behind."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import alerts  # noqa: E402


def _drawn(journey, size=(1280, 720)):
    w, h = size
    frame = np.full((h, w, 3), 255, np.uint8)
    alert = alerts.Alert("DEMO", "w1", "reid+clothing", 2.6, 7, journey=journey)
    return alerts.draw_alert_banner(frame, alert), max(96, int(h * 0.17))


def test_the_route_can_be_read_over_a_white_picture():
    # It was written straight over the panel's numbers, and neither could be read.
    for size in ((1280, 720), (1920, 1080), (640, 360)):
        frame, bh = _drawn("Gate 1 entry  |  Near end", size)
        fs = size[0] / 1280
        strip = frame[bh + 3:bh + int(28 * fs), :int(100 * fs)]
        assert np.median(strip) < 60                       # the strip
        assert (strip[..., 2] > 150).mean() > 0.01         # and the text on it


def test_nothing_under_the_banner_without_a_route():
    frame, bh = _drawn("")
    assert (frame[bh + 3:] == 255).all()
