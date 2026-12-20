"""Site settings read from the environment: zones, the crowd threshold."""
import pytest


def test_zones_default_when_unset(cm):
    default = {"Hall": (0.0, 0.0, 1.0, 1.0)}
    assert cm._zones_from_env("", default) == default
    assert cm._zones_from_env("   ", default) == default


def test_zones_from_json(cm):
    z = cm._zones_from_env('{"Left": [0, 0.3, 0.5, 1], "Right": [0.5, 0.3, 1, 1]}', {})
    assert z == {"Left": (0.0, 0.3, 0.5, 1.0), "Right": (0.5, 0.3, 1.0, 1.0)}


def test_empty_object_means_no_zones(cm):
    assert cm._zones_from_env("{}", {"Hall": (0.0, 0.0, 1.0, 1.0)}) == {}


@pytest.mark.parametrize("raw", [
    "not json",
    "[0, 0, 1, 1]",                    # not an object
    '{"A": [0, 0, 1]}',                # three numbers
    '{"A": "abcd"}',                   # not numbers
    '{"A": [0.5, 0, 0.2, 1]}',         # x1 > x2
    '{"A": [0, 0, 1, 2]}',             # outside the frame
    '{"A": [0, 0, 640, 360]}',         # pixels instead of fractions
])
def test_malformed_zones_stop_with_a_message(cm, raw):
    with pytest.raises(ValueError, match="CROWD_MASTER_ZONES"):
        cm._zones_from_env(raw, {})


def test_crowd_threshold_default_when_unset(cm):
    assert cm._crowd_threshold_from_env("", 15) == 15
    assert cm._crowd_threshold_from_env("  ", 15) == 15


def test_crowd_threshold_from_env(cm):
    assert cm._crowd_threshold_from_env("60", 15) == 60
    assert cm._crowd_threshold_from_env(" 1 ", 15) == 1


@pytest.mark.parametrize("raw", ["many", "12.5", "0", "-3"])
def test_malformed_crowd_threshold_stops_with_a_message(cm, raw):
    with pytest.raises(ValueError, match="CROWD_MASTER_CROWD_THRESHOLD"):
        cm._crowd_threshold_from_env(raw, 15)
