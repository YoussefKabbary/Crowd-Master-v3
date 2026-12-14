"""Site settings read from the environment: zones."""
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
