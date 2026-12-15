"""Embedding fingerprints: references and calibrations made by another version
of a method are noticed instead of trusted (identity.embedding_probes).

Only the clothing method is used, so no model is loaded and these run on a
machine with no GPU and no downloaded weights.
"""
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import identity as idn                                       # noqa: E402

LOG = logging.getLogger("test_probes")


def _engine(data_dir):
    return idn.IdentityEngine(str(data_dir), device="cpu", enable_face=False,
                              enable_reid=False, enable_gait=False, logger=LOG)


def _enrolled(data_dir):
    img, box, _ = idn.probe_scene()
    eng = _engine(data_dir)
    eng.enrol_from_frame("p1", "TEST", img, box)
    return eng


def _swapped_probe(key):
    img, box, _ = idn.probe_scene()
    cloth = idn.ClothingBackend()
    vec = cloth.embed(img[..., ::-1].copy(), box) if key == "clothing" else \
        cloth.embed_balanced(img[..., ::-1].copy(), box)
    return [float(v) for v in vec]


def test_the_probe_scene_is_fixed_and_shows_a_channel_swap():
    a, b = idn.probe_scene(), idn.probe_scene()
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    img, box, _ = a
    p = idn.embedding_probes({"clothing": idn.ClothingBackend()})
    assert set(p) == {"clothing", "clothing_wb"}
    assert idn.probe_matches(p["clothing"], p["clothing"])
    assert not idn.probe_matches(_swapped_probe("clothing"), p["clothing"])


def test_the_clothing_fingerprint_matches_the_shipped_one():
    # The built-in thresholds were measured with this clothing code; on any
    # platform it must still produce the same embedding of the probe scene.
    ref = idn.builtin_probes()
    now = idn.embedding_probes({"clothing": idn.ClothingBackend()})
    for k in ("clothing", "clothing_wb"):
        assert idn.probe_matches(ref[k], now[k]), k


def test_enrolment_records_the_fingerprint():
    with tempfile.TemporaryDirectory() as d:
        eng = _enrolled(d)
        entry = eng.watchlist["p1"]
        for k in ("clothing", "clothing_wb"):
            assert idn.probe_matches(entry.probes[k], eng.probes[k])
        saved = json.loads((Path(d) / "watchlist.json").read_text(encoding="utf-8"))
        assert set(saved[0]["probes"]) == {"clothing", "clothing_wb"}


def test_a_reference_made_another_way_is_set_aside(caplog):
    with tempfile.TemporaryDirectory() as d:
        _enrolled(d)
        path = Path(d) / "watchlist.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc[0]["probes"]["clothing"] = _swapped_probe("clothing")
        path.write_text(json.dumps(doc), encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="test_probes"):
            eng = _engine(d)
        entry = eng.watchlist["p1"]
        assert entry.vectors("clothing") == []          # set aside
        assert len(entry.vectors("clothing_wb")) == 1   # still made the same way
        assert "Enrol the person again" in caplog.text
        # set aside, not deleted: the file keeps it until it is replaced
        assert json.loads(path.read_text(encoding="utf-8"))[0]["embeddings"]["clothing"]


def test_enrolling_again_replaces_a_reference_made_another_way():
    with tempfile.TemporaryDirectory() as d:
        _enrolled(d)
        path = Path(d) / "watchlist.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc[0]["probes"]["clothing"] = _swapped_probe("clothing")
        doc[0]["embeddings"]["clothing"] *= 3            # three stale references
        path.write_text(json.dumps(doc), encoding="utf-8")
        eng = _engine(d)
        img, box, _ = idn.probe_scene()
        eng.enrol_from_frame("p1", "TEST", img, box)
        entry = eng.watchlist["p1"]
        assert len(entry.vectors("clothing")) == 1       # the stale three are gone
        assert len(entry.vectors("clothing_wb")) == 2    # same way: kept and added to
        assert idn.probe_matches(entry.probes["clothing"], eng.probes["clothing"])


def test_an_entry_from_before_fingerprints_still_matches_but_is_reported(caplog):
    with tempfile.TemporaryDirectory() as d:
        _enrolled(d)
        path = Path(d) / "watchlist.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        del doc[0]["probes"]
        path.write_text(json.dumps(doc), encoding="utf-8")
        with caplog.at_level(logging.INFO, logger="test_probes"):
            eng = _engine(d)
        assert len(eng.watchlist["p1"].vectors("clothing")) == 1
        assert "cannot be checked" in caplog.text


def test_a_calibration_measured_another_way_is_ignored():
    with tempfile.TemporaryDirectory() as d:
        good = idn.embedding_probes({"clothing": idn.ClothingBackend()})
        cal = Path(d) / "identity_calibration.json"
        cal.write_text(json.dumps({"thresholds": {"fused": 9.9},
                                   "probes": {"clothing": _swapped_probe("clothing")}}),
                       encoding="utf-8")
        builtin = idn.IdentityEngine.TRACKLET_THRESHOLDS["fused"]
        assert _engine(d).tracklet_thresholds["fused"] == builtin
        cal.write_text(json.dumps({"thresholds": {"fused": 9.9},
                                   "probes": {k: v.tolist() for k, v in good.items()}}),
                       encoding="utf-8")
        assert _engine(d).tracklet_thresholds["fused"] == 9.9


def test_ultralytics_may_not_install_packages_at_runtime():
    assert os.environ.get("YOLO_AUTOINSTALL", "").lower() in ("false", "true")
    if os.environ["YOLO_AUTOINSTALL"].lower() == "false":
        try:
            import ultralytics.utils.checks as checks
        except ImportError:
            return
        idn.no_runtime_installs()        # also covers ultralytics imported first
        assert checks.AUTOINSTALL is False


def test_white_balance_once_per_frame_equals_once_per_person():
    # ClothingBackend.gains reads the frame once for everyone in it; it must
    # give each person exactly what scene_gains gives them alone.
    img, _, _ = idn.probe_scene()
    frame = np.ascontiguousarray(np.vstack([img, img[::-1]]))        # 720 x 640
    rng = np.random.default_rng(3)
    boxes = [np.array(b, np.float32) for b in
             ([0, 0, 60, 150], [600, 600, 640, 720], [-4, -2, 40, 90], [0, 0, 630, 710])]
    boxes += [np.array([x, y, x + w, y + 2.5 * w], np.float32)
              for x, y, w in rng.uniform([0, 0, 10], [600, 600, 120], (60, 3))]
    cloth = idn.ClothingBackend()
    for b in boxes:
        a, c = idn.ClothingBackend.scene_gains(frame, b), cloth.gains(frame, b)
        assert (a is None) == (c is None)
        if a is not None:
            np.testing.assert_allclose(a, c, atol=1e-5)
    assert cloth._scene[0] is frame          # one pass, kept for the frame
