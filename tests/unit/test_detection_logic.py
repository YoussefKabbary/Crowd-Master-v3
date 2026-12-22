"""The logic around the networks: sizes, NMS, fusion, adaptive settings."""
import queue
import threading
import time
from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Boxes


# ── yolo_kw / infer_size ────────────────────────────────────────────
@pytest.mark.parametrize("asked, sent", [(960, 960), (1000, 1024), (33, 64), (1, 32)])
def test_yolo_kw_rounds_up_to_the_stride(cm, asked, sent):
    assert cm.yolo_kw(cm.Config(), asked)["imgsz"] == sent


def test_yolo_kw_defaults_to_config(cm):
    cfg = cm.Config()
    cfg.IMGSZ, cfg.USE_FP16 = 640, False
    assert cm.yolo_kw(cfg) == {"imgsz": 640, "quantize": None}
    cfg.USE_FP16 = True
    assert cm.yolo_kw(cfg)["quantize"] == 16


@pytest.mark.parametrize("frame, size", [
    ((1280, 720), (960, 540)),     # 16:9 unchanged from the old fixed size
    ((640, 480), (960, 720)),      # 4:3 no longer squashed
    ((1080, 1920), (540, 960)),    # portrait phone video
    ((960, 540), (960, 540)),
])
def test_infer_size_keeps_aspect_ratio(cm, frame, size):
    assert cm.infer_size(*frame, 960) == size


# ── NMS and overlap ─────────────────────────────────────────────────
def test_nms_keeps_the_stronger_of_two_overlapping_boxes(cm):
    boxes = np.array([[0, 0, 100, 200], [5, 5, 105, 205]], dtype=np.float32)
    keep = cm.SlicedInference._nms(boxes, np.array([0.6, 0.9]), 0.45)
    assert keep.tolist() == [1]


def test_nms_keeps_people_who_do_not_overlap(cm):
    # The old cv2.dnn.NMSBoxes call read xyxy as xywh and dropped these.
    boxes = np.array([[i * 50, 0, i * 50 + 40, 100] for i in range(20)], dtype=np.float32)
    scores = np.linspace(0.3, 0.9, 20)
    assert len(cm.SlicedInference._nms(boxes, scores, 0.45)) == 20


def test_nms_keeps_the_weakest_detection_if_it_is_alone(cm):
    boxes = np.array([[0, 0, 40, 100], [500, 0, 540, 100]], dtype=np.float32)
    assert len(cm.SlicedInference._nms(boxes, np.array([0.9, 0.12]), 0.45)) == 2


def test_nms_of_nothing(cm):
    assert len(cm.SlicedInference._nms(np.zeros((0, 4)), np.zeros(0))) == 0


def test_overlaps_any(cm):
    tracked = np.array([[0, 0, 100, 200]], dtype=np.float32)
    cand = np.array([[2, 2, 102, 202], [400, 0, 500, 200]], dtype=np.float32)
    mask = cm.DetectionWorker._overlaps_any(cand, tracked, 0.45)
    assert mask.tolist() == [True, False]
    assert cm.DetectionWorker._overlaps_any(cand, np.zeros((0, 4)), 0.45).tolist() == [False, False]


# ── Fusion, density, confidence ─────────────────────────────────────
def test_fusion_matches_heads_to_bodies_and_counts_orphans(cm):
    fusion = cm.DetectionFusion(dist_thresh=55)
    bodies = np.array([[100, 100, 160, 300]], dtype=np.float32)
    heads = [(130, 120),          # inside the body's top: same person
             (600, 100)]          # nobody's head: an occluded extra person
    final, orphans, avg = fusion.fuse(bodies, np.array([0.8]), heads, 2, 1)
    assert orphans == [(600, 100)]
    assert final == 2
    assert avg == pytest.approx(0.8)


def test_fusion_without_bodies_counts_heads(cm):
    final, orphans, _ = cm.DetectionFusion().fuse(np.zeros((0, 4)), None, [(1, 1), (50, 50)], 2, 0)
    assert final == 2 and len(orphans) == 2


def test_density_is_ignored_below_a_dense_crowd(cm):
    est = cm.DensityEstimator(crowd_thr=15)
    busy = np.random.default_rng(0).integers(0, 255, (180, 320), dtype=np.uint8)
    assert est.estimate(busy, 7) == 7
    assert len(est._history) == 0          # edge pass skipped


def test_density_can_only_raise_a_dense_count(cm):
    est = cm.DensityEstimator(crowd_thr=15)
    busy = np.random.default_rng(0).integers(0, 255, (540, 960), dtype=np.uint8)
    assert est.estimate(busy, 40) >= 40


def test_adaptive_confidence_drops_only_for_crowds(cm):
    ac = cm.AdaptiveConfidence(base=0.25)
    assert ac.update(2, 1280 * 720) == 0.25
    for _ in range(30):
        c = ac.update(250, 1280 * 720)
    assert c < 0.25


# ── Adaptive network size ───────────────────────────────────────────
@pytest.fixture
def worker(cm):
    """A DetectionWorker with only what _adapt_imgsz reads (no models)."""
    w = object.__new__(cm.DetectionWorker)
    w.cfg = cm.Config()
    w.cfg.IMGSZ, w.cfg.IMGSZ_MIN, w.cfg.TARGET_FPS = 960, 320, 25
    w._imgsz = 960
    w._net_ms = deque(maxlen=8)
    return w


def feed(worker, ms, n=8):
    for _ in range(n):
        worker._net_ms.append(ms)
    worker._adapt_imgsz()


def test_a_slow_network_is_stepped_down(worker):
    feed(worker, 60.0)                 # 16.7 fps < 0.8 * 25
    assert worker._imgsz == 928
    assert len(worker._net_ms) == 0  # the new size is judged on its own frames


def test_no_change_until_the_window_is_full(worker):
    feed(worker, 60.0, n=7)
    assert worker._imgsz == 960


def test_a_fast_network_steps_back_up_but_not_past_imgsz(worker):
    worker._imgsz = 640
    feed(worker, 20.0)                 # 50 fps
    assert worker._imgsz == 704
    worker._imgsz = 928
    feed(worker, 20.0)
    assert worker._imgsz == 960


def test_never_below_the_floor(worker):
    worker._imgsz = 320
    feed(worker, 500.0)
    assert worker._imgsz == 320


def test_target_fps_zero_disables_it(worker):
    worker.cfg.TARGET_FPS = 0
    feed(worker, 500.0)
    assert worker._imgsz == 960


def test_after_the_card_ran_out_of_memory_it_stays_smaller_for_a_while(worker, cm, monkeypatch):
    # The networks are fast enough for the full size, so it was back at the
    # size that had just failed within two seconds.
    now = [1000.0]
    monkeypatch.setattr(cm.time, "monotonic", lambda: now[0])
    worker._shrink_for_memory()
    assert worker._imgsz == 832
    for _ in range(5):
        feed(worker, 20.0)
    assert worker._imgsz == 832
    feed(worker, 60.0)                 # it still steps down, and back up to there
    assert worker._imgsz == 800
    feed(worker, 20.0)
    assert worker._imgsz == 832
    now[0] += worker.MEMORY_HOLD_SEC + 1
    feed(worker, 20.0)
    assert worker._imgsz == 896


# ── What the networks are given, and what the size is judged by ─────
class FakeBody:
    """Stands in for the tracked model: one person, id 7, in the coordinates
    of whatever picture it is handed."""

    def __init__(self, ms=10.0):
        self.ms, self.seen = ms, []
        self.callbacks = {"on_predict_postprocess_end": []}

    def track(self, frame, **kw):
        self.seen.append((frame.shape[:2], kw["imgsz"]))
        h, w = frame.shape[:2]
        box = [0.25 * w, 0.20 * h, 0.35 * w, 0.80 * h]
        det = SimpleNamespace(boxes=Boxes(torch.tensor([[v + 4 for v in box] + [0.9, 0.0]]), (h, w)))
        for f in self.callbacks["on_predict_postprocess_end"]:
            f(SimpleNamespace(results=[det]))
        return [SimpleNamespace(boxes=Boxes(torch.tensor([box + [7.0, 0.9, 0.0]]), (h, w)),
                                speed={"preprocess": 1.0, "inference": self.ms, "postprocess": 1.0})]


class FakeHead:
    last_pose, last_ms = None, 5.0

    def __init__(self):
        self.seen, self._tracks = [], []

    def detect(self, frame, use_tta=False, imgsz=None, scale=(1.0, 1.0)):
        self.seen.append((frame.shape[:2], imgsz, scale))
        return [], 0


@pytest.fixture
def whole(cm):
    """A real DetectionWorker around two stand-ins for the networks."""
    cfg = cm.Config()
    cfg.IMGSZ, cfg.IMGSZ_MIN, cfg.TARGET_FPS, cfg.USE_SLICED = 640, 320, 25, False
    return cm.DetectionWorker(
        queue.Queue(1), cm.DetectionResult(), FakeBody(), FakeHead(),
        cm.DetectionFusion(cfg.FUSION_DIST), cm.SlicedInference(),
        cm.DensityEstimator(cfg.CROWD_THRESHOLD), cm.AdaptiveConfidence(cfg.BODY_CONF_BASE),
        cm.GateManager(cfg), cm.NullOnlineLearner(), cfg, 1080)


FRAME = np.zeros((1080, 1920, 3), np.uint8)


def test_both_networks_get_the_frame_as_the_camera_gave_it(whole):
    # Both used to get it shrunk to 960 px and shrank that again: a man on a
    # bench, seen from behind, was found in 16% of the pictures instead of 96%.
    whole._process(0, FRAME)
    assert whole.body_yolo.seen == [((1080, 1920), 640)]
    assert whole.head_det.seen == [((1080, 1920), 640, (2.0, 2.0))]


def test_a_person_is_where_the_network_saw_them(whole):
    whole._process(0, FRAME)
    box = [0.25 * 1920, 0.20 * 1080, 0.35 * 1920, 0.80 * 1080]
    assert np.allclose(whole.result.body_boxes[0], box, atol=0.01)
    assert whole.result.body_ids.tolist() == [7]
    drawn = whole.result.detections_since(0)[0]["boxes"][0]     # the detector's own box
    assert np.allclose(drawn, [v + 4 for v in box], atol=0.01)


def test_identity_gets_people_and_poses_in_the_same_picture(whole):
    pose, got = (np.zeros((1, 4)), np.zeros((1, 17, 2)), None), {}
    whole.head_det.last_pose = pose                       # in the frame it was given: the whole one
    whole.identity_sup = SimpleNamespace(process=lambda f, bo, ids, **k: got.update(k, frame=f, bo=bo) or {})
    whole._process(0, FRAME)
    assert got["frame"] is FRAME and got["pose"] is pose and "pose_scale" not in got
    assert np.allclose(got["bo"][0], [0.25 * 1920, 0.20 * 1080, 0.35 * 1920, 0.80 * 1080], atol=0.01)


def test_a_head_detector_that_does_not_time_itself(whole):
    # tests/measure_accuracy.py --no-heads runs the worker with such a one.
    whole.head_det = SimpleNamespace(detect=lambda *a, **k: ([], 0), _tracks=[])
    whole._process(0, FRAME)
    assert whole.result.body_ids.tolist() == [7] and list(whole._net_ms) == [10.0]


def test_other_work_in_a_pass_does_not_shrink_the_network(whole):
    # Identity, behaviour and left objects share the pass. On a busy laptop
    # they took the input from 640 to 320 px in ten seconds, for no speed.
    whole.identity_sup = SimpleNamespace(process=lambda *a, **k: time.sleep(0.06) or {})
    for i in range(10):
        whole._process(i, FRAME)
    assert np.mean(list(whole._infer_times)) > 55 and whole._imgsz == 640


def test_a_slow_network_does_shrink_it(whole):
    whole.body_yolo.ms = 100.0
    for i in range(9):
        whole._process(i, FRAME)
    assert whole._imgsz == 608 and whole.body_yolo.seen[-1][1] == 608


def test_the_time_of_the_network_alone(cm):
    assert cm.network_ms([SimpleNamespace(speed={"inference": 12.5})]) == 12.5
    for unknown in ([], None, [SimpleNamespace()], [SimpleNamespace(speed={"inference": None})]):
        assert cm.network_ms(unknown) == 0.0


# ── Head tracker (no model: detections are injected) ────────────────
@pytest.fixture
def heads(cm):
    h = object.__new__(cm.HeadDetector)
    h.persist_frames = 6
    h._tracks = []
    h._MATCH_DIST = 50
    h._MIN_CONF_GHOST = 0.15
    h.frames = []
    h._detect_raw = lambda frame, imgsz=None: h.frames.pop(0)
    return h


def test_a_head_missed_for_a_few_frames_is_kept(heads):
    heads.frames = [[(100, 100, 0.9)]] + [[]] * 6
    counts = [heads.detect(None)[1] for _ in range(7)]
    assert counts == [1] * 7


def test_a_head_gone_for_good_is_dropped(heads):
    heads.frames = [[(100, 100, 0.9)]] + [[]] * 7
    counts = [heads.detect(None)[1] for _ in range(8)]
    assert counts[-1] == 0


def test_a_moving_head_keeps_one_track(heads):
    heads.frames = [[(100 + 10 * i, 100, 0.9)] for i in range(10)]
    counts = [heads.detect(None)[1] for _ in range(10)]
    assert max(counts) == 1


def test_heads_are_followed_in_the_shrunk_coordinates(heads):
    # 80 px a frame on a 1920 px picture is 40 of the 960 px one: within reach.
    heads.frames = [[(100 + 80 * i, 200, 0.9)] for i in range(4)]
    out = [heads.detect(None, scale=(2.0, 2.0)) for _ in range(4)]
    assert out[0] == ([(50, 100)], 1) and max(n for _, n in out) == 1


# ── What is worked out beside the networks, and the heat map ─────────
def test_what_needs_only_the_picture_is_ready_when_its_stage_starts(whole):
    calls = []

    def note(what, back=None):
        def go(*a, **k):
            calls.append((what, threading.current_thread().name.split("_")[0]))
            return back
        return go
    whole.behaviour = SimpleNamespace(
        camera=SimpleNamespace(look=note("motion")), set_time=lambda t: None, update=note("behaviour", []),
        stats=lambda: {"counts": {}}, flagged_tracks=dict, queue=[])
    whole.identity_sup = SimpleNamespace(look=note("colours"), process=note("identity", {}))
    whole._process(0, FRAME)
    assert [c[0] for c in calls] == ["motion", "colours", "identity", "behaviour"]
    assert calls[0][1] == calls[1][1] == "Look" and "Look" not in (calls[2][1], calls[3][1])


def test_a_look_ahead_that_fails_does_not_stop_the_pass(whole):
    whole.identity_sup = SimpleNamespace(process=lambda *a, **k: {})        # and nothing to look with
    whole._process(0, FRAME)
    assert whole.result.body_ids.tolist() == [7]


def test_the_view_moves_or_not_whether_looked_at_ahead_or_not():
    from behaviour import CameraMotion
    rng = np.random.default_rng(3)
    street = cv2.GaussianBlur(rng.integers(0, 255, (400, 900, 3), np.uint8), (0, 0), 2)
    at = [0] * 6 + [12 * k for k in range(1, 9)] + [96] * 12                # still, a pan, still again
    pictures = [street[20:380, x:x + 640].copy() for x in at]
    plain, ahead, said = CameraMotion(), CameraMotion(), []
    for k, pic in enumerate(pictures):
        t, box = k * 0.1, [[100 + 9 * k, 60, 170 + 9 * k, 300]]             # somebody walking through it
        ahead.look(pic, t)
        said.append(plain.update(pic, box, t))
        assert ahead.update(pic, box, t) == said[-1] and ahead.last_shift == plain.last_shift
    assert said[:6] == [False] * 6 and said[7:14] == [True] * 7 and not said[-1]
    ahead.look(pictures[0], 9.0)                                            # another picture came instead
    assert ahead.update(pictures[-1], box, 9.0) == plain.update(pictures[-1], box, 9.0)
    assert ahead.last_shift == plain.last_shift


def test_the_colours_of_a_picture_are_worked_out_once(monkeypatch):
    import identity
    made = []
    monkeypatch.setattr(identity, "_SceneStats", lambda f: made.append(f) or SimpleNamespace(gains=lambda b: None))
    clothing = identity.ClothingBackend()
    clothing.look(FRAME)
    clothing.gains(FRAME, [0, 0, 9, 9])
    clothing.gains(FRAME, [9, 9, 20, 20])
    assert len(made) == 1
    clothing.gains(FRAME.copy(), [0, 0, 9, 9])
    assert len(made) == 2


def test_the_heat_is_where_the_people_are(cm):
    heat = cm.CrowdHeatmap(1920, 1080, 0.96, 69)
    for _ in range(5):
        heat.update([(480, 270), (1919, 1079), (0, 0)])                     # and right in the corners
    out = heat.render(np.zeros((1080, 1920, 3), np.uint8))
    ys, xs = np.nonzero(out[100:500, 200:900].max(axis=2) > 0)
    assert abs(xs.mean() + 200 - 480) < 4 and abs(ys.mean() + 100 - 270) < 4
    assert 80 < xs.max() - xs.min() < 140                                   # about the radius each way
    assert heat.render(np.zeros((1440, 2560, 3), np.uint8)).shape == (1440, 2560, 3)


# ── The stats panel: drawn four times a second, not at every change ──
@pytest.fixture
def panel(cm, monkeypatch):
    now, hud = [100.0], cm.HudRenderer()
    monkeypatch.setattr(cm.time, "monotonic", lambda: now[0])
    hud._draw = lambda snap, *a: ("panel", snap.final_count)
    snap = SimpleNamespace(final_count=4, drift_score=0.0, status="NORMAL", crowd_thr=15, anomalies=[])

    def show(wait=0.0, **change):
        now[0] += wait
        vars(snap).update(change)
        return hud.render(snap, None, "", False, 1.0)[1]
    return SimpleNamespace(show=show, hud=hud, now=now)


def test_a_number_waits_for_its_turn_and_an_alarm_does_not(panel):
    assert panel.show() == 4
    assert panel.show(0.1, final_count=5) == 4
    assert panel.show(0.2) == 5
    assert panel.show(0.1, final_count=6, anomalies=["RUNNING"]) == 6      # may last one tick
    assert panel.show(0.1, final_count=7, status="CROWDED") == 7


def test_the_panel_says_when_the_networks_get_less(cm, monkeypatch):
    # The log said it and the screen did not: ten minutes at a smaller size, unseen.
    said = []

    class Pen:
        def __init__(self, image):
            pass

        def text(self, xy, words, **kw):
            said.append(words)

        def textlength(self, words, **kw):
            return 10

        def line(self, *a, **kw):
            pass
        rectangle = line
    from PIL import ImageDraw
    monkeypatch.setattr(ImageDraw, "Draw", Pen)
    gates = SimpleNamespace(gates=[], total_entry=0, total_exit=0)

    def panel_of(**change):
        said.clear()
        snap = cm.DetectionResult().snapshot()
        vars(snap).update(change)
        assert cm.HudRenderer().render(snap, gates, "", False, 1.0) is not None
        return set(said)
    assert not {"Input size", "GPU memory low"} & panel_of()
    assert {"Input size", "480 px"} <= panel_of(input_px=480)
    assert {"GPU memory low", "512 px"} <= panel_of(input_px=512, gpu_memory_low=True)


def test_the_panel_catches_up_when_the_picture_stands_still(panel):
    # Paused just after somebody crossed: nothing drew the panel again.
    panel.show()
    panel.show(0.1, final_count=5)
    assert not panel.hud.behind()          # frames may still be coming
    panel.now[0] += 0.5
    assert panel.hud.behind() and panel.show() == 5
    panel.now[0] += 5.0
    assert not panel.hud.behind()          # once is enough
