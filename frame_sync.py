# -*- coding: utf-8 -*-
"""Show each frame with the boxes found on that frame.

Detection runs behind the picture. At 7-20 detections a second, the newest
result belongs to a frame 1-5 frames older than the newest frame, and the
display used to draw it on the newest frame. People walking move a few pixels
in that time. A marathon runner crossing a 1080p street moves about a body
width. On the Berlin marathon clip, runners 350 px and taller were measured
against a full-resolution reference detection on the frame shown. The box
overlapped the runner by a median IoU of 0.36, and 20% of the runners on
screen had a box around them.

Two things lagged:
- the picture: the result was for an older frame;
- the box itself: the tracker reports its Kalman estimate, which trails a
  runner even on its own frame. On the same frame, the tracker's box scored a
  median IoU of 0.76 and the detector's own box for that person 0.96.

So the picture is held back until the detector has looked at it. Each frame
is drawn with the detector's own boxes from the detections on either side,
interpolated per track. In a simulation on the logged run, that gave a median
IoU of 0.88 with 78% of runners boxed. The hold follows how long detection
actually takes: the 95th percentile of recent waits, never more than
MAX_HOLD_SEC. A frame whose detection comes later than that is drawn with the
newest boxes carried forward by their own velocity.

Only the drawing changes. Counting, behaviour and identity keep using the
tracker's boxes, on which they were measured.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


def _iou_matrix(a, b) -> np.ndarray:
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def detector_boxes(tracked, tracked_conf, detections) -> np.ndarray:
    """The detector's own box for each tracked box, in the same order.

    A track keeps the confidence of the detection it was matched to, so the
    two are paired on that, with overlap breaking ties. A tracked box without
    a detection of its own keeps the tracker's box. So does every box when the
    detections or the confidences are missing.

    detections: rows of x1, y1, x2, y2, confidence[, ...], in the same
    coordinates as `tracked`.
    """
    out = np.asarray(tracked, float).reshape(-1, 4).copy()
    if detections is None or tracked_conf is None or not len(out):
        return out
    det = np.asarray(detections, float)
    conf = np.asarray(tracked_conf, float).reshape(-1)
    if det.ndim != 2 or det.shape[1] < 5 or not len(det) or len(conf) != len(out):
        return out
    ov = _iou_matrix(out, det[:, :4])
    same = np.abs(conf[:, None] - det[None, :, 4]) < 1e-4
    score = np.where(same & (ov > 0.1), ov, 0.0)
    rows, cols = np.unravel_index(np.argsort(-score, axis=None), score.shape)
    used_r, used_c = set(), set()
    for i, j in zip(rows.tolist(), cols.tolist()):
        if score[i, j] <= 0:
            break
        if i in used_r or j in used_c:
            continue
        out[i] = det[j, :4]
        used_r.add(i)
        used_c.add(j)
    return out


@dataclass
class _Det:
    fid: int
    t: float
    boxes: np.ndarray                 # (n, 4), video coordinates
    ids: np.ndarray                   # (n,), -1 for a box with no track
    confs: Optional[np.ndarray]
    heads: List[Point]
    orphans: List[Point]


class FrameSync:
    MAX_HOLD_SEC = 0.6          # the picture is never held back longer than this
    MAX_BUFFER_BYTES = 200 << 20
    WAIT_QUANTILE = 0.95
    HOLD_FRAMES = 2             # a box seen on one side only is drawn this close to it,
                                # moved on by its velocity when it has one
    MAX_CARRY_FRAMES = 12       # a late frame's boxes are carried at most this far
    STILL = 0.004               # body heights per frame: slower than this is not carried

    def __init__(self, fps: float = 25.0, start_hold: float = 0.2,
                 max_hold: Optional[float] = None) -> None:
        self.fps = float(fps) if fps and fps > 0 else 25.0
        if max_hold is not None:
            self.MAX_HOLD_SEC = max(0.0, float(max_hold))
        self.hold = min(float(start_hold), self.MAX_HOLD_SEC)
        self._frames: Deque[Tuple[int, np.ndarray, float]] = deque()
        self._dets: Deque[_Det] = deque(maxlen=48)
        self._pending: Deque[Tuple[int, float]] = deque(maxlen=512)
        self._waits: Deque[float] = deque(maxlen=50)
        self._last_fid: Optional[int] = None
        self.shown = 0
        self.late = 0               # frames shown before any detection at or after them
        self.holds: Deque[float] = deque(maxlen=5000)

    # ── input ────────────────────────────────────────────────────────────
    def reset(self) -> None:
        self._frames.clear()
        self._dets.clear()
        self._pending.clear()
        self._last_fid = None

    def add_frame(self, fid: int, frame: np.ndarray, t: float) -> None:
        """A frame from the player, stamped with when the player released it."""
        fid = int(fid)
        if self._last_fid is not None and not (
                self._last_fid < fid <= self._last_fid + 2 * self.fps):
            self.reset()                       # the video looped or was seeked
        self._last_fid = fid
        self._frames.append((fid, frame, float(t)))
        self._pending.append((fid, float(t)))
        size = int(getattr(frame, "nbytes", 0))
        while len(self._frames) > 1 and size * len(self._frames) > self.MAX_BUFFER_BYTES:
            self._frames.popleft()

    def add_detection(self, fid: int, t: float, boxes, ids=None, confs=None,
                      heads: Sequence[Point] = (), orphans: Sequence[Point] = ()) -> None:
        """A detection result for frame fid, published at time t."""
        if fid is None or self._last_fid is None:
            return
        fid = int(fid)
        if fid > self._last_fid:
            return                             # from before a loop or seek
        if self._dets and fid <= self._dets[-1].fid:
            return
        b = np.asarray(boxes, float).reshape(-1, 4)
        n = len(b)
        i = np.full(n, -1, int) if ids is None else np.asarray(ids).astype(int).reshape(-1)
        if len(i) != n:
            i = np.full(n, -1, int)
        c = None if confs is None else np.asarray(confs, float).reshape(-1)
        if c is not None and len(c) != n:
            c = None
        self._dets.append(_Det(fid, float(t), b, i, c,
                               [(float(x), float(y)) for x, y in (heads or [])],
                               [(float(x), float(y)) for x, y in (orphans or [])]))
        while self._pending and self._pending[0][0] <= fid:
            _, tf = self._pending.popleft()
            self._waits.append(max(0.0, float(t) - tf))
        if self._waits:
            self.hold = min(self.MAX_HOLD_SEC,
                            float(np.quantile(np.fromiter(self._waits, float),
                                              self.WAIT_QUANTILE)))

    # ── output ───────────────────────────────────────────────────────────
    def has_frames(self) -> bool:
        return bool(self._frames)

    def next_frame(self, now: float) -> Optional[Tuple[int, np.ndarray]]:
        """The newest frame due on screen at time `now`, or None if none is due.

        Frames are due `hold` seconds after the player released them, so the
        picture runs at the video's pace, `hold` behind it. A due frame older
        than the newest one is skipped, as a slow display always did."""
        pick = None
        while self._frames and self._frames[0][2] + self.hold <= now:
            pick = self._frames.popleft()
        if pick is None:
            return None
        fid, frame, _ = pick
        self.shown += 1
        self.holds.append(self.hold)
        if not self._dets or self._dets[-1].fid < fid:
            self.late += 1
        return fid, frame

    def boxes_for(self, fid: int):
        """(boxes (n, 4), ids (n,), confs or None) to draw on frame fid."""
        d1, d2 = self._around(int(fid))
        if d1 is not None and d1.fid == fid:
            return d1.boxes.copy(), d1.ids.copy(), _copy(d1.confs)
        if d1 is not None and d2 is not None:
            return self._between(d1, d2, int(fid))
        if d1 is not None:
            return self._carry(d1, int(fid))
        if d2 is not None and d2.fid - fid <= self.HOLD_FRAMES:
            return d2.boxes.copy(), d2.ids.copy(), _copy(d2.confs)
        return np.zeros((0, 4)), np.zeros(0, int), None

    def heads_for(self, fid: int, boxes=None, ids=None) -> Tuple[List[Point], List[Point]]:
        """Head points for frame fid, moved with the body box that holds them.

        boxes/ids: what boxes_for(fid) returned, if already computed."""
        d1, d2 = self._around(int(fid))
        near = min((d for d in (d1, d2) if d is not None),
                   key=lambda d: abs(d.fid - fid), default=None)
        if near is None:
            return [], []
        if boxes is None or ids is None:
            boxes, ids, _ = self.boxes_for(fid)
        where = {int(t): b for t, b in zip(ids, np.asarray(boxes, float).reshape(-1, 4)) if t >= 0}
        heads = []
        for x, y in near.heads:
            dx = dy = 0.0
            for b, t in zip(near.boxes, near.ids):
                if t >= 0 and b[0] <= x <= b[2] and b[1] <= y <= b[3]:
                    now = where.get(int(t))
                    if now is not None:
                        dx = (now[0] + now[2] - b[0] - b[2]) / 2.0
                        dy = (now[1] + now[3] - b[1] - b[3]) / 2.0
                    break
            heads.append((x + dx, y + dy))
        return heads, list(near.orphans)

    def stats(self) -> dict:
        h = np.fromiter(self.holds, float) if self.holds else np.zeros(0)
        return {
            "shown": self.shown,
            "late": self.late,
            "hold_ms_median": float(np.median(h) * 1000) if len(h) else 0.0,
            "hold_ms_p95": float(np.quantile(h, 0.95) * 1000) if len(h) else 0.0,
        }

    # ── internals ────────────────────────────────────────────────────────
    def _around(self, fid: int) -> Tuple[Optional[_Det], Optional[_Det]]:
        """The newest detection at or before fid, and the first one after it."""
        d1 = d2 = None
        for d in reversed(self._dets):
            if d.fid <= fid:
                d1 = d
                break
            d2 = d
        return d1, d2

    def _between(self, d1: _Det, d2: _Det, fid: int):
        w = (fid - d1.fid) / float(d2.fid - d1.fid)
        nearer_1 = (fid - d1.fid) <= (d2.fid - fid)
        at2 = {int(t): k for k, t in enumerate(d2.ids) if t >= 0}
        boxes, ids, confs = [], [], []
        paired = set()
        for k, t in enumerate(d1.ids.tolist()):
            if t >= 0 and t in at2:
                j = at2[t]
                boxes.append((1 - w) * d1.boxes[k] + w * d2.boxes[j])
                src, idx = (d1, k) if nearer_1 else (d2, j)
                paired.add(t)
            elif nearer_1 and fid - d1.fid <= self.HOLD_FRAMES:
                boxes.append(self._moved(d1, k, t, fid - d1.fid))
                src, idx = d1, k
            else:
                continue
            ids.append(t)
            confs.append(src.confs[idx] if src.confs is not None else np.nan)
        if not nearer_1 and d2.fid - fid <= self.HOLD_FRAMES:
            for j, t in enumerate(d2.ids.tolist()):
                if t in paired:
                    continue
                boxes.append(d2.boxes[j].copy())
                ids.append(t)
                confs.append(d2.confs[j] if d2.confs is not None else np.nan)
        if not boxes:
            return np.zeros((0, 4)), np.zeros(0, int), None
        return np.asarray(boxes, float), np.asarray(ids, int), np.asarray(confs, float)

    def _carry(self, d1: _Det, fid: int):
        lag = fid - d1.fid
        boxes = np.asarray([self._moved(d1, k, t, lag) for k, t in enumerate(d1.ids.tolist())],
                           float).reshape(-1, 4)
        return boxes, d1.ids.copy(), _copy(d1.confs)

    def _moved(self, d1: _Det, k: int, t: int, lag: int) -> np.ndarray:
        """Box k of d1 carried `lag` frames on by its own velocity, if it moves."""
        box = d1.boxes[k].copy()
        if t < 0 or not 0 < lag <= self.MAX_CARRY_FRAMES:
            return box
        v = self._velocity(d1, k, t)
        if v is None or np.hypot(v[0], v[1]) < self.STILL * max(box[3] - box[1], 1.0):
            return box
        return box + (v[0] * lag, v[1] * lag, v[0] * lag, v[1] * lag)

    def _velocity(self, d1: _Det, k: int, t: int) -> Optional[Tuple[float, float]]:
        """Pixels per frame of track t, from the detection before d1 that has it."""
        older = False
        for d in reversed(self._dets):
            if d is d1:
                older = True
                continue
            if not older:
                continue
            if d1.fid - d.fid > self.MAX_CARRY_FRAMES:
                return None
            hit = np.flatnonzero(d.ids == t)
            if len(hit):
                a, b = d.boxes[hit[0]], d1.boxes[k]
                n = float(d1.fid - d.fid)
                return ((b[0] + b[2] - a[0] - a[2]) / 2.0 / n,
                        (b[1] + b[3] - a[1] - a[3]) / 2.0 / n)
        return None


def _copy(a: Optional[np.ndarray]) -> Optional[np.ndarray]:
    return None if a is None else a.copy()
