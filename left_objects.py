# -*- coding: utf-8 -*-
"""Things left behind: not there before, lying still, nobody by them.

The detector cannot be asked for "a bag" and be done. In the CAVIAR lobby a
left backpack is 16x22 pixels, and YOLOv8s names it in none of the frames it
lies there, at twice its usual input size in 4%. What a fixed camera can tell
at any size is that a piece of the floor looks different from before and has
stayed that way. So this looks for that first, and asks the detector only at
the end, on a close-up, what the thing is.

Every half second, for every pixel no person stands on:

  * "was" is what the place looked like before;
  * a colour that is not "was", seen again and again, is a new look;
  * a patch of pixels with a new look is something that came and stayed.

A patch becomes a left object when all of these hold:

  * it is the size of something a person carries, measured in the height of
    the people seen standing near that spot;
  * somebody was there when it appeared. Nothing walks in by itself: this is
    what drops a patch of sunlight and a door that stayed open;
  * it stands out from the floor more than the floor did from itself, so
    something came. Where something was taken away it is the other way round;
  * nobody has been standing by it for LEFT_SEC. Somebody walking past does
    not count as being with it, and somebody who stops does;
  * looked at close up, it is not a person or a vehicle.

It knows nothing about whose it is. "Standing by it" is anybody, because
tracker ids in a crowd live a second or two, too short to say who brought it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class LeftObject:
    box: List[float]                # in the frame's own pixels
    since: float                    # when it appeared, seconds
    alone_since: float              # when somebody last stood by it
    size: float                     # its longer side, in body heights
    name: str = ""                  # what the detector calls it, if anything
    name_conf: float = 0.0
    flagged_at: Optional[float] = None
    seen_at: float = 0.0            # last sample that found it
    look_again: float = -1e9        # not before this time (the close-up said no)
    work_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    why_not: str = ""               # the rule that keeps it from being flagged


class LeftObjects:
    """One per camera. Feed it frames; it returns what was left behind."""

    LEFT_SEC = 30.0                 # alone this long (PETS 2006's definition)
    WIDTH = 640                     # work on a copy at most this wide
    SAMPLE_SEC = 0.5
    # How different a colour must be, 0-255, in its most different channel.
    TOL = 22
    SETTLE = 6                      # samples a new look must be seen (3 s)
    KEEP = 16                       # it survives being hidden for KEEP - SETTLE
    WARMUP_SEC = 8.0                # learn what the place looks like first
    # Longer side, in body heights of people near that spot: a handbag is 0.15,
    # a large suitcase with its handle up 0.6.
    MIN_SIZE, MAX_SIZE = 0.15, 0.65
    MAX_ASPECT = 2.6                # longer than that: a door's edge, a pole
    # When it would be flagged its shape is judged again, with room to change:
    # the person setting a thing down often hides part of it when it is found
    # (ABODA's instrument case: 0.85 body heights and 2.9 times as long as
    # high once uncovered). A patch that grew into a shadow or a moved chair
    # (1.1 to 2.6 body heights in ABODA) or shrank to a fleck (0.06) is not.
    GROW, SHRINK, STRETCH = 1.6, 0.6, 1.4
    MIN_PX = 6                      # shorter side, on the working copy
    # Somebody was within this of it when it appeared, and "by it" later.
    REACH = 0.6
    NEAR_X, NEAR_Y = 1.5, 0.75      # depth is foreshortened in the picture
    BROUGHT_SEC = 4.0
    STILL_IOU = 0.5                 # a person's box against a second before
    # Its outline against what was there. The two left objects in CAVIAR: 2.3
    # and 2.9 times as sharp. Sunlight through a window, a lift's panel, dead
    # leaves: 0.8 to 1.6.
    EDGE_MIN, EDGE_RATIO = 6.0, 1.8
    ABSORB_SEC = 60.0               # a change that is no object joins the place
    LOST_SEC = 4.0

    PERSON_NAMES = {"person"}
    VEHICLES = {"car", "truck", "bus", "train", "motorcycle", "bicycle",
                "boat", "airplane"}
    BAGS = {"backpack", "handbag", "suitcase"}

    def __init__(self, left_sec: Optional[float] = None,
                 look: Optional[Callable[[np.ndarray], Sequence[Tuple[str, float, Sequence[float]]]]] = None):
        if left_sec is not None:
            self.LEFT_SEC = float(left_sec)
        self.look = look
        self.objects: List[LeftObject] = []
        self._people: deque = deque(maxlen=4000)    # (foot x, foot y, long side)
        self._seen: deque = deque()                 # (t, boxes) of recent frames
        self._stir: deque = deque(maxlen=24)        # (t, moving pixels) of recent samples
        self.reset()

    # ── state ────────────────────────────────────────────────
    def reset(self) -> None:
        """Forget what the place looks like (the view changed, or time did)."""
        self._was = None
        self._t_start: Optional[float] = None
        self._t_last = -1e9
        self._seen.clear()
        self._stir.clear()
        self.objects = []

    def present(self) -> List[LeftObject]:
        """Flagged objects that are still there, for drawing."""
        return [o for o in self.objects if o.flagged_at is not None]

    # ── per frame ────────────────────────────────────────────
    def update(self, frame: np.ndarray, boxes, t: float,
               moving: bool = False) -> List[LeftObject]:
        """Feed one frame and its person boxes. Returns newly flagged objects."""
        import cv2
        if t < self._t_last or (self._seen and t < self._seen[-1][0]):
            self.reset()                            # the clock restarted
        boxes = np.asarray(boxes if boxes is not None else [], np.float32).reshape(-1, 4)
        self._seen.append((t, boxes))
        while self._seen and t - self._seen[0][0] > 20.0:
            self._seen.popleft()
        if moving or t - self._t_last < self.SAMPLE_SEC * 0.98:
            return []
        self._t_last = t

        h, w = frame.shape[:2]
        s = min(1.0, self.WIDTH / float(w))
        size = (int(round(w * s)), int(round(h * s)))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if s < 1 else frame
        if small.ndim == 2:
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        v = cv2.GaussianBlur(small, (3, 3), 0)
        people = boxes * s
        for x1, y1, x2, y2 in boxes:
            self._people.append(((x1 + x2) / 2, float(y2), float(max(y2 - y1, x2 - x1))))

        if self._was is None or self._was.shape[:2] != v.shape[:2]:
            self._start(v, t)
        free = self._free(v.shape[:2], people)
        v = self._same_light(v, free)
        warm = t - self._t_start < self.WARMUP_SEC
        self._learn(v, free, t, warm)
        if warm:
            return []
        if self._view_changed(free):
            self._start(v, t)
            return []
        return self._find(frame, v, free, boxes, s, t)

    # ── what the place looks like ────────────────────────────
    def _start(self, v, t) -> None:
        hw = v.shape[:2]
        self._was = v.astype(np.float32)
        self._known = np.zeros(hw, bool)
        self._new = v.astype(np.float32)
        self._count = np.zeros(hw, np.int16)
        self._since = np.full(hw, t, np.float32)
        self._t_start = t
        self.objects = []

    @staticmethod
    def _free(hw, people) -> np.ndarray:
        """Pixels no person covers. A little wider than the box: hair, a
        swinging arm, the shadow at the feet."""
        free = np.ones(hw, bool)
        for x1, y1, x2, y2 in people:
            mx, my = 0.12 * (x2 - x1) + 1, 0.06 * (y2 - y1) + 1
            free[max(0, int(y1 - my)):max(0, int(y2 + my) + 1),
                 max(0, int(x1 - mx)):max(0, int(x2 + mx) + 1)] = False
        return free

    def _same_light(self, v, free) -> np.ndarray:
        """Undo a change of exposure over the whole picture."""
        ok = (free & self._known)[::4, ::4]
        if ok.sum() < 200:
            return v
        a = v[::4, ::4][ok].astype(np.float32)
        b = self._was[::4, ::4][ok]
        gain = np.clip(np.median(b, axis=0) / np.maximum(np.median(a, axis=0), 1.0), 0.5, 2.0)
        if np.abs(gain - 1.0).max() < 0.01:
            return v
        return np.clip(v.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    def _learn(self, v, free, t, warm) -> None:
        vf = v.astype(np.float32)
        fresh = free & ~self._known
        self._was[fresh] = vf[fresh]
        self._known |= fresh
        same = free & (np.abs(vf - self._was).max(axis=2) <= self.TOL)
        again = free & ~same & (self._count > 0) & (np.abs(vf - self._new).max(axis=2) <= self.TOL)
        other = free & ~same & ~again
        self._stir.append((t, other | ~free))
        c = self._count
        c[same] = np.maximum(c[same] - 2, 0)
        c[again] = np.minimum(c[again] + 1, self.KEEP)
        c[other] = np.maximum(c[other] - 1, 0)
        start = other & (c == 0)
        self._new[start] = vf[start]
        self._since[start] = t
        c[start] = 1
        # Daylight moves slowly; follow it.
        self._was[same] += 0.05 * (vf[same] - self._was[same])
        self._new[again] += 0.1 * (vf[again] - self._new[again])
        if warm:                                    # still learning: no change yet
            self._absorb(c >= self.SETTLE)

    def _absorb(self, where) -> None:
        self._was[where] = self._new[where]
        self._count[where] = 0

    def _view_changed(self, free) -> bool:
        """Half the picture new at once: the camera was turned, or the lights
        went out. Start again rather than call it all objects."""
        seen = free & self._known
        n = int(seen.sum())
        return n > 0 and float((self._count >= self.SETTLE)[seen].mean()) > 0.4

    # ── what came and stayed ─────────────────────────────────
    def _height_at(self, x: float, y: float) -> Optional[float]:
        """How tall people are who stand near this spot, in pixels."""
        if len(self._people) < 5:
            return None
        p = np.asarray(self._people, np.float32)
        d = np.hypot(p[:, 0] - x, p[:, 1] - y)
        return float(np.median(p[np.argsort(d)[:40], 2]))

    def _find(self, frame, v, free, boxes, s, t) -> List[LeftObject]:
        import cv2
        mask = (self._count >= self.SETTLE).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
        n, label, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        found = []
        for k in range(1, n):
            x, y, bw, bh, area = (int(q) for q in stats[k])
            if min(bw, bh) < self.MIN_PX or area < 0.35 * bw * bh:
                continue
            part = label[y:y + bh, x:x + bw] == k
            box = [x / s, y / s, (x + bw) / s, (y + bh) / s]
            tall = self._height_at((box[0] + box[2]) / 2, box[3])
            size = max(bw, bh) / s / tall if tall else 0.0
            since = float(np.median(self._since[y:y + bh, x:x + bw][part & (self._count[y:y + bh, x:x + bw] > 0)])
                          if (part & (self._count[y:y + bh, x:x + bw] > 0)).any() else t)
            found.append((x, y, bw, bh, part, box, tall, size, since))

        new: List[LeftObject] = []
        kept: List[LeftObject] = []
        used = set()
        for x, y, bw, bh, part, box, tall, size, since in found:
            obj = next((o for i, o in enumerate(self.objects)
                        if i not in used and _overlap(o.work_box, (x, y, x + bw, y + bh)) >= 0.4), None)
            if obj is None:
                why = self._not_an_object(x, y, bw, bh, part, box, tall, size, since)
                if why:
                    if t - since > self.ABSORB_SEC:
                        sub = np.zeros(mask.shape, bool)
                        sub[y:y + bh, x:x + bw] = part
                        self._absorb(sub)
                    continue
                obj = LeftObject(box=box, since=since, alone_since=since, size=size)
            else:
                used.add(self.objects.index(obj))
            obj.box, obj.work_box, obj.seen_at, obj.size = box, (x, y, x + bw, y + bh), t, size
            if self._attended(box, tall or 1.0, boxes, t):
                obj.alone_since = t
            kept.append(obj)
            if obj.flagged_at is None and t - max(obj.since, obj.alone_since) >= self.LEFT_SEC \
                    and t >= obj.look_again:
                # Its shape is judged again as it is now (GROW, SHRINK, STRETCH).
                obj.why_not = self._misshapen(bw, bh, size, again=True)
                if obj.why_not:
                    continue
                if self._close_up_says_no(frame, obj):
                    obj.look_again = t + 5.0
                    continue
                obj.flagged_at = t
                new.append(obj)
        for i, o in enumerate(self.objects):        # hidden for a moment, or gone
            if i not in used and o not in kept:
                x1, y1, x2, y2 = o.work_box
                hidden = not free[y1:y2, x1:x2].any()
                if hidden or t - o.seen_at <= self.LOST_SEC:
                    kept.append(o)
        self.objects = kept
        return new

    def _misshapen(self, bw, bh, size, again: bool = False) -> str:
        small, big, thin = ((self.MIN_SIZE * self.SHRINK, self.MAX_SIZE * self.GROW,
                             self.MAX_ASPECT * self.STRETCH) if again else
                            (self.MIN_SIZE, self.MAX_SIZE, self.MAX_ASPECT))
        if size < small:
            return "too small"
        if size > big:
            return "too big"
        if max(bw, bh) > thin * min(bw, bh):
            return "too thin"
        return ""

    def _not_an_object(self, x, y, bw, bh, part, box, tall, size, since) -> str:
        if not tall:
            return "no people seen yet"
        why = self._misshapen(bw, bh, size)
        if why:
            return why
        if not (self._brought(box, tall, since) or self._stirred(x, y, bw, bh, part, since)):
            return "nobody was there"
        came, was = self._edges(x, y, bw, bh, part)
        if came < self.EDGE_MIN or came < self.EDGE_RATIO * was:
            return "nothing came"
        return ""

    def _brought(self, box, tall, since) -> bool:
        reach = self.REACH * tall
        for at, people in self._seen:
            if not since - self.BROUGHT_SEC <= at <= since + 1.0:
                continue
            for p in people:
                if (p[0] - reach <= box[2] and p[2] + reach >= box[0]
                        and p[1] - reach <= box[3] and p[3] + reach >= box[1]):
                    return True
        return False

    def _stirred(self, x, y, bw, bh, part, since) -> bool:
        """Something bigger than it moved around it as it appeared. The
        detector misses people who bend down, or who are seen from above; what
        they do to the picture it cannot miss."""
        hh, ww = self._count.shape
        m = int(1.5 * max(bw, bh))
        y0, y1, x0, x1 = max(0, y - m), min(hh, y + bh + m), max(0, x - m), min(ww, x + bw + m)
        for at, moving in self._stir:
            if since - self.BROUGHT_SEC <= at <= since + 0.5:
                around = int(moving[y0:y1, x0:x1].sum()) - int(moving[y:y + bh, x:x + bw].sum())
                if around >= 1.5 * part.sum():
                    return True
        return False

    def _edges(self, x, y, bw, bh, part) -> Tuple[float, float]:
        """How sharply the patch's outline stands out, now and before."""
        import cv2
        hh, ww = self._count.shape
        m = 3
        y0, y1, x0, x1 = max(0, y - m), min(hh, y + bh + m), max(0, x - m), min(ww, x + bw + m)
        full = np.zeros((y1 - y0, x1 - x0), np.uint8)
        full[y - y0:y - y0 + bh, x - x0:x - x0 + bw] = part
        ring = (cv2.dilate(full, np.ones((3, 3), np.uint8)) - cv2.erode(full, np.ones((3, 3), np.uint8))) > 0
        was = self._was[y0:y1, x0:x1]
        now = np.where((full > 0)[..., None], self._new[y0:y1, x0:x1], was)

        def edge(img):
            g = img.mean(axis=2).astype(np.float32)
            gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
            return float(np.mean(np.hypot(gx, gy)[ring]) / 4.0) if ring.any() else 0.0
        return edge(now), edge(was)

    # ── is somebody with it ──────────────────────────────────
    def _attended(self, box, tall, people, t) -> bool:
        """Somebody is standing by it: near, and not just walking past."""
        before = next((b for at, b in reversed(self._seen) if t - at >= 1.0), None)
        cx = (box[0] + box[2]) / 2
        for p in people:
            px, py = (p[0] + p[2]) / 2, p[3]
            dx = max(0.0, abs(px - cx) - (box[2] - box[0]) / 2 - (p[2] - p[0]) / 2)
            dy = abs(py - box[3])
            if (dx / (self.NEAR_X * tall)) ** 2 + (dy / (self.NEAR_Y * tall)) ** 2 > 1.0:
                continue
            if before is None or any(_iou(p, b) >= self.STILL_IOU for b in before):
                return True
        return False

    # ── a closer look before saying anything ─────────────────
    def _close_up_says_no(self, frame, obj: LeftObject) -> bool:
        """Ask the detector what it is, on a crop at full resolution. It is
        kept when the detector has no name for it: that is most left objects."""
        if self.look is None:
            return False
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = obj.box
        side = max(3.0 * max(x2 - x1, y2 - y1), 96.0)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        crop = frame[b:int(min(h, cy + side / 2)), a:int(min(w, cx + side / 2))]
        if crop.size == 0:
            return False
        best: Dict[str, float] = {}
        for name, conf, q in self.look(crop):
            there = (q[0] + a, q[1] + b, q[2] + a, q[3] + b)
            if _covered(obj.box, there) >= 0.5:
                best[name] = max(best.get(name, 0.0), float(conf))
        for name, conf in best.items():
            if name in self.PERSON_NAMES | self.VEHICLES and conf >= 0.35:
                obj.why_not = name
                return True
        bags = [(c, n) for n, c in best.items() if n in self.BAGS]
        if bags:
            obj.name_conf, obj.name = max(bags)
        return False


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return float(i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9))


def _covered(a, b) -> float:
    """Share of a that lies inside b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return float(w * h / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9))


def _overlap(a, b) -> float:
    """Overlap against the smaller of the two: a patch grows and shrinks."""
    return max(_covered(a, b), _covered(b, a))
