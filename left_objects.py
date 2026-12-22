# -*- coding: utf-8 -*-
"""Things left behind: not there before, lying still, nobody by them.

The detector cannot be asked for "a bag" and be done. In the CAVIAR lobby a
left backpack is 16x22 pixels, and YOLOv8s names it in none of the frames it
lies there, at twice its usual input size in 4%. What a fixed camera can tell
at any size is that a piece of the floor looks different from before and has
stayed that way. So this looks for that first, and asks the detector only at
the end, on a close-up, what the thing is.

Every half second, for every pixel no person stands on:

  * "was" is what the place looked like before. It is known once it was seen
    for three seconds on end: a person the detector loses for a moment is not
    the place;
  * a colour that is not "was", seen again and again, is a new look;
  * a patch of pixels with a new look is something that came and stayed.

A patch becomes a left object when all of these hold:

  * it is the size of something a person carries, measured in the height of
    the people seen standing near that spot;
  * somebody was there when it appeared. Nothing walks in by itself: this is
    what drops a patch of sunlight and a door that stayed open;
  * it is not up on a wall: people stand right under it, and nobody was ever
    seen with their feet less than chest height below it;
  * it stands out from the floor more than the floor did from itself, so
    something came. Where something was taken away it is the other way round,
    and ten seconds later what is seen there is the place again: the next thing
    set down on that very spot is something new;
  * it is not the same surface in another light. A shadow makes all of a patch
    darker by one factor and keeps its colour; a thing has a face of its own;
  * nobody has been standing by it for LEFT_SEC. Somebody walking past does
    not count as being with it, and somebody who stops does. Whoever was in
    their place there before it came does not, if somebody else came, stopped
    and was the nearest to it when it appeared: in a waiting room there is
    always somebody close by;
  * the detector, asked about a close-up of it and a wider one, does not call
    it a person or a vehicle in both.

It knows nothing about whose it is. "Standing by it" is anybody else, because
tracker ids in a crowd live a second or two, too short to follow who brought it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class LeftObject:
    box: List[float]                # in the frame's own pixels
    since: float                    # when it appeared, seconds
    alone_since: float              # when somebody last stood by it
    size: float                     # its longer side, in body heights
    name: str = ""                  # "bag", when the detector has a name for it
    name_conf: float = 0.0
    flagged_at: Optional[float] = None
    seen_at: float = 0.0            # last sample that found it
    look_again: float = -1e9        # not before this time (the close-up said no)
    work_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    why_not: str = ""               # the rule that keeps it from being flagged
    # Who was in their place there before somebody else brought it, each as
    # [last box, when last seen]: they are not with it (see _already_here).
    others: List[list] = field(default_factory=list)
    side: int = 0                   # its longer side when it was found, on the working copy
    apart: bool = False             # was cut out of another light that ran into it


class LeftObjects:
    """One per camera. Feed it frames; it returns what was left behind."""

    LEFT_SEC = 30.0                 # alone this long (PETS 2006's definition)
    WIDTH = 640                     # work on a copy at most this wide
    SAMPLE_SEC = 0.5
    # How different a colour must be, 0-255, in its most different channel.
    TOL = 22
    SETTLE = 6                      # samples a new look must be seen (3 s)
    KEEP = 16                       # it survives being hidden for KEEP - SETTLE
    # What a place looks like is known once it was seen this many samples on end
    # with nobody on it: a person the detector loses for a second or two is not
    # the place, and the seat they get up from did not come.
    LEARN = 6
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
    # In their place there already: seen in BEEN of the time from BEFORE_SEC to
    # BROUGHT_SEC before it came. PASSED of it or less is somebody walking by.
    # Forgotten when not seen for OTHERS_SEC: they have left, and whoever sits
    # there next is somebody.
    BEFORE_SEC, BEEN, PASSED, OTHERS_SEC = 12.0, 0.4, 0.1, 20.0
    # Its outline against what was there. The two left objects in CAVIAR: 2.3
    # and 2.9 times as sharp. Sunlight through a window, a lift's panel, dead
    # leaves: 0.8 to 1.6.
    EDGE_MIN, EDGE_RATIO = 6.0, 1.8
    # New over old, pixel by pixel. In another light most of a patch stays near
    # one factor (within EVEN of it), none of the three channels strays from the
    # other two (TINT), and the factor is one a shadow or a lamp makes: a black
    # bag on a plain floor is darker than that. Things left in ABODA and CAVIAR
    # were uneven by 0.19 to 1.8; shadows and lamps by 0.01 to 0.12.
    EVEN, TINT, LIGHTS = 0.13, 0.06, (0.4, 2.5)
    PLAINLY = 0.4                   # as uneven as this is no light on anything
    # Up on a wall: feet seen this many times within FEET_X body heights to its
    # side, all of them more than FEET_Y below its lower edge. Things left: 0 to
    # 0.25 below, where people were seen near them at all. Walls: 1.1 and more.
    FEET_X, FEET_Y, FEET_SEEN = 0.5, 0.75, 5
    ABSORB_SEC = 60.0               # a change that is no object joins the place (_settled)
    TAKEN_SEC = 10.0                # and what is seen where something was taken away, sooner
    EDGE_AGAIN = 1.3                # EDGE_RATIO, with room to change, when it would be flagged
    LOST_SEC = 4.0

    # The two crops the detector is asked about: this many times its longer side
    # wide, and at least 32 px times that. Close up, a bag under the dark back of
    # a bench was a person (0.6) and a white box at night a boat; in the wider
    # one they were not. The people that were in the way were people in both.
    LOOKS = (3.0, 5.0)
    SURE = 0.35                     # in one of them; the other may be less sure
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
        """Forget what the place looks like, and where people stood in it: time
        jumped, and what comes next may be another view."""
        self._was = None
        self._people.clear()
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
            self._people.clear()                    # where they stood was another view
            self._start(v, t)
            return []
        return self._find(frame, v, free, boxes, s, t)

    # ── what the place looks like ────────────────────────────
    def _start(self, v, t) -> None:
        hw = v.shape[:2]
        self._was = v.astype(np.float32)
        self._known = np.zeros(hw, bool)
        self._gone = np.zeros(hw, np.int16)         # samples on end that something looked taken away here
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
        import cv2
        table = np.clip(np.arange(256, dtype=np.float32)[:, None] * gain, 0, 255).astype(np.uint8)
        return cv2.LUT(v, table.reshape(1, 256, 3))

    def _learn(self, v, free, t, warm) -> None:
        import cv2
        vf = v.astype(np.float32)
        same = free & self._known & (_differs(vf, self._was) <= self.TOL)
        again = free & ~same & (self._count > 0) & (_differs(vf, self._new) <= self.TOL)
        other = free & ~same & ~again
        self._stir.append((t, other | ~free))
        c = self._count
        c += again.astype(np.int16) - other.astype(np.int16) - 2 * same.astype(np.int16)
        c -= (~(self._known | free)).astype(np.int16)       # not known yet, and somebody is there
        np.clip(c, 0, self.KEEP, out=c)
        start = other & (c == 0)
        cv2.copyTo(vf, start.view(np.uint8), self._new)
        self._since[start] = t
        c[start] = 1
        # Daylight moves slowly; follow it.
        cv2.accumulateWeighted(vf, self._was, 0.05, same.view(np.uint8))
        cv2.accumulateWeighted(vf, self._new, 0.1, again.view(np.uint8))
        # Seen for the first time, or still learning: that is the place, no change.
        self._absorb(c >= self.SETTLE if warm else ~self._known & (c >= self.LEARN))

    def _absorb(self, where) -> None:
        """What is seen there now is what the place looks like."""
        where = where & (self._count > 0)           # something is seen there
        self._was[where] = self._new[where]
        self._known[where] = True
        self._count[where] = 0

    def _settled(self, t) -> None:
        """What has looked like this for a minute and is no object is the place now: an edge after the camera was
        nudged, a fleck, the light around a thing or what was taken for a thing and is one. Left as it was, the
        next thing set down there was seen seconds late, with nobody by it any more."""
        old = self._known & (self._count >= self.SETTLE) & (t - self._since > self.ABSORB_SEC)
        for o in self.objects:
            if o.flagged_at is not None or not o.why_not or t - o.since <= self.LEFT_SEC + self.ABSORB_SEC:
                x1, y1, x2, y2 = o.work_box
                old[y1:y2, x1:x2] = False
        self._absorb(old)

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
        mask = (self._known & (self._count >= self.SETTLE)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
        found = []
        for x, y, bw, bh, area, part in self._apart(_patches(mask)):
            if min(bw, bh) < self.MIN_PX or area < 0.35 * bw * bh:
                continue
            box = [x / s, y / s, (x + bw) / s, (y + bh) / s]
            tall = self._height_at((box[0] + box[2]) / 2, box[3])
            size = max(bw, bh) / s / tall if tall else 0.0
            since = float(np.median(self._since[y:y + bh, x:x + bw][part & (self._count[y:y + bh, x:x + bw] > 0)])
                          if (part & (self._count[y:y + bh, x:x + bw] > 0)).any() else t)
            found.append((x, y, bw, bh, part, box, tall, size, since))

        new: List[LeftObject] = []
        kept: List[LeftObject] = []
        used = set()
        gone, self._gone = self._gone, np.zeros(mask.shape, np.int16)
        for x, y, bw, bh, part, box, tall, size, since in found:
            obj = next((o for i, o in enumerate(self.objects)
                        if i not in used and _overlap(o.work_box, (x, y, x + bw, y + bh)) >= 0.4), None)
            came, was = self._edges(x, y, bw, bh, part) if obj is None or obj.flagged_at is None else (1.0, 0.0)
            if was >= self.EDGE_MIN and was >= self.EDGE_RATIO * came:      # something was taken away
                here = (slice(y, y + bh), slice(x, x + bw))
                self._gone[here][part] = gone[here][part] + 1
                if t - since > self.TAKEN_SEC and np.median(self._gone[here][part]) >= self.SETTLE:
                    sub = np.zeros(mask.shape, bool)
                    sub[here] = part
                    self._absorb(sub)
                    if obj is not None:             # it is the floor, not something on it
                        used.add(self.objects.index(obj))
                    continue
            if obj is None:
                why = self._not_an_object(x, y, bw, bh, part, box, tall, size, since)
                if why:
                    if t - since > self.ABSORB_SEC:
                        sub = np.zeros(mask.shape, bool)
                        sub[y:y + bh, x:x + bw] = part
                        self._absorb(sub)
                    continue
                obj = LeftObject(box=box, since=since, alone_since=since, size=size, side=max(bw, bh),
                                 others=[[p, t] for p in self._already_here(box, tall, since)])
            else:
                used.add(self.objects.index(obj))
            obj.box, obj.work_box, obj.seen_at, obj.size = box, (x, y, x + bw, y + bh), t, size
            obj.others = [o for o in obj.others if t - o[1] <= self.OTHERS_SEC]
            if self._attended(box, tall or 1.0, boxes, t, obj.others):
                obj.alone_since = t
            kept.append(obj)
            if obj.flagged_at is None and t - max(obj.since, obj.alone_since) >= self.LEFT_SEC \
                    and t >= obj.look_again:
                # Its shape is judged again as it is now (GROW, SHRINK, STRETCH).
                obj.why_not = self._misshapen(bw, bh, size, again=True) \
                    or ("" if self._came(x, y, bw, bh, part, came, was, self.EDGE_AGAIN) else "nothing came") \
                    or ("another light" if self._relit(x, y, bw, bh, part) else "")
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
        self._settled(t)
        return new

    def _apart(self, patches: List[tuple]) -> List[tuple]:
        """An object stays what it was when another light runs into it.

        Daylight that crept over a station's floor reached a bag 4 to 6 s after
        it was set down. The two were one patch, too long or too thin to be
        carried, and the bag was forgotten in three runs of the app out of
        three. What came later than it takes to find an object, and is only the
        floor in another light, is not part of it. Nor is it anything new: only
        what was known already is kept. It must plainly be no light itself
        (PLAINLY): a patch of sun that went on growing was cut down to the size
        of a bag."""
        for o in sorted(self.objects, key=lambda o: -o.since):  # the newest first: it is no light on an older one
            for i, (x, y, bw, bh, _, part) in enumerate(patches):
                if (max(bw, bh) <= self.GROW * o.side
                        or _covered(o.work_box, (x, y, x + bw, y + bh)) < 0.5):
                    continue
                late = part & (self._since[y:y + bh, x:x + bw] > o.since + self.SETTLE * self.SAMPLE_SEC)
                rest = part.astype(np.uint8)
                for left, top, wide, high, _, lit in _patches(late.astype(np.uint8), x, y):
                    if self._relit(left, top, wide, high, lit):
                        rest[top - y:top - y + high, left - x:left - x + wide][lit] = 0
                known = [q for q in _patches(rest, x, y) if self._light(*q[:4], q[5])[2] >= self.PLAINLY
                         and any(_covered(p.work_box, (q[0], q[1], q[0] + q[2], q[1] + q[3])) >= 0.5
                                 for p in self.objects)]
                if known:
                    o.apart = o.apart or bool((rest[part] == 0).any())
                    patches = patches[:i] + known + patches[i + 1:]
                elif o.apart or not rest.any():     # the light alone: the thing was taken, or cannot be told from it
                    patches = patches[:i] + patches[i + 1:]
                break
        return patches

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
        if self._on_a_wall(box, tall, since):
            return "on a wall"
        came, was = self._edges(x, y, bw, bh, part)
        return "" if self._came(x, y, bw, bh, part, came, was, self.EDGE_RATIO) else "nothing came"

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

    def _on_a_wall(self, box, tall, since) -> bool:
        """People stand right under it, and nobody ever stood by it: not as it came, and hardly ever at all."""
        if any(self._gap(p, box, tall) <= 1.0 for at, people in self._seen
               if since - self.BROUGHT_SEC <= at <= since + 1.0 for p in people):
            return False
        p = np.asarray(self._people, np.float32)
        below = (p[:, 1] - box[3])[np.maximum(box[0] - p[:, 0], p[:, 0] - box[2]) <= self.FEET_X * tall] / tall
        return int((np.abs(below) <= self.FEET_Y).sum()) < self.FEET_SEEN <= int((below > self.FEET_Y).sum())

    def _light(self, x, y, bw, bh, part) -> Tuple[float, float, float]:
        """New over old: by how much, how far one channel strays from the other
        two, and how uneven it is over the patch."""
        now, was = (a[y:y + bh, x:x + bw][part] + 4.0 for a in (self._new, self._was))
        ratio = now.mean(axis=1) / was.mean(axis=1)
        factor = float(np.median(ratio))
        tint = np.median(now / was, axis=0) / factor - 1.0
        return factor, float(np.abs(tint).max()), float(np.percentile(np.abs(ratio / factor - 1.0), 80))

    def _relit(self, x, y, bw, bh, part) -> bool:
        """The surface that was there before, darker or lighter all over."""
        factor, tint, uneven = self._light(x, y, bw, bh, part)
        return self.LIGHTS[0] <= factor <= self.LIGHTS[1] and tint < self.TINT and uneven < self.EVEN

    def _came(self, x, y, bw, bh, part, came, was, times) -> bool:
        """Its outline stands out, and that many times as sharply as what was
        there. In more light everything stands out more, by as much as the light
        grew: a chair's legs in the sun were flagged as something new."""
        factor, tint, _ = self._light(x, y, bw, bh, part)
        if 1.0 < factor <= self.LIGHTS[1] and tint < self.TINT:
            came /= factor
        return came >= self.EDGE_MIN and came >= times * was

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
    def _gap(self, p, box, tall) -> float:
        """From a person to the object: 1 is the edge of "by it"."""
        dx = max(0.0, abs((p[0] + p[2]) / 2 - (box[0] + box[2]) / 2)
                 - (box[2] - box[0]) / 2 - (p[2] - p[0]) / 2)
        return float(np.hypot(dx / (self.NEAR_X * tall), (p[3] - box[3]) / (self.NEAR_Y * tall)))

    def _attended(self, box, tall, people, t, others=()) -> bool:
        """Somebody is standing by it: near, not just walking past, and not
        one of those who were here before it came."""
        by = [p for p in people if self._gap(p, box, tall) <= 1.0]
        for who in others:                          # each of them is one person
            if not by:
                break
            same = _ious(who[0], by)
            if same.max() >= self.STILL_IOU:
                who[:] = [by.pop(int(same.argmax())), t]
        before = next((b for at, b in reversed(self._seen) if t - at >= 1.0), None)
        return any(before is None or (_ious(p, before) >= self.STILL_IOU).any() for p in by)

    def _already_here(self, box, tall, since) -> List[np.ndarray]:
        """Who was in their place by this spot before it came, if somebody
        else brought it: was not here, came, stopped, and was the nearest to it
        as it appeared. Otherwise it may be theirs, and nobody is let off. The
        two must be seen in one picture: whoever gets up to set their own thing
        down and sits back is one person."""
        before = [b for at, b in self._seen if since - self.BEFORE_SEC <= at < since - self.BROUGHT_SEC]
        if len(before) < 4:
            return []
        every = np.concatenate(before)
        when = np.repeat(np.arange(len(before)), [len(b) for b in before])
        here: List[np.ndarray] = []
        theirs = nearest = float("inf")             # how near each side came to it
        comer: Optional[np.ndarray] = None
        for at, people in self._seen:
            if not since - self.BROUGHT_SEC <= at <= since + 1.0:
                continue
            for p in people:
                gap = self._gap(p, box, tall)
                if gap > 1.0:
                    continue
                been = len(np.unique(when[_ious(p, every) >= self.STILL_IOU])) / len(before)
                if been >= self.BEEN:
                    theirs = min(theirs, gap)
                    if not (_ious(p, here) >= self.STILL_IOU).any():
                        here.append(p)
                elif been <= self.PASSED and gap < nearest and self._stopped(p, at):
                    nearest, comer = gap, p
        if comer is None or nearest >= theirs:
            return []
        beside = [people for at, people in self._seen if since - self.BROUGHT_SEC <= at <= since + 1.0
                  and (_ious(comer, people) >= self.STILL_IOU).any()]
        return [p for p in here if (_ious(p, np.concatenate(beside)) >= self.STILL_IOU).any()]

    def _stopped(self, p, at) -> bool:
        """Was this person in the same place about a second earlier or later?"""
        return any(0.7 <= abs(at - when) <= 1.4 and (_ious(p, people) >= self.STILL_IOU).any()
                   for when, people in self._seen)

    # ── a closer look before saying anything ─────────────────
    def _close_up_says_no(self, frame, obj: LeftObject) -> bool:
        """Ask the detector what it is, on crops at full resolution. It is
        kept when the detector has no name for it: that is most left objects."""
        if self.look is None:
            return False
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = obj.box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        says: List[Dict[str, float]] = []           # name -> how sure, for each crop
        for wide in self.LOOKS:
            half = wide * max(x2 - x1, y2 - y1, 32.0) / 2
            a, b = int(max(0, cx - half)), int(max(0, cy - half))
            crop = frame[b:int(min(h, cy + half)), a:int(min(w, cx + half))]
            if crop.size == 0:
                return False
            says.append({})
            for name, conf, q in self.look(crop):
                there = (q[0] + a, q[1] + b, q[2] + a, q[3] + b)
                if _covered(obj.box, there) >= 0.5:
                    says[-1][name] = max(says[-1].get(name, 0.0), float(conf))
        for name in sorted(self.PERSON_NAMES | self.VEHICLES):
            sure = [s.get(name, 0.0) for s in says]
            if min(sure) > 0.0 and max(sure) >= self.SURE:
                obj.why_not = name
                return True
        # Which kind of bag it says is wrong as often as right: a backpack on the
        # floor was a suitcase.
        conf = max(s.get(n, 0.0) for s in says for n in self.BAGS)
        if conf > 0.0:
            obj.name, obj.name_conf = "bag", conf
        return False


def _patches(mask, left: int = 0, top: int = 0) -> List[tuple]:
    """(x, y, width, height, pixels, which pixels of that box) of each patch."""
    import cv2
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for k in range(1, n):
        x, y, bw, bh, area = (int(q) for q in stats[k])
        out.append((x + left, y + top, bw, bh, area, label[y:y + bh, x:x + bw] == k))
    return out


def _differs(a, b) -> np.ndarray:
    """How different two pictures are, in the most different channel."""
    import cv2
    x, y, z = cv2.split(cv2.absdiff(a, b))
    return cv2.max(cv2.max(x, y), z)


def _ious(a, boxes) -> np.ndarray:
    """One box against many."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    w = np.minimum(a[2], boxes[:, 2]) - np.maximum(a[0], boxes[:, 0])
    h = np.minimum(a[3], boxes[:, 3]) - np.maximum(a[1], boxes[:, 1])
    i = np.maximum(w, 0) * np.maximum(h, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1])
                + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - i + 1e-9)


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
