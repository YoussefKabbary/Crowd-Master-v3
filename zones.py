# -*- coding: utf-8 -*-
"""Restricted areas: places nobody should be, drawn on the picture.

An area is a polygon in fractions of the frame, so it survives a change of
resolution, with the hours it is closed. A person is in it when their feet are:
the bottom middle of their box. The box's centre, which zones used before, puts
somebody walking in front of an area inside it whenever their head and
shoulders cover it, and leaves somebody standing in it outside while their
upper body leans out.

Somebody must stay in for DWELL_SEC before it counts. A tracker box jumps for a
frame now and then, and a flag on every jump across a line painted on the floor
would teach the operator to ignore the flag.

Draw them in the app: press 1, click the corners, Enter to finish (Backspace
takes the last corner back, Esc gives up). They are kept in
DATA/restricted_areas.json:

    [{"name": "Store room", "points": [[0.62, 0.40], [0.95, 0.40], ...],
      "closed": ["22:00", "06:00"]}]

"closed" is when it is restricted; ["00:00", "00:00"] means always.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ALWAYS = ("00:00", "00:00")


class Area:
    def __init__(self, name: str, points: Sequence[Sequence[float]],
                 closed: Sequence[str] = ALWAYS):
        self.name = str(name)
        self.points = np.asarray(points, np.float32).reshape(-1, 2)
        if len(self.points) < 3:
            raise ValueError(f"restricted area {name!r} needs at least three corners")
        if (self.points < -0.01).any() or (self.points > 1.01).any():
            raise ValueError(f"restricted area {name!r}: corners are fractions of the "
                             "frame, 0 to 1")
        start, end = (str(c) for c in closed)
        for c in (start, end):
            hh, _, mm = c.partition(":")
            if not (hh.isdigit() and mm.isdigit() and int(hh) <= 24 and int(mm) < 60):
                raise ValueError(f"restricted area {name!r}: hours look like 22:00, got {c!r}")
        self.closed = (start, end)

    def contains(self, x: float, y: float) -> bool:
        """Is the point (fractions of the frame) inside? Even-odd rule."""
        inside = False
        p = self.points
        j = len(p) - 1
        for i in range(len(p)):
            xi, yi = p[i]
            xj, yj = p[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
                inside = not inside
            j = i
        return inside

    def restricted(self, now: datetime) -> bool:
        start, end = self.closed
        if start == end:
            return True                                  # always
        m = now.hour * 60 + now.minute
        a, b = (int(c.split(":")[0]) * 60 + int(c.split(":")[1]) for c in (start, end))
        return a <= m < b if a <= b else (m >= a or m < b)

    def hours(self) -> str:
        return "always" if self.closed[0] == self.closed[1] else f"{self.closed[0]}-{self.closed[1]}"

    def to_dict(self) -> Dict:
        return {"name": self.name, "points": [[round(float(x), 4), round(float(y), 4)]
                                              for x, y in self.points],
                "closed": list(self.closed)}


def feet(box: Sequence[float]) -> Tuple[float, float]:
    """Where somebody stands: the bottom middle of their box."""
    return (float(box[0]) + float(box[2])) / 2.0, float(box[3])


class RestrictedAreas:
    """The areas of one camera, and the mouse drawing of new ones."""

    DWELL_SEC = 0.6

    def __init__(self, path: str = "", areas: Sequence[Area] = (), logger=None,
                 extra: Sequence[Area] = ()):
        self.path = Path(path) if path else None
        self.log = logger
        self.areas: List[Area] = list(areas)       # drawn ones, kept in the file
        self.extra: List[Area] = list(extra)       # from the settings, not saved
        self.drawing: Optional[List[Tuple[float, float]]] = None
        self._mouse: Optional[Tuple[float, float]] = None
        self._scale = 1.0
        self._size = (1, 1)
        if self.path is not None and self.path.exists():
            self.load()

    # ── file ─────────────────────────────────────────────────
    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.areas = [Area(d["name"], d["points"], d.get("closed", ALWAYS)) for d in data]
            if self.log:
                self.log.info("Restricted areas: %s", ", ".join(
                    f"{a.name} ({a.hours()})" for a in self.areas) or "none")
        except Exception as e:
            # A broken file must not silently become "no restricted areas".
            raise ValueError(f"{self.path} cannot be read: {e}") from None

    def save(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([a.to_dict() for a in self.areas], indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # ── who is where ─────────────────────────────────────────
    def every(self) -> List[Area]:
        return self.extra + self.areas

    def at(self, box: Sequence[float], w: int, h: int) -> List[Area]:
        """Every area this person stands in (areas may overlap)."""
        areas = self.every()
        if not areas or w <= 0 or h <= 0:
            return []
        x, y = feet(box)
        x, y = x / w, min(y, h - 1) / h
        return [a for a in areas if a.contains(x, y)]

    # ── drawing with the mouse ───────────────────────────────
    def start_drawing(self, scale: float, size: Tuple[int, int]) -> None:
        """size: the video's own width and height; scale: screen px per video px."""
        self.drawing, self._scale, self._size = [], scale, size

    def mouse(self, event: int, x: int, y: int) -> None:
        import cv2
        if self.drawing is None:
            return
        w, h = self._size
        p = (min(max(x / self._scale / w, 0.0), 1.0), min(max(y / self._scale / h, 0.0), 1.0))
        self._mouse = p
        if event == cv2.EVENT_LBUTTONDOWN:
            if not self.drawing or math.dist(self.drawing[-1], p) > 0.005:
                self.drawing.append(p)

    def key(self, key: int, name: str = "", closed: Sequence[str] = ALWAYS) -> Optional[Area]:
        """Enter finishes, Backspace takes back a corner, Esc gives up.
        Returns the new area when one was finished."""
        if self.drawing is None:
            return None
        if key in (8, 127) and self.drawing:
            self.drawing.pop()
        elif key == 27:
            self.drawing = None
        elif key in (10, 13):
            pts, self.drawing = self.drawing, None
            if len(pts) < 3:
                if self.log:
                    self.log.info("Restricted area not made: it needs three corners or more.")
                return None
            area = Area(name or f"Restricted {len(self.areas) + 1}", pts, closed)
            self.areas.append(area)
            self.save()
            if self.log:
                self.log.info("Restricted area '%s' added (%s), saved to %s",
                              area.name, area.hours(), self.path)
            return area
        return None

    def remove_last(self) -> Optional[Area]:
        if not self.areas:
            return None
        a = self.areas.pop()
        self.save()
        return a

    # ── on screen ────────────────────────────────────────────
    def draw(self, frame: np.ndarray, now: datetime, occupied: Sequence[str] = ()) -> None:
        """Red outline and a light red fill; brighter while somebody is in it."""
        import cv2
        h, w = frame.shape[:2]
        for a in self.every():
            pts = (a.points * [w, h]).astype(np.int32)
            on = a.restricted(now)
            col = (40, 40, 230) if on else (120, 120, 120)
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0) + 1
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 > x0 and y1 > y0:
                roi = frame[y0:y1, x0:x1]
                tint = roi.copy()
                cv2.fillPoly(tint, [pts - [x0, y0]], col)
                alpha = 0.30 if a.name in occupied else 0.12
                cv2.addWeighted(tint, alpha, roi, 1 - alpha, 0, dst=roi)
            cv2.polylines(frame, [pts], True, col, 2, cv2.LINE_AA)
            label = f"{a.name}: {'RESTRICTED' if on else 'open now'} ({a.hours()})"
            # On a filled strip, like the other labels. Written twice, thick then
            # thin, it cannot be read: OpenCV 5 spaces thick letters wider.
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            tx = max(0, min(int(pts[:, 0].min()), w - tw - 6))
            ty = max(th + 8, int(pts[:, 1].min()))
            cv2.rectangle(frame, (tx, ty - th - 8), (tx + tw + 6, ty), col, -1)
            cv2.putText(frame, label, (tx + 3, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        if self.drawing is not None:
            pts = [(int(x * w), int(y * h)) for x, y in self.drawing]
            if self._mouse is not None:
                pts.append((int(self._mouse[0] * w), int(self._mouse[1] * h)))
            if len(pts) > 1:
                cv2.polylines(frame, [np.array(pts, np.int32)], False, (40, 40, 230), 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(frame, p, 4, (40, 40, 230), -1)
            cv2.rectangle(frame, (0, 0), (w, 30), (0, 0, 150), -1)
            cv2.putText(frame, "RESTRICTED AREA  -  click the corners, Enter to finish, "
                        "Backspace undo, Esc cancel", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (255, 255, 255), 1, cv2.LINE_AA)


def from_rectangles(zones: Dict[str, Sequence[float]],
                    hours: Dict[str, Sequence[str]]) -> List[Area]:
    """The older setting: named rectangles (CROWD_MASTER_ZONES) restricted at
    hours (CROWD_MASTER_RESTRICTED_ZONES)."""
    out = []
    for name, closed in hours.items():
        if name not in zones:
            raise ValueError(f"CROWD_MASTER_RESTRICTED_ZONES names {name!r}, which is not "
                             "one of the zones (CROWD_MASTER_ZONES)")
        x1, y1, x2, y2 = (float(v) for v in zones[name])
        out.append(Area(name, [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], closed))
    return out
