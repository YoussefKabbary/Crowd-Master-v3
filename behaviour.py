# -*- coding: utf-8 -*-
"""Observable behaviour, flagged for a person to review. Not prediction.

What this module is not: "pre-crime". It does not estimate who is likely to do
something, it holds no risk score about any individual, and it never looks at
who a person is. The reasons are measured, not moral:

  * Base rates. A doorway seeing 500 people an hour, 12 hours a day, sees about
    180,000 people a month. If one real incident happens in that month, a
    detector that catches 90% of incidents and is wrong only 1% of the time
    raises about 1,800 false alarms for its 0.9 true ones — 0.05% precision.
    That is arithmetic about rare events, not a weakness of any model.
  * Training data for "suspicious people" is a record of whom someone chose to
    watch. A model of it learns the watcher, and in a place of worship that
    means profiling worshippers.

What it is: a small set of things a camera can actually see happen, each with a
physical definition and a measured trigger, put in a queue ordered by how
strongly it fired. Nothing sounds a siren. Everything is reviewable, logged, and
tunable per site — and every one of these will fire on innocent behaviour,
which is why the output is a queue for a human and not an alarm.

    running       sustained speed above ~2 body heights per second
    fall          an upright person whose box turns wide and stays still
    loitering     one tracked person staying within a small area for long
    counter_flow  moving against the configured direction of a one-way zone
    tailgating    two crossings of a controlled gate within about a second
    intrusion     presence in a restricted zone during restricted hours

Distances are measured in the person's own height, so the same settings mean the
same thing near the camera and far from it.

Limits that matter, stated where they bite:
  * Loitering needs one tracker id to survive for the whole dwell time. On this
    project's crowded footage ids last about 1.5 s, so loitering there is only
    detectable for people standing apart from the crowd — which is also when
    it is worth noticing.
  * Counter-flow means nothing in a two-way space. It is off unless a zone is
    explicitly declared one-way.
  * Tailgating fires on every pair of friends walking through a door together.
    It is off unless a gate is declared a controlled, one-at-a-time door.
"""

from __future__ import annotations

import csv
import math
import threading
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class BehaviourEvent:
    kind: str
    track_id: int
    at: float                       # seconds since the monitor started
    frame_id: int
    box: List[float]
    zone: str
    severity: float                 # 0..1, orders the review queue
    evidence: str                   # what was measured, in words
    wall_time: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    reviewed: Optional[bool] = None  # True = real, False = false alarm
    operator: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["box"] = [round(float(v), 1) for v in self.box]
        d["severity"] = round(self.severity, 3)
        d["is_prediction"] = False
        return d


class BehaviourMonitor:
    """Turns tracked boxes into behaviour events. One instance per camera."""

    # running
    RUN_HEIGHTS_PER_SEC = 2.0        # a brisk walk is ~0.5, a jog ~1.5-2
    RUN_WINDOW_SEC = 0.6             # sustained over this long, not a single jump
    # fall
    FALL_UPRIGHT_ASPECT = 1.6        # h / w before: clearly standing
    FALL_DOWN_ASPECT = 0.9           # h / w after: wider than tall
    FALL_HOLD_SEC = 1.5              # and stays that way
    FALL_STILL_HEIGHTS_PER_SEC = 0.3
    # loitering
    LOITER_SEC = 60.0
    LOITER_RADIUS_HEIGHTS = 1.5
    # counter-flow
    COUNTER_MIN_HEIGHTS_PER_SEC = 0.4
    COUNTER_HOLD_SEC = 1.0
    COUNTER_MIN_COS = -0.5           # at least 120 degrees from the allowed way
    # tailgating
    TAILGATE_SEC = 1.0
    # bookkeeping
    HISTORY_SEC = 90.0
    COOLDOWN_SEC = 20.0              # one event per track and kind in this long
    MAX_QUEUE = 500

    def __init__(self, data_dir: str = "", one_way_zones: Optional[Dict[str, Tuple[float, float]]] = None,
                 controlled_gates: Sequence[int] = (),
                 restricted_zones: Optional[Dict[str, Tuple[str, str]]] = None,
                 enabled: Sequence[str] = ("running", "fall", "loitering",
                                           "counter_flow", "tailgating", "intrusion"),
                 logger=None):
        self.log = logger
        self.enabled = set(enabled)
        self.one_way = {k: _unit(v) for k, v in (one_way_zones or {}).items()}
        self.controlled_gates = set(int(g) for g in controlled_gates)
        self.restricted = dict(restricted_zones or {})
        self._hist: Dict[int, deque] = defaultdict(lambda: deque(maxlen=4000))
        self._last_event: Dict[Tuple[int, str], float] = {}
        self._gate_last: Dict[Tuple[int, str], Tuple[float, int]] = {}
        self._lock = threading.Lock()
        self.queue: List[BehaviourEvent] = []
        self.counts: Dict[str, int] = defaultdict(int)
        self._t0 = time.monotonic()
        self._ext_t: Optional[float] = None
        self._csv = Path(data_dir) / "behaviour_events.csv" if data_dir else None

    def now(self) -> float:
        return self._ext_t if self._ext_t is not None else time.monotonic() - self._t0

    def set_time(self, t: float) -> None:
        """Drive this from the video's own clock: frame index / fps.

        Wall-clock time is wrong for anything that divides a distance by a
        duration. After warm-up the detection thread drains a backlog of
        queued frames in a burst, so frames that are seconds apart in the video
        arrive milliseconds apart on the wall clock. On real footage that made
        ten ordinary walkers "run" at 6-10 body heights a second in the same
        instant. Once set, every call that does not pass its own time uses this.
        """
        self._ext_t = float(t)

    # ── per frame ────────────────────────────────────────────
    def update(self, boxes: np.ndarray, track_ids: Optional[np.ndarray],
               frame_id: int = 0, zone_of=None,
               crossings: Sequence[Tuple[int, int, str]] = (),
               at: Optional[float] = None,
               clock: Optional[datetime] = None) -> List[BehaviourEvent]:
        """Feed one frame of tracked boxes. Returns events raised this frame."""
        t = self.now() if at is None else at
        new: List[BehaviourEvent] = []
        live = set()
        if track_ids is not None:
            for box, tid in zip(boxes, track_ids):
                tid = int(tid)
                if tid < 0:
                    continue
                live.add(tid)
                x1, y1, x2, y2 = [float(v) for v in box]
                h, w = y2 - y1, x2 - x1
                if h < 8 or w < 4:
                    continue
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                zone = zone_of(box) if zone_of else ""
                hist = self._hist[tid]
                hist.append((t, cx, cy, w, h, zone))
                while hist and t - hist[0][0] > self.HISTORY_SEC:
                    hist.popleft()
                for kind, ev in self._check_track(tid, hist, t, frame_id, box, zone, clock):
                    new.append(ev)
        for tid, gate, direction in crossings:
            ev = self._check_gate(int(tid), int(gate), direction, t, frame_id)
            if ev is not None:
                new.append(ev)
        # forget tracks that have been gone a while
        for tid in [k for k, h in self._hist.items()
                    if k not in live and h and t - h[-1][0] > 5.0]:
            self._hist.pop(tid, None)
        for ev in new:
            self._record(ev)
        return new

    # ── detectors ────────────────────────────────────────────
    def _check_track(self, tid, hist, t, frame_id, box, zone, clock):
        h_now = hist[-1][4]

        def emit(kind, severity, evidence):
            key = (tid, kind)
            if t - self._last_event.get(key, -1e9) < self.COOLDOWN_SEC:
                return None
            self._last_event[key] = t
            return kind, BehaviourEvent(kind, tid, t, frame_id,
                                        [float(v) for v in box], zone,
                                        float(min(max(severity, 0.0), 1.0)), evidence)

        out = []

        if "running" in self.enabled:
            win = [p for p in hist if t - p[0] <= self.RUN_WINDOW_SEC]
            if len(win) >= 5 and win[-1][0] - win[0][0] >= 0.75 * self.RUN_WINDOW_SEC:
                dt = win[-1][0] - win[0][0]
                hmed = float(np.median([p[4] for p in win]))
                # Median of step speeds, not end-to-end distance: a tracker
                # that hands an id to someone else makes the box jump once,
                # and an end-to-end measure reads that one jump as a sprint.
                steps = [math.hypot(b[1] - a[1], b[2] - a[2]) / max(b[0] - a[0], 1e-3)
                         for a, b in zip(win, win[1:])]
                speed = float(np.median(steps)) / max(hmed, 1.0)
                if speed >= self.RUN_HEIGHTS_PER_SEC:
                    e = emit("running", speed / (2 * self.RUN_HEIGHTS_PER_SEC),
                             f"{speed:.1f} body heights/s over {dt:.1f} s")
                    if e:
                        out.append(e)

        if "fall" in self.enabled and len(hist) >= 8:
            recent = [p for p in hist if t - p[0] <= self.FALL_HOLD_SEC]
            before = [p for p in hist if self.FALL_HOLD_SEC < t - p[0] <= self.FALL_HOLD_SEC + 2.0]
            if (len(recent) >= 4 and len(before) >= 4
                    and recent[-1][0] - recent[0][0] >= 0.8 * self.FALL_HOLD_SEC):
                up = float(np.median([p[4] / p[3] for p in before]))
                down = float(np.max([p[4] / p[3] for p in recent]))
                href = float(np.median([p[4] for p in before]))
                dt = recent[-1][0] - recent[0][0]
                move = math.hypot(recent[-1][1] - recent[0][1],
                                  recent[-1][2] - recent[0][2]) / max(dt, 1e-3) / max(href, 1.0)
                if (up >= self.FALL_UPRIGHT_ASPECT and down <= self.FALL_DOWN_ASPECT
                        and move <= self.FALL_STILL_HEIGHTS_PER_SEC):
                    e = emit("fall", 0.9,
                             f"height/width {up:.1f} -> {down:.1f}, still for {dt:.1f} s")
                    if e:
                        out.append(e)

        if "loitering" in self.enabled:
            seen_for = t - hist[0][0]
            if seen_for >= self.LOITER_SEC:
                # Only the most recent LOITER_SEC counts. Using the whole
                # history meant someone who walked in and then stood still
                # for a minute was never flagged — the walk in widened the
                # spread past the limit for good.
                win = [p for p in hist if t - p[0] <= self.LOITER_SEC]
                xs = np.array([p[1] for p in win])
                ys = np.array([p[2] for p in win])
                hmed = float(np.median([p[4] for p in win]))
                spread = float(np.max(np.hypot(xs - xs.mean(), ys - ys.mean())))
                if spread <= self.LOITER_RADIUS_HEIGHTS * hmed:
                    e = emit("loitering", min(1.0, seen_for / (3 * self.LOITER_SEC)),
                             f"{self.LOITER_SEC:.0f} s within "
                             f"{spread / max(hmed, 1):.1f} body heights")
                    if e:
                        out.append(e)

        if "counter_flow" in self.enabled and zone in self.one_way:
            win = [p for p in hist if t - p[0] <= self.COUNTER_HOLD_SEC and p[5] == zone]
            if len(win) >= 4 and win[-1][0] - win[0][0] >= 0.75 * self.COUNTER_HOLD_SEC:
                dt = win[-1][0] - win[0][0]
                vx = (win[-1][1] - win[0][1]) / dt
                vy = (win[-1][2] - win[0][2]) / dt
                hmed = float(np.median([p[4] for p in win]))
                speed = math.hypot(vx, vy) / max(hmed, 1.0)
                if speed >= self.COUNTER_MIN_HEIGHTS_PER_SEC:
                    ax, ay = self.one_way[zone]
                    cos = (vx * ax + vy * ay) / max(math.hypot(vx, vy), 1e-6)
                    if cos <= self.COUNTER_MIN_COS:
                        e = emit("counter_flow", 0.5 + 0.5 * (-cos),
                                 f"moving {math.degrees(math.acos(max(-1, min(1, cos)))):.0f} deg "
                                 f"from the one-way direction of {zone}")
                        if e:
                            out.append(e)

        if "intrusion" in self.enabled and zone in self.restricted:
            now = clock or datetime.now()
            start, end = self.restricted[zone]
            if _in_hours(now, start, end):
                e = emit("intrusion", 0.8, f"in {zone} during restricted hours {start}-{end}")
                if e:
                    out.append(e)
        return out

    def _check_gate(self, tid, gate, direction, t, frame_id) -> Optional[BehaviourEvent]:
        if "tailgating" not in self.enabled or gate not in self.controlled_gates:
            return None
        key = (gate, direction)
        prev = self._gate_last.get(key)
        self._gate_last[key] = (t, tid)
        if prev is None or prev[1] == tid or t - prev[0] > self.TAILGATE_SEC:
            return None
        k2 = (tid, "tailgating")
        if t - self._last_event.get(k2, -1e9) < self.COOLDOWN_SEC:
            return None
        self._last_event[k2] = t
        gap = t - prev[0]
        return BehaviourEvent("tailgating", tid, t, frame_id, [0, 0, 0, 0],
                              f"Gate {gate}", 1.0 - gap / (2 * self.TAILGATE_SEC),
                              f"crossed Gate {gate} {direction} {gap:.2f} s after "
                              f"track {prev[1]}")

    # ── queue ────────────────────────────────────────────────
    def _record(self, ev: BehaviourEvent) -> None:
        with self._lock:
            self.queue.append(ev)
            self.counts[ev.kind] += 1
            if len(self.queue) > self.MAX_QUEUE:
                self.queue = self.queue[-self.MAX_QUEUE:]
        if self.log:
            self.log.info("Behaviour (for review): %s, track %d — %s",
                          ev.kind, ev.track_id, ev.evidence)
        if self._csv is not None:
            try:
                new = not self._csv.exists()
                with open(self._csv, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(["wall_time", "kind", "track_id", "frame_id",
                                    "zone", "severity", "evidence", "reviewed",
                                    "operator"])
                    w.writerow([ev.wall_time, ev.kind, ev.track_id, ev.frame_id,
                                ev.zone, f"{ev.severity:.3f}", ev.evidence, "", ""])
            except Exception:
                pass

    def reset_tracks(self) -> None:
        """Forget motion histories (the video looped or was seeked).

        Positions before and after a jump do not connect; keeping them would
        turn the jump into a speed. The review queue is kept.
        """
        self._hist.clear()

    def pending(self, limit: int = 50) -> List[BehaviourEvent]:
        """Unreviewed events, strongest and newest first."""
        with self._lock:
            items = [e for e in self.queue if e.reviewed is None]
        items.sort(key=lambda e: (-round(e.severity, 2), -e.at))
        return items[:limit]

    def review(self, index: int, real: bool, operator: str) -> bool:
        """Record a human verdict against queue[index]."""
        if not operator:
            return False
        with self._lock:
            if not 0 <= index < len(self.queue):
                return False
            e = self.queue[index]
            e.reviewed, e.operator = bool(real), operator
        if self._csv is not None:
            try:
                with open(self._csv, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([
                        datetime.now().isoformat(timespec="seconds"), e.kind,
                        e.track_id, e.frame_id, e.zone, f"{e.severity:.3f}",
                        e.evidence, "REAL" if real else "FALSE ALARM", operator])
            except Exception:
                pass
        return True

    def flagged_tracks(self, within_sec: float = 5.0) -> Dict[int, str]:
        """Track id -> most recent behaviour kind, for drawing on the video."""
        t = self.now()
        with self._lock:
            return {e.track_id: e.kind for e in self.queue
                    if t - e.at <= within_sec and e.track_id >= 0}

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            reviewed = [e for e in self.queue if e.reviewed is not None]
            return {
                "counts": dict(self.counts),
                "pending": sum(1 for e in self.queue if e.reviewed is None),
                "reviewed": len(reviewed),
                "confirmed_real": sum(1 for e in reviewed if e.reviewed),
                "enabled": sorted(self.enabled),
            }


def _unit(v) -> Tuple[float, float]:
    x, y = float(v[0]), float(v[1])
    n = math.hypot(x, y) or 1.0
    return x / n, y / n


def _in_hours(now: datetime, start: str, end: str) -> bool:
    """True if now falls in [start, end), wrapping past midnight if needed."""
    def mins(s):
        hh, mm = s.split(":")
        return int(hh) * 60 + int(mm)
    m = now.hour * 60 + now.minute
    a, b = mins(start), mins(end)
    return a <= m < b if a <= b else (m >= a or m < b)
