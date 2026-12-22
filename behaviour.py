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
    intrusion     feet inside a restricted area, during its hours, for over
                  half a second (zones.py)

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
    case: str = ""                   # the hand-over case, when other cameras were told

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
    # Speed is measured in body heights, so box jitter is divided by the box's
    # height: two or three pixels of jitter a step at 12 steps a second reads
    # as 1-1.4 body heights/s on a 25-px person and under 0.75 on a 48-px one.
    # On a metro platform where people were ~25 px tall, three people walking
    # normally were flagged as running for exactly this reason. Speed-based
    # flags are not raised below this height.
    SPEED_MIN_HEIGHT_PX = 48.0
    # fall
    FALL_UPRIGHT_ASPECT = 1.6        # h / w before: clearly standing
    FALL_DOWN_ASPECT = 0.9           # h / w after: wider than tall
    FALL_HOLD_SEC = 1.5              # and stays that way
    FALL_STILL_HEIGHTS_PER_SEC = 0.3
    # A fall is when trackers lose people: the box changes shape faster than
    # the tracker's motion model allows, and a person on the floor is hard to
    # detect at all. On UR Fall footage a man lost as he fell came back lying
    # down under a new track id, with no upright history for the fall rule to
    # compare against. A new track that appears low and wide where another
    # vanished moments before takes over its history.
    FALL_RELINK_SEC = 1.5
    # And only a box about as long as that person stood tall. Behind a crowd
    # barrier a spectator shows only head and shoulders, a box as wide as it
    # is tall. On the Berlin marathon one was found just as a runner 730 px
    # tall left the picture in front of it: it took over the runner's history
    # and was flagged as running. Its box was 63 px long, 0.09 of the
    # runner's height; UR Fall's fallen man lay 0.85 of his.
    FALL_RELINK_MIN_LENGTH = 0.5
    # loitering
    LOITER_SEC = 60.0
    LOITER_RADIUS_HEIGHTS = 1.5
    # counter-flow
    COUNTER_MIN_HEIGHTS_PER_SEC = 0.4
    COUNTER_HOLD_SEC = 1.0
    COUNTER_MIN_COS = -0.5           # at least 120 degrees from the allowed way
    # tailgating
    TAILGATE_SEC = 1.0
    # intrusion: in for this long, so a box that jumps over the edge of an
    # area for one frame does not count (zones.py)
    INTRUSION_DWELL_SEC = 0.6
    # bookkeeping
    HISTORY_SEC = 90.0

    # How many frames a second each rule must be shown, or it cannot fire:
    # running needs four positions inside RUN_WINDOW_SEC (three speeds, so one
    # tracker jump cannot carry the median), a fall four inside FALL_HOLD_SEC. The measured numbers (BEHAVIOUR.md) examined every frame.
    # The live app examines fewer: on this laptop, 2.7 a second of a 1080p
    # street with identity on, 7.5 with it off. Below these rates a rule is not
    # slow, it is blind, and an operator reading its silence as "nobody ran"
    # would be wrong. So the monitor measures its own rate and says so.
    NEEDS_PER_SEC = {"running": 3 / RUN_WINDOW_SEC, "fall": 3 / FALL_HOLD_SEC}
    COOLDOWN_SEC = 20.0              # one event per track and kind in this long
    MAX_QUEUE = 500

    def __init__(self, data_dir: str = "", one_way_zones: Optional[Dict[str, Tuple[float, float]]] = None,
                 controlled_gates: Sequence[int] = (),
                 restricted_zones: Optional[Dict[str, Tuple[str, str]]] = None,
                 enabled: Sequence[str] = ("running", "fall", "loitering",
                                           "counter_flow", "tailgating", "intrusion"),
                 areas=None, logger=None):
        self.log = logger
        self.enabled = set(enabled)
        self.one_way = {k: _unit(v) for k, v in (one_way_zones or {}).items()}
        self.controlled_gates = set(int(g) for g in controlled_gates)
        # Named zones restricted at hours (the older setting, by box centre),
        # and drawn areas (zones.RestrictedAreas, by where the feet are).
        self.restricted = dict(restricted_zones or {})
        self.areas = areas
        self._inside: Dict[Tuple[int, str], float] = {}
        self._hist: Dict[int, deque] = defaultdict(lambda: deque(maxlen=4000))
        self._last_event: Dict[Tuple[int, str], float] = {}
        self._gate_last: Dict[Tuple[int, str], Tuple[float, int]] = {}
        self._lock = threading.Lock()
        self.queue: List[BehaviourEvent] = []
        self.counts: Dict[str, int] = defaultdict(int)
        self._t0 = time.monotonic()
        self._ext_t: Optional[float] = None
        self._csv = Path(data_dir) / "behaviour_events.csv" if data_dir else None
        self.camera = CameraMotion()
        self.moving = False                      # the view moved at the last frame
        self.frames_camera_moving = 0
        self.frames_seen = 0
        self._times: deque = deque(maxlen=60)   # video time of recent frames
        self.rate: Optional[float] = None        # frames examined per second
        self.blind: List[str] = []               # rules this rate cannot fire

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
               clock: Optional[datetime] = None,
               frame: Optional[np.ndarray] = None,
               size: Optional[Tuple[int, int]] = None) -> List[BehaviourEvent]:
        """Feed one frame of tracked boxes. Returns events raised this frame.

        Pass the frame itself to have camera motion checked: while the camera
        pans, zooms or shakes — or a train fills the view — every position
        moves with it, and nothing measured from positions means anything. On
        twenty clips of real footage, 14 of the 20 "running" flags raised were
        exactly this. While the view is moving, histories are dropped and no
        flag is raised; they resume once it has been still for a moment.
        """
        t = self.now() if at is None else at
        self.frames_seen += 1
        if frame is not None:
            size = (frame.shape[1], frame.shape[0])
        self._check_rate(t)
        self.moving = bool(frame is not None and self.camera.update(frame, boxes, t))
        if self.moving:
            self.frames_camera_moving += 1
            self._hist.clear()
            return []
        new: List[BehaviourEvent] = []
        live = set()
        if track_ids is not None:
            current = {int(i) for i in track_ids}
            for box, tid in zip(boxes, track_ids):
                tid = int(tid)
                if tid < 0:
                    continue
                live.add(tid)
                x1, y1, x2, y2 = [float(v) for v in box]
                h, w = y2 - y1, x2 - x1
                if h < 8 or w < 4:
                    continue
                if tid not in self._hist and "fall" in self.enabled:
                    self._relink(tid, (x1, y1, x2, y2), t, current)
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                zone = zone_of(box) if zone_of else ""
                hist = self._hist[tid]
                hist.append((t, cx, cy, w, h, zone))
                while hist and t - hist[0][0] > self.HISTORY_SEC:
                    hist.popleft()
                inside = (self.areas.at(box, *size) if self.areas is not None and size
                          and "intrusion" in self.enabled else [])
                for _kind, ev in self._check_track(tid, hist, t, frame_id, box, zone, clock,
                                                   inside):
                    new.append(ev)
        for tid, gate, direction in crossings:
            ev = self._check_gate(int(tid), int(gate), direction, t, frame_id)
            if ev is not None:
                new.append(ev)
        # forget tracks that have been gone a while
        for tid in [k for k, h in self._hist.items()
                    if k not in live and h and t - h[-1][0] > 5.0]:
            self._hist.pop(tid, None)
        for key in [k for k in self._inside if k[0] not in live]:
            self._inside.pop(key)
        for ev in new:
            self._record(ev)
        return new

    def _relink(self, tid: int, box, t: float, current) -> None:
        """Give a new track the history of one that just vanished, if the new
        box is what that person would look like having fallen where they stood:
        lying down, on the spot where they were last seen upright."""
        x1, y1, x2, y2 = box
        h, w = y2 - y1, x2 - x1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        best, best_t = None, -1e9
        for old, hist in self._hist.items():
            if old in current or not hist:
                continue
            ot = hist[-1][0]
            if t - ot > self.FALL_RELINK_SEC:
                continue
            if h / max(w, 1.0) > 1.2:
                continue                       # not lying: someone else, or occlusion
            # How they stood in the second before they were lost. Not the last
            # box: that one is often mid-fall, squashed, and cut off by the
            # edge of the picture (UR Fall fall-01: 2.6, 2.0, 1.4, 1.2, gone),
            # and measuring from it missed his lying box by a pixel.
            stood = [p for p in hist if ot - p[0] <= 1.0
                     and p[4] / max(p[3], 1.0) >= self.FALL_UPRIGHT_ASPECT]
            # the new box lies where they stood, from the waist down
            if ot > best_t and any(abs(cx - p[1]) <= 0.5 * p[3] + 0.5 * w
                                   and p[2] - 0.1 * p[4] <= cy <= p[2] + 0.6 * p[4]
                                   and max(w, h) >= self.FALL_RELINK_MIN_LENGTH * p[4]
                                   for p in stood):
                best, best_t = old, ot
        if best is not None:
            self._hist[tid] = self._hist.pop(best)

    # ── detectors ────────────────────────────────────────────
    def _check_track(self, tid, hist, t, frame_id, box, zone, clock, inside=()):
        def emit(kind, severity, evidence, where=None):
            key = (tid, kind)
            if t - self._last_event.get(key, -1e9) < self.COOLDOWN_SEC:
                return None
            self._last_event[key] = t
            return kind, BehaviourEvent(kind, tid, t, frame_id,
                                        [float(v) for v in box], zone if where is None else where,
                                        float(min(max(severity, 0.0), 1.0)), evidence)

        out = []

        if "running" in self.enabled:
            win = [p for p in hist if t - p[0] <= self.RUN_WINDOW_SEC]
            # Seen at least four times (three steps, so one tracker jump cannot
            # carry the median) and in at least half the frames examined over
            # the window. Five sightings were required when every frame was
            # examined; at the 7 a second the live app manages, one missed
            # detection then silenced the rule: 3 of 12 labelled runners
            # caught instead of 5. The half keeps out tracks seen in a few
            # scattered frames of many, which at 25 a second raised a false flag.
            seen = sum(1 for x in self._times if t - x <= self.RUN_WINDOW_SEC)
            if (len(win) >= max(4, (seen + 1) // 2)
                    and win[-1][0] - win[0][0] >= 0.75 * self.RUN_WINDOW_SEC):
                dt = win[-1][0] - win[0][0]
                hmed = float(np.median([p[4] for p in win]))
                # In body heights of the person standing: someone who has just
                # fallen is not a smaller person, and dividing the twitches of a
                # box on the floor by its lying height read as running — three
                # times on UR Fall footage, every time after the fall.
                hstand = max(p[4] for p in hist if t - p[0] <= 2.0)
                hnorm = max(hmed, 0.7 * hstand)
                # Median of step speeds, not end-to-end distance: a tracker
                # that hands an id to someone else makes the box jump once,
                # and an end-to-end measure reads that one jump as a sprint.
                steps = [math.hypot(b[1] - a[1], b[2] - a[2]) / max(b[0] - a[0], 1e-3)
                         for a, b in zip(win, win[1:])]
                speed = float(np.median(steps)) / max(hnorm, 1.0)
                if speed >= self.RUN_HEIGHTS_PER_SEC and hmed >= self.SPEED_MIN_HEIGHT_PX:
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
                if speed >= self.COUNTER_MIN_HEIGHTS_PER_SEC and hmed >= self.SPEED_MIN_HEIGHT_PX:
                    ax, ay = self.one_way[zone]
                    cos = (vx * ax + vy * ay) / max(math.hypot(vx, vy), 1e-6)
                    if cos <= self.COUNTER_MIN_COS:
                        e = emit("counter_flow", 0.5 + 0.5 * (-cos),
                                 f"moving {math.degrees(math.acos(max(-1, min(1, cos)))):.0f} deg "
                                 f"from the one-way direction of {zone}")
                        if e:
                            out.append(e)

        if "intrusion" in self.enabled:
            now = clock or datetime.now()
            places = []
            if zone in self.restricted:
                start, end = self.restricted[zone]
                places.append((zone, f"{start}-{end}", _in_hours(now, start, end)))
            places += [(a.name, a.hours(), a.restricted(now)) for a in inside]
            names = {p[0] for p in places}
            for key in [k for k in self._inside if k[0] == tid and k[1] not in names]:
                self._inside.pop(key)                    # out again: the clock starts over
            for name, hours, closed in places:
                since = self._inside.setdefault((tid, name), t)
                if closed and t - since >= self.INTRUSION_DWELL_SEC:
                    e = emit("intrusion", 0.8, f"in {name} for {t - since:.1f} s, "
                             f"restricted {hours}", where=name)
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
    def add(self, kind: str, box: Sequence[float], evidence: str, severity: float = 0.6,
            frame_id: int = 0, track_id: int = -1, zone: str = "",
            at: Optional[float] = None) -> BehaviourEvent:
        """An event found by something else (left_objects.py), into the same
        queue, log and review."""
        ev = BehaviourEvent(kind, int(track_id), self.now() if at is None else float(at),
                            int(frame_id), [float(v) for v in box], zone,
                            float(min(max(severity, 0.0), 1.0)), evidence)
        self._record(ev)
        return ev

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
        self._times.clear()

    def _check_rate(self, t: float) -> None:
        """Measure frames examined per second; name the rules it starves."""
        ts = self._times
        if ts and t <= ts[-1]:
            ts.clear()                           # the clock restarted
        ts.append(t)
        if len(ts) < 10 or ts[-1] - ts[0] < 3.0:
            return
        self.rate = (len(ts) - 1) / (ts[-1] - ts[0])
        blind = [k for k, need in self.NEEDS_PER_SEC.items()
                 if k in self.enabled and self.rate < 0.95 * need]
        if blind != self.blind and self.log:
            for k in blind:
                if k not in self.blind:
                    self.log.warning(
                        "Behaviour: %.1f frames a second are being examined; %s needs "
                        "at least %.1f, so it cannot be flagged at this rate. Its "
                        "silence does not mean it did not happen. Lighten the load "
                        "(smaller input, identity off) or use a faster machine.",
                        self.rate, k, self.NEEDS_PER_SEC[k])
            for k in self.blind:
                if k not in blind:
                    self.log.info("Behaviour: %.1f frames a second — enough for %s again",
                                  self.rate, k)
        self.blind = blind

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
                "frames_camera_moving": self.frames_camera_moving,
                "frames_seen": self.frames_seen,
                "enabled": sorted(self.enabled),
                "rate": None if self.rate is None else round(self.rate, 1),
                "blind": list(self.blind),
            }


class CameraMotion:
    """Is the view itself moving? Background motion with people masked out.

    Tracks corners outside every person box from one sample to the next and
    takes the median shift: people walking do not move it, a pan, a zoom, a
    hand-held camera or a passing train that fills the frame does. Measured on
    real footage, as a share of frame width per 1/12 s:

        fixed cameras (promenade, store aisle, four Intel test clips)   ~0%
        a street with buses passing (Glasgow)                    1% of steps over 0.5%
        a metro platform as trains came and went (Madavara)     12% of steps over 0.5%
        a hand-held tour (Majerhat)                             96% of steps over 0.5%

    Every flag raised during motion on that footage was false. It matters for
    a PTZ camera above all: every person in view appears to run while it pans.
    """

    WIDTH = 640                     # work on a copy this wide
    SAMPLES_PER_SEC = 12.0
    SHIFT_LIMIT = 0.005             # share of width per 1/12 s
    HOLD_SEC = 0.6                  # stay "moving" this long after the last moving step
    MIN_POINTS = 15

    def __init__(self):
        self._prev = None           # (gray, mask, t)
        self._ahead = None          # (frame, gray, shift), from look()
        self._moving_until = -1e9
        self.last_shift = 0.0

    def _due(self, t: float) -> bool:
        return self._prev is None or t - self._prev[2] >= 1.0 / self.SAMPLES_PER_SEC

    def look(self, frame: np.ndarray, t: float) -> None:
        """The slow part of update(), ahead of it. It needs the last picture,
        with the people that were in it, and this one, but not yet the people in
        this one: the app does it beside the networks, on another thread, and
        update() gives what it gives without it."""
        if self._due(t):
            self._ahead = (frame, *self._flow(frame))

    def _flow(self, frame: np.ndarray):
        """(the picture small and grey, its shift since the last one as a share
        of its width). None for the shift: nothing to tell it by."""
        import cv2
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (self.WIDTH, max(1, int(round(h * self.WIDTH / float(w))))))
        gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self._prev is None or self._prev[0].shape != gray.shape:
            return gray, None
        pg, pm, _ = self._prev
        pts = cv2.goodFeaturesToTrack(pg, 300, 0.01, 8, mask=pm)
        if pts is None or len(pts) < self.MIN_POINTS:
            return gray, None
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(pg, gray, pts, None)
        good = st.ravel() == 1
        if good.sum() < self.MIN_POINTS:
            return gray, None
        d = (nxt[good] - pts[good]).reshape(-1, 2)
        return gray, float(np.hypot(*np.median(d, axis=0))) / self.WIDTH

    def update(self, frame: np.ndarray, boxes, t: float) -> bool:
        """True while the view is moving (or moved within HOLD_SEC)."""
        if not self._due(t):
            return t < self._moving_until
        ahead, self._ahead = self._ahead, None
        gray, shift = ahead[1:] if ahead is not None and ahead[0] is frame else self._flow(frame)
        s = self.WIDTH / float(frame.shape[1])
        mask = np.full(gray.shape, 255, np.uint8)
        if boxes is not None:
            for b in np.asarray(boxes, np.float32).reshape(-1, 4):
                x1, y1, x2, y2 = (b * s).astype(int)
                mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 0
        if shift is not None:
            dt = max(t - self._prev[2], 1e-3)
            self.last_shift = shift / (dt * self.SAMPLES_PER_SEC)
            if self.last_shift > self.SHIFT_LIMIT:
                self._moving_until = t + self.HOLD_SEC
        self._prev = (gray, mask, t)
        return t < self._moving_until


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
