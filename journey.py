# -*- coding: utf-8 -*-
"""Following one person through a site: which gate, which zone, in what order.

The problem this exists to solve is not detection. It is that a tracker ID is
not a person. Measured on this project's own footage, the tracker issues 8.47
distinct IDs for every person on screen, and the mean unbroken run is 37 frames
— about a second and a half. Ask "where did he go" using raw track IDs and the
answer is a second and a half long.

So this module keeps a layer above the tracker. A *person* is a chain of track
fragments stitched together by appearance, position and time. When a fragment
dies its signature is held for a few seconds; when a new fragment starts nearby
and looks the same, the two are joined and the journey continues across the
break.

Stitching is deliberately conservative, and it is wrong in both directions:

  * It misses joins. Someone who leaves the frame and returns in different
    light, or is occluded for longer than the window, starts a new journey.
  * It makes wrong joins. Two people dressed alike who pass through the same
    doorway seconds apart can be merged. In a prayer hall full of white robes
    that is not a corner case.

Every join records the similarity that produced it, so a journey can be audited
rather than believed. `JourneyTracker.stats()` reports how much stitching
happened; a high join rate on quiet footage means the threshold is too loose.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _hms(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{int(sec % 60):02d}"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity mapped to [0, 1]."""
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0) * 0.5 + 0.5)


@dataclass
class Event:
    """One thing that happened to a person, in video time."""
    kind: str                       # "gate" | "zone" | "match"
    detail: str                     # "Gate 2 entry" | "Prayer Hall Front" | ...
    at: float                       # seconds into the session
    frame_id: int = 0
    note: str = ""

    def line(self) -> str:
        n = f"  ({self.note})" if self.note else ""
        return f"{_hms(self.at)}  {self.detail}{n}"


@dataclass
class Person:
    """A chain of track fragments believed to belong to one person."""
    uid: int
    track_ids: List[int] = field(default_factory=list)
    events: List[Event] = field(default_factory=list)
    first_seen: float = 0.0
    last_seen: float = 0.0
    last_pos: Tuple[int, int] = (0, 0)
    last_h: float = 0.0                               # box height, px
    velocity: Tuple[float, float] = (0.0, 0.0)        # px per second
    signature: Optional[np.ndarray] = None
    joins: List[float] = field(default_factory=list)   # similarity of each stitch
    label: str = ""                                    # set on a watchlist candidate
    zone: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.last_seen - self.first_seen)

    def gates(self) -> List[Event]:
        return [e for e in self.events if e.kind == "gate"]

    def summary(self, so_far: bool = False) -> str:
        """One line: in through which gate, out through which. so_far: of
        somebody still in the picture, up to where they are."""
        g = self.gates()
        ent = next((e for e in g if "entry" in e.detail), None)
        ext = next((e for e in reversed(g) if "exit" in e.detail), None)
        parts = [ent.detail if ent else "not seen entering"]
        zones = [e.detail for e in self.events if e.kind == "zone"]
        if zones:
            parts.append(" -> ".join(zones[:6]))
        if ext or not so_far:
            parts.append(ext.detail if ext else "still inside, or lost")
        return "  |  ".join(parts)

    def route(self) -> str:
        """The journey as a person would tell it."""
        head = (f"Person #{self.uid}"
                + (f" — {self.label}" if self.label else "")
                + f"   seen {_hms(self.first_seen)}-{_hms(self.last_seen)}"
                  f"  ({self.duration:.0f}s, {len(self.track_ids)} fragments)")
        if self.joins:
            head += (f"\n  stitched across {len(self.joins)} break(s), "
                     f"weakest join {min(self.joins):.2f}")
        lines = [e.line() for e in self.events]
        return head + "\n" + ("\n".join(lines) if lines else "  (no events)")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "uid": self.uid,
            "label": self.label,
            "track_ids": list(self.track_ids),
            "first_seen": round(self.first_seen, 2),
            "last_seen": round(self.last_seen, 2),
            "duration_sec": round(self.duration, 2),
            "fragments": len(self.track_ids),
            "stitch_joins": [round(j, 3) for j in self.joins],
            "summary": self.summary(),
            "events": [{"kind": e.kind, "detail": e.detail,
                        "at": round(e.at, 2), "frame_id": e.frame_id,
                        "note": e.note} for e in self.events],
        }


class JourneyTracker:
    """Track fragments in, journeys out."""

    # A fragment is retired this long after its last sighting.
    LOST_SEC = 1.0
    # A person becomes a stitching candidate once unseen this long — a few
    # frames, so someone still on screen under another id is never a candidate.
    STITCH_MIN_GAP_SEC = 0.1
    # ...and stays one this long. Measured on real 640x360 footage, the same
    # person's appearance similarity falls fast with time: over the 0.95 bar
    # in about half of pairs under a second apart, and almost never beyond
    # four seconds. A longer window adds stranger candidates, not real joins.
    STITCH_WINDOW_SEC = 3.0
    # Appearance similarity a stitch must clear. Higher than the clothing
    # *match* threshold, because a wrong join here silently rewrites history:
    # it does not flag the wrong man, it tells you the right man went somewhere
    # he never went.
    STITCH_MIN_SIM = 0.95
    # Motion limits for a join, in units of the person's own height so they
    # hold at any distance from the camera. A walking adult covers about
    # half a body height a second; running, under two. The old fixed limit of
    # 600 px/s let a person "move" across most of a 640-px frame in a second,
    # and on real footage most of the joins it allowed were between different
    # people — checked by eye, crop beside crop.
    STITCH_MAX_HEIGHTS_PER_SEC = 2.0
    STITCH_MIN_REACH_HEIGHTS = 0.5     # slack for box jitter on short gaps
    STITCH_HEIGHT_RATIO = (0.8, 1.25)  # nobody changes size much in 3 s
    # Journeys older than this are dropped, so a camera left running for a week
    # does not accumulate them without bound.
    RETAIN_SEC = 1800.0
    MAX_PEOPLE = 400

    def __init__(self, logger=None):
        self.log = logger
        self._lock = threading.RLock()
        self.people: Dict[int, Person] = {}
        self._by_track: Dict[int, int] = {}          # track_id -> uid
        self._retired: Dict[int, float] = {}         # uid -> retirement time
        self._next_uid = 1
        self._t0 = time.monotonic()
        self._ext_t: Optional[float] = None
        self.stitch_attempts = 0
        self.stitch_joins = 0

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

    # ── ingest ───────────────────────────────────────────────
    def observe(self, track_id: int, box: np.ndarray, frame_id: int = 0,
                zone: str = "", signature: Optional[np.ndarray] = None,
                at: Optional[float] = None) -> int:
        """Record one sighting. Returns the person uid it belongs to."""
        t = self.now() if at is None else at
        cx = int((box[0] + box[2]) / 2)
        cy = int((box[1] + box[3]) / 2)
        h = float(box[3] - box[1])
        with self._lock:
            # Retire lapsed fragments FIRST. A track that has just been reissued
            # can only be stitched to a person who is already on the retired
            # list, and the person it belongs to lapsed on some earlier frame —
            # expiring afterwards meant the candidate was never there to find.
            self._expire(t)
            uid = self._by_track.get(int(track_id))
            if uid is None:
                uid = self._adopt(int(track_id), (cx, cy), t, signature, h)
            p = self.people[uid]
            dt = t - p.last_seen
            if 0 < dt < 1.0 and p.last_h > 0:
                vx = (cx - p.last_pos[0]) / dt
                vy = (cy - p.last_pos[1]) / dt
                p.velocity = (0.7 * p.velocity[0] + 0.3 * vx,
                              0.7 * p.velocity[1] + 0.3 * vy)
            p.last_seen = t
            p.last_pos = (cx, cy)
            p.last_h = h
            if signature is not None:
                # Slow EMA: the signature should describe the person across the
                # whole journey, not whichever crop arrived last. A vector of
                # another kind (another length) cannot be blended in, and
                # trying raised inside the identity pass, so it is ignored.
                if p.signature is None:
                    p.signature = signature
                elif p.signature.shape == signature.shape:
                    p.signature = 0.9 * p.signature + 0.1 * signature
            if zone and zone != p.zone:
                p.zone = zone
                p.events.append(Event("zone", zone, t, frame_id))
            self._expire(t)
            return uid

    def on_gate(self, track_id: int, gate_id: int, direction: str,
                frame_id: int = 0, at: Optional[float] = None) -> Optional[int]:
        """Record a gate crossing against whichever person owns this track."""
        t = self.now() if at is None else at
        with self._lock:
            uid = self._by_track.get(int(track_id))
            if uid is None:
                return None
            self.people[uid].events.append(
                Event("gate", f"Gate {gate_id} {direction}", t, frame_id))
            return uid

    def on_match(self, track_id: int, label: str, method: str, score: float,
                 frame_id: int = 0, at: Optional[float] = None) -> Optional[int]:
        """Attach a watchlist candidate to a journey, as an unconfirmed note."""
        t = self.now() if at is None else at
        with self._lock:
            uid = self._by_track.get(int(track_id))
            if uid is None:
                return None
            p = self.people[uid]
            p.label = label
            p.events.append(Event(
                "match", f"watchlist candidate: {label}", t, frame_id,
                note=f"via {method}, score {score:.2f}, UNCONFIRMED"))
            return uid

    # ── stitching ────────────────────────────────────────────
    def _adopt(self, track_id: int, pos: Tuple[int, int], t: float,
               signature: Optional[np.ndarray], h: float = 0.0) -> int:
        """Attach a new track fragment to an existing person, or start one."""
        uid = self._stitch(pos, t, signature, h)
        if uid is None:
            uid = self._next_uid
            self._next_uid += 1
            self.people[uid] = Person(uid=uid, first_seen=t, last_seen=t,
                                      last_pos=pos, signature=signature,
                                      last_h=h)
        else:
            self._retired.pop(uid, None)
        self.people[uid].track_ids.append(track_id)
        self._by_track[track_id] = uid
        return uid

    def _stitch(self, pos: Tuple[int, int], t: float,
                signature: Optional[np.ndarray], h: float = 0.0) -> Optional[int]:
        if signature is None:
            return None
        self.stitch_attempts += 1
        best_uid, best_sim = None, 0.0
        # ★ Candidates are everyone not seen for at least STITCH_MIN_GAP_SEC,
        # not only people already retired. Retirement takes LOST_SEC (1 s), but
        # a tracker reissues an id within a few frames — so the new fragment
        # always arrived before the person it belonged to was eligible, and was
        # filed as a stranger. On real footage that produced zero joins.
        for uid, p in list(self.people.items()):
            gap = t - p.last_seen
            if gap < self.STITCH_MIN_GAP_SEC or gap > self.STITCH_WINDOW_SEC:
                continue                       # still on screen, or too long ago
            if p.signature is None:
                continue
            ref_h = p.last_h if p.last_h > 0 else h
            if ref_h <= 0:
                continue
            if h > 0:
                lo, hi = self.STITCH_HEIGHT_RATIO
                if not lo <= h / ref_h <= hi:
                    continue                   # different size: different person
            # Where they would be now if they kept walking as they were, and
            # how far from there they could plausibly have got.
            px = p.last_pos[0] + p.velocity[0] * gap
            py = p.last_pos[1] + p.velocity[1] * gap
            reach = ref_h * max(self.STITCH_MIN_REACH_HEIGHTS,
                                self.STITCH_MAX_HEIGHTS_PER_SEC * gap)
            if math.hypot(pos[0] - px, pos[1] - py) > reach:
                continue                       # could not have got there
            sim = _cos(signature, p.signature)
            if sim > best_sim:
                best_uid, best_sim = uid, sim
        if best_uid is None or best_sim < self.STITCH_MIN_SIM:
            return None
        self.stitch_joins += 1
        self.people[best_uid].joins.append(best_sim)
        return best_uid

    def _expire(self, t: float) -> None:
        for tid, uid in list(self._by_track.items()):
            p = self.people.get(uid)
            if p is not None and t - p.last_seen > self.LOST_SEC:
                self._by_track.pop(tid, None)
                self._retired.setdefault(uid, p.last_seen)
        for uid, retired_at in list(self._retired.items()):
            if t - retired_at > max(self.STITCH_WINDOW_SEC, self.RETAIN_SEC):
                self._retired.pop(uid, None)
        if len(self.people) > self.MAX_PEOPLE:
            stale = sorted(self.people.items(), key=lambda kv: kv[1].last_seen)
            for uid, p in stale[:len(self.people) // 4]:
                if not p.label:                # never drop a flagged journey
                    self.people.pop(uid, None)
                    self._retired.pop(uid, None)

    # ── read ─────────────────────────────────────────────────
    def person(self, uid: int) -> Optional[Person]:
        with self._lock:
            return self.people.get(uid)

    def person_for_track(self, track_id: int) -> Optional[Person]:
        with self._lock:
            uid = self._by_track.get(int(track_id))
            return self.people.get(uid) if uid else None

    def flagged(self) -> List[Person]:
        """Journeys carrying a watchlist candidate, newest sighting first."""
        with self._lock:
            return sorted((p for p in self.people.values() if p.label),
                          key=lambda p: p.last_seen, reverse=True)

    def active(self, within_sec: float = 3.0) -> List[Person]:
        t = self.now()
        with self._lock:
            return [p for p in self.people.values()
                    if t - p.last_seen <= within_sec]

    def stats(self) -> Dict[str, Any]:
        """How much of this history was inferred rather than observed."""
        with self._lock:
            joins = [j for p in self.people.values() for j in p.joins]
            return {
                "people": len(self.people),
                "flagged": sum(1 for p in self.people.values() if p.label),
                "stitch_attempts": self.stitch_attempts,
                "stitch_joins": self.stitch_joins,
                "join_rate": round(self.stitch_joins / max(self.stitch_attempts, 1), 3),
                "weakest_join": round(min(joins), 3) if joins else None,
            }

    def report(self, path: str, limit: int = 50) -> str:
        """Write the journeys out. Flagged people first."""
        with self._lock:
            people = sorted(self.people.values(),
                            key=lambda p: (p.label == "", -p.last_seen))[:limit]
            st = self.stats()
        lines = [
            "CROWD MASTER v3 - JOURNEY REPORT",
            f"generated {datetime.now().isoformat(timespec='seconds')}",
            "",
            "Every journey below is assembled from tracker fragments joined by",
            "appearance. Joins are listed per person. A journey with joins is a",
            "reconstruction, not an observation - check the clips before acting.",
            "",
            (f"people {st['people']} | flagged {st['flagged']} | "
             f"stitch joins {st['stitch_joins']}/{st['stitch_attempts']} "
             f"({st['join_rate']:.1%}) | weakest join {st['weakest_join']}"),
            "=" * 72, "",
        ]
        for p in people:
            lines.append(p.route())
            lines.append("  => " + p.summary())
            lines.append("")
        text = "\n".join(lines)
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        except Exception as e:
            if self.log:
                self.log.warning(f"Journey report failed: {e}")
        return text
