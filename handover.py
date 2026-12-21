# -*- coding: utf-8 -*-
"""Handing a flagged person from one camera to the next.

One process watches one camera. The cameras of a site share a folder, and each
writes there what it flagged: a picture, what the person's body and clothes
look like as numbers, where and when. The other cameras read it and, for the
next few minutes, compare whoever comes into their view. The best look-alike is
put in front of the operator beside the picture from the first camera:

    looks like the person flagged at GATE 1, 40 s ago (running). Same person?

It never says that it is the same person. What it can do was measured
(tools/measure_handover.py, 25 people in three cameras, two recordings): of 150
hand-overs to a camera with another angle the right person was put forward in
82 to 85%, and a wrong one 0.13 to 0.29 times per case, with 24 other people
passing. That is research footage with everybody walking up to the camera, so
expect less of a real site, and measure it there.

Rules it keeps:

  * Everything v3 flags is handed over: watchlist candidates, behaviour flags,
    restricted areas, the person who was beside a bag that was left, and
    somebody the operator marks by hand.
  * A look-alike nobody has confirmed does not change who is being looked for.
    People are compared with the picture from the first camera and with
    sightings a person confirmed, or one wrong suggestion would send every
    camera after the wrong person.
  * Only an operator closes a case, under their name, and that stops the search
    on all cameras. After WINDOW_SEC without a sighting it stops by itself.
  * No face template is made of somebody who was only flagged. Faces are
    compared for the enrolled watchlist, which the cameras of a site share.
  * Pictures and numbers are deleted after KEEP_HOURS.

In the folder:

    notices/<camera>.jsonl    what a camera reported; only it writes there
    people/*.jpg              pictures the notices point to
    cameras/<camera>.json     when each camera last reported, and its methods

A camera that stopped reporting is named on screen: no word from it does not
mean that nobody was there.
"""

from __future__ import annotations

import base64
import csv
import json
import os
import queue
import socket
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Everything v3 can flag. "marked" is a person the operator pointed at.
KINDS = ("watchlist", "running", "fall", "loitering", "counter_flow",
         "tailgating", "intrusion", "left_object", "marked")

Vectors = Dict[str, np.ndarray]


# ══════════════════════════════════════════════════════════════
#  WHAT IS KNOWN ABOUT ONE FLAGGED PERSON
# ══════════════════════════════════════════════════════════════
@dataclass
class Sighting:
    """Somebody at another camera who looks like the person of a case."""
    id: str
    camera: str
    first: float
    last: float
    score: float
    looks: int = 0
    picture: str = ""
    person: str = ""
    vec: Vectors = field(default_factory=dict)
    to: List[str] = field(default_factory=list)
    left: str = ""
    by: str = ""                        # "watchlist": found by the list, not by likeness
    same: Optional[bool] = None         # the operator's answer; None: not asked yet
    operator: str = ""


@dataclass
class Case:
    """One flagged person, followed over the cameras of a site."""
    id: str
    camera: str
    kinds: List[str]
    label: str
    evidence: str
    at: float                           # site time of the flag
    last: float                         # last seen at that camera
    subject: str = ""                   # watchlist id, for watchlist candidates
    person: str = ""
    picture: str = ""
    vec: Vectors = field(default_factory=dict)
    looks: int = 0
    to: List[str] = field(default_factory=list)
    left: str = ""
    sure: Optional[bool] = None         # the flag itself was confirmed
    closed: str = ""
    operator: str = ""
    sightings: Dict[str, Sighting] = field(default_factory=dict)

    def places(self) -> List[Tuple[float, str, bool, List[str], str]]:
        """(when, camera, certain, next cameras, how they left), oldest first.
        The first camera saw the person it flagged, so that one is certain."""
        out = [(self.last, self.camera, True, self.to, self.left)]
        out += [(s.last, s.camera, bool(s.same), s.to, s.left)
                for s in self.sightings.values() if s.same is not False]
        return sorted(out, key=lambda p: p[0])

    def certain(self) -> Tuple[float, str, bool, List[str], str]:
        return [p for p in self.places() if p[2]][-1]

    def expires(self, window: float) -> float:
        """An unconfirmed look-alike keeps a case open too, but not for ever:
        a chain of wrong ones would never end."""
        return min(self.places()[-1][0] + window, self.certain()[0] + 4 * window)

    def wanted_at(self, camera: str) -> bool:
        """Is this camera one that should look for them?"""
        if self.closed or self.certain()[1] == camera:
            return False
        return any(not to or camera in to for _, cam, _, to, _ in self.places() if cam != camera)

    def references(self) -> List[Tuple[str, Vectors]]:
        """(camera, numbers) of every picture that is certainly them."""
        return [(c, v) for c, v in [(self.camera, self.vec)]
                + [(s.camera, s.vec) for s in self.sightings.values() if s.same] if v]


class CaseBook:
    """The cases, put together from what all cameras wrote. Every camera reads
    the same notices, so every camera ends up with the same book."""

    def __init__(self):
        self.cases: Dict[str, Case] = {}
        self._seen: set = set()

    def apply(self, m: Dict[str, Any]) -> bool:
        """Take in one notice. False: it is about a case not known (yet)."""
        mid = str(m.get("id", ""))
        if not mid or mid in self._seen:
            return True
        kind, cid, at = m.get("type"), str(m.get("case", "")), float(m.get("at", 0.0))
        case = self.cases.get(cid)
        if kind == "flag":
            if case is None:
                self.cases[cid] = Case(
                    id=cid, camera=str(m["camera"]), kinds=[str(m["kind"])],
                    label=str(m.get("label", "")), evidence=str(m.get("evidence", "")),
                    at=at, last=at, subject=str(m.get("subject", "")),
                    person=str(m.get("person", "")),
                    picture=str(m.get("picture", "")), vec=unpack(m.get("vec")),
                    looks=int(m.get("looks", 0)), to=[str(c) for c in m.get("to", [])])
            else:                                  # the same person did something else too
                if m["kind"] not in case.kinds:
                    case.kinds.append(str(m["kind"]))
                    case.evidence = str(m.get("evidence", "")) or case.evidence
                    case.label = str(m.get("label", "")) or case.label
                case.last = max(case.last, at)
        elif case is None:
            return False
        elif kind == "look":                       # a better picture, or still in view
            sid = m.get("sighting")
            target = case.sightings.get(sid) if sid else case
            if target is None:
                return False
            target.last = max(target.last, at)
            target.left = str(m.get("left", ""))
            if m.get("vec"):
                target.vec, target.looks = unpack(m["vec"]), int(m.get("looks", 0))
            if m.get("picture"):
                target.picture = str(m["picture"])
            if sid and "score" in m:
                target.score = max(target.score, float(m["score"]))
        elif kind == "seen":
            sid = str(m["sighting"])
            if sid not in case.sightings:
                case.sightings[sid] = Sighting(
                    id=sid, camera=str(m["camera"]), first=float(m.get("first", at)), last=at,
                    score=float(m.get("score", 0.0)), looks=int(m.get("looks", 0)),
                    picture=str(m.get("picture", "")), person=str(m.get("person", "")),
                    vec=unpack(m.get("vec")), to=[str(c) for c in m.get("to", [])],
                    by=str(m.get("by", "")))
        elif kind == "decision":
            s = case.sightings.get(str(m["sighting"]))
            if s is None:
                return False
            s.same, s.operator = bool(m["same"]), str(m.get("operator", ""))
        elif kind == "confirm":
            case.sure = True
            case.operator = str(m.get("operator", ""))
        elif kind == "close":
            # One of several things they were flagged for was a false alarm:
            # the others still stand.
            only = str(m.get("kind", ""))
            if only in case.kinds and len(case.kinds) > 1:
                case.kinds.remove(only)
            else:
                case.closed = str(m.get("why", "")) or "closed"
            case.operator = str(m.get("operator", ""))
        self._seen.add(mid)
        return True

    def open(self, now: float, window: float) -> List[Case]:
        """Cases still being looked for, newest first."""
        out = [c for c in self.cases.values()
               if not c.closed and c.at <= now + 2.0 and now <= c.expires(window)]
        return sorted(out, key=lambda c: -c.at)

    def forget(self, before: float) -> None:
        for cid in [c.id for c in self.cases.values() if c.places()[-1][0] < before]:
            self.cases.pop(cid, None)


# ══════════════════════════════════════════════════════════════
#  THE SHARED FOLDER
# ══════════════════════════════════════════════════════════════
class SiteBoard(threading.Thread):
    """Reads and writes the shared folder, on its own thread: a slow network
    drive must not hold up the pictures.

    One writer per file, so cameras need no server and no locks. A reader takes
    whole lines only, and starts a file again when its owner rewrote it.
    """

    POLL_SEC = 0.5
    BEAT_SEC = 5.0
    SILENT_SEC = 20.0                   # no word for this long: say so
    CLEAN_SEC = 600.0

    def __init__(self, folder: str, camera: str, clock: Callable[[], float],
                 on_message: Callable[[Dict[str, Any]], bool], live: bool = True,
                 probes: Optional[Vectors] = None, keep_hours: float = 24.0, logger=None):
        super().__init__(name="SiteBoard", daemon=True)
        self.folder = Path(folder)
        self.log = logger
        self.clock, self.on_message, self.live = clock, on_message, live
        self.keep_hours = keep_hours
        self.run_id = uuid.uuid4().hex[:8]
        for sub in ("notices", "people", "cameras"):
            (self.folder / sub).mkdir(parents=True, exist_ok=True)
        self.camera = self._own_name(slug(camera) or "camera")
        self.file = self.folder / "notices" / f"{self.camera}.jsonl"
        self.probes = {k: [round(float(x), 4) for x in v] for k, v in (probes or {}).items()}
        self.cameras: Dict[str, Dict[str, Any]] = {}    # the others, as last heard
        self._heard: Dict[str, Tuple[str, float]] = {}  # (its stamp, when that changed here)
        self._read: Dict[str, Tuple[str, int]] = {}     # file -> (its header, bytes taken)
        self._later: List[Dict[str, Any]] = []          # not due yet, or not understood yet
        self._out: "queue.Queue" = queue.Queue()
        self._n = 0
        self._halt = threading.Event()
        self._warned: set = set()
        self._open_own_file()

    # ── names ────────────────────────────────────────────────
    def _own_name(self, name: str) -> str:
        """Two processes writing one file would lose each other's notices."""
        base, n = name, 1
        while True:
            try:
                d = json.loads((self.folder / "cameras" / f"{name}.json").read_text(encoding="utf-8"))
            except Exception:
                return name
            fresh = abs(time.time() - float(d.get("wall", 0))) < 3 * self.BEAT_SEC
            same_host = d.get("host") == socket.gethostname()
            if d.get("stopped") or not fresh or (same_host and not _alive(d.get("pid"))):
                return name
            n += 1
            name = f"{base}-{n}"
            if self.log:
                self.log.warning("Hand-over: another running process is already the camera "
                                 "'%s' of this site; this one calls itself '%s'. Give each "
                                 "its own CROWD_MASTER_CAMERA.", base, name)

    # ── writing ──────────────────────────────────────────────
    def _open_own_file(self) -> None:
        """A recording played again replaces what it reported before; a live
        camera adds to it, and picks its cases up where it left off."""
        if self.live and self.file.exists():
            return
        self._replace(self.file, json.dumps({"camera": self.camera, "run": self.run_id}) + "\n")

    def post(self, what: str, case: str, at: Optional[float] = None,
             picture: Optional[bytes] = None, **more) -> Dict[str, Any]:
        """Queue a notice. Returns it, so the sender can take it in at once."""
        self._n += 1
        m = {"id": f"{self.camera}-{self.run_id}-{self._n}", "type": what, "case": case,
             "camera": self.camera, "at": round(self.clock() if at is None else at, 3), **more}
        if picture:
            m["picture"] = f"people/{slug(case)}_{self.camera}_{self._n}.jpg"
        self._out.put((m, picture))
        return m

    def _write(self) -> None:
        lines = []
        while True:
            try:
                m, picture = self._out.get_nowait()
            except queue.Empty:
                break
            if picture:                            # first, so no reader finds it missing
                try:
                    (self.folder / m["picture"]).write_bytes(picture)
                except OSError as e:
                    self._warn("picture", f"cannot write pictures ({e})")
                    m.pop("picture")
            lines.append(json.dumps(m, ensure_ascii=False, separators=(",", ":")))
        if not lines:
            return
        data = ("\n".join(lines) + "\n").encode("utf-8")
        for _ in range(20):
            try:
                with open(self.file, "ab") as f:
                    f.write(data)
                return
            except OSError as e:
                err = e
                time.sleep(0.1)
        self._warn("write", f"cannot write to {self.file} ({err}); other cameras do not "
                            "get this camera's flags")

    def _beat(self, stopped: bool = False) -> None:
        d = {"camera": self.camera, "wall": round(time.time(), 2), "site_time": round(self.clock(), 2),
             "live": self.live, "host": socket.gethostname(), "pid": os.getpid(),
             "run": self.run_id, "probes": self.probes, "stopped": stopped}
        self._replace(self.folder / "cameras" / f"{self.camera}.json", json.dumps(d))

    def _replace(self, path: Path, text: str) -> None:
        tmp = path.with_name(f".{path.name}.{self.run_id}")
        try:
            tmp.write_text(text, encoding="utf-8", newline="\n")
        except OSError as e:
            return self._warn("folder", f"cannot write in {path.parent} ({e})")
        for _ in range(10):                        # Windows refuses while somebody reads it
            try:
                return os.replace(tmp, path)
            except OSError:
                time.sleep(0.05)
        try:
            tmp.unlink()
        except OSError:
            pass

    # ── reading ──────────────────────────────────────────────
    def _read_new(self) -> List[Dict[str, Any]]:
        out = []
        for p in sorted((self.folder / "notices").glob("*.jsonl")):
            try:
                with open(p, "rb") as f:
                    head = f.readline()
                    if not head.endswith(b"\n"):
                        continue
                    was, pos = self._read.get(p.name, ("", 0))
                    if head.decode("utf-8", "replace") != was:
                        was, pos = head.decode("utf-8", "replace"), len(head)
                    f.seek(0, 2)
                    if f.tell() < pos:
                        pos = len(head)            # its owner cut it short
                    f.seek(pos)
                    data = f.read()
            except OSError:
                continue
            whole = data[:data.rfind(b"\n") + 1]   # the last line may still be on its way
            self._read[p.name] = (was, pos + len(whole))
            for line in whole.splitlines():
                try:
                    m = json.loads(line)
                    if isinstance(m, dict) and "type" in m:
                        out.append(m)
                except ValueError:
                    self._warn(f"line {p.name}", f"an unreadable line in {p.name} was skipped")
        return out

    def _deliver(self) -> None:
        """Hand on what is due. A recording catches up with notices as its own
        clock reaches them, so cameras can be played one after another."""
        now = self.clock()
        todo, self._later = self._later + self._read_new(), []
        todo.sort(key=lambda m: float(m.get("at", 0.0)))
        for m in todo:
            if float(m.get("at", 0.0)) > now + (60.0 if self.live else 0.0):
                self._later.append(m)
                continue
            try:
                known = self.on_message(m)
            except Exception as e:
                self._warn("notice", f"a notice was not understood ({type(e).__name__}: {e})")
                continue
            # A decision can arrive before the case it is about: another file.
            if not known and now - float(m.get("at", 0.0)) < 3600:
                self._later.append(m)

    def _hear(self) -> None:
        for p in (self.folder / "cameras").glob("*.json"):
            if p.stem == self.camera:
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                stamp = f"{d['run']} {d['wall']}"
            except Exception:
                continue
            new = p.stem not in self._heard or self._heard[p.stem][0] != stamp
            if new:
                known = p.stem in self._heard
                self._heard[p.stem] = (stamp, time.monotonic())
                self.cameras[p.stem] = d
                off = time.time() - float(d["wall"])
                if known and d.get("live") and self.live and abs(off) > 10:
                    self._warn(f"clock {p.stem}",
                               f"the clock of camera '{p.stem}' is {abs(off):.0f} s "
                               f"{'behind' if off > 0 else 'ahead of'} this one; set both "
                               "right, or times and search windows are wrong")

    def silent(self) -> List[str]:
        """Live cameras that stopped reporting without saying goodbye."""
        now = time.monotonic()
        return sorted(n for n, d in list(self.cameras.items())
                      if d.get("live") and not d.get("stopped")
                      and (now - self._heard[n][1] > self.SILENT_SEC
                           or time.time() - float(d["wall"]) > 60 + self.SILENT_SEC))

    # ── housekeeping ─────────────────────────────────────────
    def _clean(self) -> None:
        """Delete what is older than keep_hours, notices and pictures."""
        old = time.time() - self.keep_hours * 3600
        for p in (self.folder / "people").glob("*.jpg"):
            try:
                if p.stat().st_mtime < old:
                    p.unlink()
            except OSError:
                pass
        for p in (self.folder / "notices").glob("*.jsonl"):
            try:
                if p != self.file and p.stat().st_mtime < old:
                    p.unlink()                     # a camera that is no longer used
            except OSError:
                pass
        if not self.live:
            return
        try:
            lines = self.file.read_text(encoding="utf-8").splitlines()
            keep = [ln for ln in lines[1:] if float(json.loads(ln).get("at", 0)) >= old]
        except (OSError, ValueError):
            return
        if len(keep) < len(lines) - 1:
            head = json.dumps({"camera": self.camera, "run": uuid.uuid4().hex[:8]})
            self._replace(self.file, "\n".join([head] + keep) + "\n")

    def _warn(self, key: str, text: str) -> None:
        if key not in self._warned and self.log:
            self._warned.add(key)
            self.log.warning("Hand-over: %s", text)

    # ── thread ───────────────────────────────────────────────
    def turn(self) -> None:
        """One round: write, then read."""
        self._write()
        self._hear()
        self._deliver()

    def run(self) -> None:
        beat = clean = -1e9
        while not self._halt.is_set():
            try:
                if time.monotonic() - beat >= self.BEAT_SEC:
                    beat = time.monotonic()
                    self._beat()
                self.turn()
                if time.monotonic() - clean >= self.CLEAN_SEC:
                    clean = time.monotonic()
                    self._clean()
            except Exception as e:                 # a full disk, a lost network drive
                self._warn("turn", f"the shared folder failed ({type(e).__name__}: {e}); "
                                   "trying again")
            self._halt.wait(self.POLL_SEC)
        try:
            self._write()
            self._beat(stopped=True)
        except Exception as e:
            self._warn("stop", f"the last notices were not written ({e})")

    def stop(self) -> None:
        self._halt.set()
        if self.is_alive():
            self.join(timeout=5.0)


# ══════════════════════════════════════════════════════════════
#  ONE CAMERA'S SIDE OF IT
# ══════════════════════════════════════════════════════════════
@dataclass
class _Person:
    """Somebody this camera has seen in the last few minutes."""
    key: str
    first: float
    last: float
    box: List[float]
    looks: deque = field(default_factory=lambda: deque(maxlen=12))
    n: int = 0                          # looks taken, all told
    tried: float = -1e9
    picture: Optional[bytes] = None
    quality: float = 0.0
    sent_quality: float = 0.0
    sent_looks: int = 0
    gate: str = ""
    track: int = -1
    mean: Vectors = field(default_factory=dict)


class HandOver:
    """Reports this camera's flags and looks for the other cameras' people."""

    WINDOW_SEC = 300.0                  # look for this long after the last sighting
    MEMORY_SEC = 240.0                  # somebody can be flagged after they left
    # A look is one set of numbers. Averaging several is what makes them worth
    # comparing: on ChokePoint the right person came first of 25 in 47-52% of
    # tries on one look and in 93-97% on four.
    LOOK_SEC = 0.25
    MIN_LOOKS = 4
    LOOKS_PER_FRAME = 1                 # 3 while somebody is being looked for
    # Standard deviations above a typical stranger. At 2.2 the right person was
    # put forward in 82-85% of hand-overs, with 0.13-0.29 wrong suggestions a
    # case; at 2.0, 86-91% and 0.19-0.41; at 2.4, 75-79% and 0.08-0.22.
    # End to end, with the app's detector, tracker and rate
    # (tools/measure_handover.py, 73 cases): 82% with people 387 px tall, 85%
    # at 97 px, 78% at 70 px, 59% at 54 px; 0.15-0.23 wrong suggestions a case.
    THRESHOLD = 2.2
    # Clothes alone, where the body network is not available: 22-28% of the
    # right people at 1% of strangers. Worth a look, little more.
    THRESHOLD_CLOTHING = 2.35
    # The body network tells cameras apart better than clothes do (first of 25:
    # 144 of 150 against 73), but the two together are best.
    WEIGHTS = {"reid": 0.75, "clothing_wb": 0.25}
    # The watchlist uses the network from 96 px. Between cameras it held at 44
    # px (the same recordings made smaller: 146 of 150 first), so it is used
    # from where clothing starts too.
    MIN_HEIGHT = 48.0
    MAX_HIDDEN = 0.35                   # share of a box behind somebody else
    SHOW_TOP = 5
    GONE_SEC = 1.5
    REPORT_SEC = 3.0                    # how often "still here" is repeated

    def __init__(self, folder: str, camera: str, engine=None,
                 look: Optional[Callable[[np.ndarray, Sequence[float]], Vectors]] = None,
                 to: Sequence[str] = (), kinds: Sequence[str] = KINDS,
                 window_sec: Optional[float] = None, live: bool = True,
                 start: Optional[float] = None, keep_hours: float = 24.0,
                 data_dir: str = "", on_suggest: Optional[Callable[[Case, Sighting], None]] = None,
                 logger=None, threaded: bool = True):
        self.log = logger
        self.on_suggest = on_suggest
        self.engine = engine
        self._look = look or (self._engine_look if engine is not None else None)
        self.norm = dict(getattr(engine, "fusion_norm", None) or
                         {"reid": (0.6692, 0.0688), "clothing_wb": (0.7516, 0.0850)})
        self.to = [slug(c) for c in to if slug(c)]
        self.kinds = set(kinds)
        if window_sec:
            self.WINDOW_SEC = float(window_sec)
        self.live = live
        self._start = time.time() if start is None else float(start)
        self._t = 0.0                              # this camera's own clock, seconds
        self._lock = threading.RLock()
        self.book = CaseBook()
        self.people: Dict[str, _Person] = {}
        self._of_track: Dict[int, str] = {}
        self._mine: Dict[str, str] = {}            # person here -> the case this camera opened
        self._seen_as: Dict[Tuple[str, str], str] = {}   # (case, person here) -> sighting
        self._reported: Dict[str, Tuple[float, bool]] = {}   # case or sighting -> (when told, gone)
        # case -> person -> (score, what it had to reach, what it was made from)
        self._scores: Dict[str, Dict[str, Tuple[float, float, Tuple[int, int]]]] = {}
        self._put_away: set = set()                # cards hidden without an answer
        self._trail: deque = deque()               # (t, person -> box), twice a second
        self._pictures: Dict[str, Any] = {}
        self._n_cases = 0
        self._csv = Path(data_dir) / "handover.csv" if data_dir else None
        self.put_forward = 0
        self.board = SiteBoard(folder, camera, self.now, self._take_in, live=live,
                               probes={k: v for k, v in (getattr(engine, "probes", None) or {}).items()
                                       if k in self.WEIGHTS},
                               keep_hours=keep_hours, logger=logger)
        self.camera = self.board.camera
        if threaded:
            self.board.start()

    # ── time ─────────────────────────────────────────────────
    def now(self) -> float:
        """Site time: the same for all cameras, in seconds since 1970. A live
        camera reads the clock; a recording counts from when it was made."""
        return time.time() if self.live else self._start + self._t

    # ── per frame (detection thread) ─────────────────────────
    def update(self, frame: np.ndarray, boxes, ids, t: float,
               person_of: Optional[Dict[int, int]] = None,
               crossings: Sequence[Tuple[int, int, str]] = ()) -> None:
        """Feed one examined frame: who is in view, and where. The numbers are
        made outside the lock: the screen asks for the card meanwhile, and a
        look on the GPU takes about 10 ms."""
        with self._lock:
            self._t = float(t)
            now = self.now()
            here = self._note(boxes, ids, now, person_of or {})
            for tid, gate, direction in crossings:
                p = self.people.get(self._of_track.get(int(tid), ""))
                if p is not None:
                    p.gate = f"through gate {gate} ({direction})"
            todo = self._due(frame, boxes, here, now)
        got = []
        for key, box in todo:
            try:
                vec = {k: v for k, v in self._look(frame, box).items() if k in self.WEIGHTS}
            except Exception as e:                 # a look must not stop the counting
                self.board._warn("look", f"a look failed ({type(e).__name__}: {e})")
                vec = {}
            got.append((key, vec))
        with self._lock:
            for key, vec in got:
                p = self.people.get(key)
                if p is not None and vec:
                    p.looks.append(vec)
                    p.n += 1
                    p.mean = _mean(p.looks)
            self._report(now, frame.shape)
            self._compare(now)

    def _note(self, boxes, ids, now, person_of) -> Dict[str, int]:
        here: Dict[str, int] = {}
        self._of_track.clear()
        if ids is not None:
            for i, tid in enumerate(ids):
                tid = int(tid)
                if tid < 0:
                    continue
                key = f"P{person_of[tid]}" if tid in person_of else f"t{tid}"
                box = [float(v) for v in boxes[i]]
                p = self.people.get(key)
                if p is None:
                    p = self.people[key] = _Person(key, now, now, box)
                p.last, p.box, p.track = now, box, tid
                self._of_track[tid] = key
                here[key] = i
        for key in [k for k, p in self.people.items() if now - p.last > self.MEMORY_SEC]:
            self.people.pop(key)
        if not self._trail or self._t - self._trail[-1][0] >= 0.5 or self._t < self._trail[-1][0]:
            self._trail.append((self._t, {k: self.people[k].box for k in here}))
            while self._t - self._trail[0][0] > self.MEMORY_SEC or self._t < self._trail[0][0]:
                self._trail.popleft()
        return here

    def _due(self, frame, boxes, here: Dict[str, int], now: float) -> List[Tuple[str, List[float]]]:
        """Who gets a look this frame. A few a frame, where they are worth
        most: people this camera flagged, then whoever was looked at least.
        Pictures are kept on the way."""
        if not here:
            return []
        wanted = any(c.wanted_at(self.camera) for c in self.book.open(now, self.WINDOW_SEC))
        due = [(0 if k in self._mine else 1, min(self.people[k].n, 12), self.people[k].tried, k)
               for k in here if now - self.people[k].tried >= self.LOOK_SEC * 0.9]
        all_boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        budget = 3 if wanted else self.LOOKS_PER_FRAME
        out: List[Tuple[str, List[float]]] = []
        for _, _, _, key in sorted(due):
            if len(out) >= budget:
                break
            p = self.people[key]
            p.tried = now
            hidden = _hidden(here[key], all_boxes)
            self._keep_picture(frame, p, hidden)
            if (self._look is None or p.box[3] - p.box[1] < self.MIN_HEIGHT
                    or hidden > self.MAX_HIDDEN):
                continue
            out.append((key, list(p.box)))
        return out

    def _engine_look(self, frame, box) -> Vectors:
        out: Vectors = {}
        b = np.asarray(box, np.float32)
        cloth = self.engine.backends.get("clothing")
        if cloth is not None:
            v = cloth.embed_balanced(frame, b)
            if v is not None:
                out["clothing_wb"] = v
        reid = self.engine.backends.get("reid")
        if reid is not None:
            v = reid.embed(frame, b)
            if v is not None:
                out["reid"] = v
        return out

    def _keep_picture(self, frame, p: _Person, hidden: float) -> None:
        """The clearest picture so far, for the operator at the next camera."""
        import cv2
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = p.box
        cut = x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2
        q = (y2 - y1) * (1.0 - hidden) * (0.6 if cut else 1.0)
        if p.picture is not None and q < 1.15 * p.quality:
            return
        mx, my = 0.15 * (x2 - x1), 0.06 * (y2 - y1)
        crop = frame[int(max(0, y1 - my)):int(min(h, y2 + my)) + 1,
                     int(max(0, x1 - mx)):int(min(w, x2 + mx)) + 1]
        if crop.size == 0:
            return
        s = min(1.0, 360.0 / crop.shape[0])
        if s < 1.0:
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), 360), interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            p.picture, p.quality = data.tobytes(), q

    # ── this camera's flags ──────────────────────────────────
    def flag(self, kind: str, track: int = -1, evidence: str = "", label: str = "",
             person: str = "", subject: str = "") -> str:
        """Somebody was flagged here: tell the other cameras. `person` names
        them when they are no longer in view (who_was_at). Returns the case id,
        "" when there is nobody to hand over."""
        if kind not in self.kinds:
            return ""
        with self._lock:
            key = person or self._of_track.get(int(track), "")
            p = self.people.get(key)
            if p is None:
                return ""
            now = self.now()
            live = self.book.open(now, self.WINDOW_SEC)
            if subject:                            # the same wanted person, at two cameras
                case = next((c for c in live if c.subject == subject), None)
                if case is not None and case.camera != self.camera:
                    self._found_again(case, p, evidence, now)
                    return case.id
                if case is not None:
                    self._mine[key] = case.id
            case = next((c for c in live if c.id == self._mine.get(key)), None)
            if case is not None and kind in case.kinds:
                return case.id                     # already told
            first = case is None
            if first:
                self._n_cases += 1
                cid = f"{self.camera}-{datetime.fromtimestamp(now):%H%M%S}-{self.board.run_id[:4]}{self._n_cases}"
                self._mine[key] = cid
            else:
                cid = case.id
            self._send("flag", cid, at=p.last, kind=kind, label=label, evidence=evidence, person=key,
                       subject=subject or None, to=self.to, looks=p.n,
                       vec=pack(p.mean) if first else None, picture=p.picture if first else None)
            p.sent_quality, p.sent_looks = p.quality, p.n
            self._reported[cid] = (now, False)
            self._audit("flagged", cid, kind, f"{label or key}: {evidence}")
            if first and self.log:
                self.log.info("Hand-over: %s (%s) goes to %s", key, kind.replace("_", " "),
                              ", ".join(self.to) or "every camera of the site")
            return cid

    def who_was_at(self, box: Sequence[float], t: float, before: float = 4.0, after: float = 1.5,
                   reach: float = 0.5) -> str:
        """The one person who was by this spot around time t (the clock given to
        update). "" if it was nobody, or several: then nothing says which."""
        with self._lock:
            near = set()
            for at, people in self._trail:
                if t - before <= at <= t + after:
                    for key, b in people.items():
                        r = reach * max(b[3] - b[1], b[2] - b[0])
                        if (b[0] - r <= box[2] and b[2] + r >= box[0]
                                and b[1] <= box[3] and b[3] + r >= box[1]):
                            near.add(key)
            return near.pop() if len(near) == 1 else ""

    def _report(self, now: float, shape) -> None:
        """Tell the others where this camera's people are, and when they left."""
        for key, cid in list(self._mine.items()):
            self._report_one(now, shape, key, cid, None)
        for (cid, key), sid in list(self._seen_as.items()):
            self._report_one(now, shape, key, cid, sid)

    def _report_one(self, now, shape, key, cid, sid) -> None:
        case, p = self.book.cases.get(cid), self.people.get(key)
        told = self._reported.get(sid or cid)
        if case is None or p is None or case.closed or told is None:
            return
        gone = now - p.last > self.GONE_SEC
        if gone and not told[1]:                   # say how, once
            self._reported[sid or cid] = (now, True)
            self._send("look", cid, at=p.last, left=p.gate or _side(p.box, shape), **self._about(p, sid))
        elif not gone and now - told[0] >= self.REPORT_SEC:
            self._reported[sid or cid] = (now, False)
            self._send("look", cid, at=p.last, **self._about(p, sid))

    def _about(self, p: _Person, sid: Optional[str]) -> Dict[str, Any]:
        """What is new about somebody already reported."""
        out: Dict[str, Any] = {"sighting": sid} if sid else {}
        if p.mean and p.n > p.sent_looks and p.sent_looks < p.looks.maxlen:
            out["vec"], out["looks"], p.sent_looks = pack(p.mean), p.n, p.n
        if p.quality > 1.1 * p.sent_quality:
            out["picture"], p.sent_quality = p.picture, p.quality
        return out

    # ── the other cameras' people ────────────────────────────
    def _compare(self, now: float) -> None:
        for case in self.book.open(now, self.WINDOW_SEC)[:30]:
            if not case.wanted_at(self.camera):
                continue
            refs = [self._comparable(v, camera) for camera, v in case.references()]
            since = case.certain()[0] - 2.0
            table = self._scores.setdefault(case.id, {})
            for key, p in self.people.items():
                made_from = (p.n, len(refs))
                was = table.get(key)
                if (p.last < since or len(p.looks) < self.MIN_LOOKS or self._mine.get(key) == case.id
                        or (was is not None and was[2] == made_from)):
                    continue
                got = self.score(p.mean, refs)
                if got is None:
                    continue
                z, enough = got
                if was is not None and was[0] - was[1] > z - enough:
                    z, enough = was[:2]            # their best so far counts
                table[key] = (z, enough, made_from)
                if z >= enough:
                    self._put_forward(case, p, z, now)

    def score(self, a: Vectors, refs: List[Vectors]) -> Optional[Tuple[float, float]]:
        """(how alike, how alike it must be): standard deviations above a
        typical stranger, against whichever reference fits best."""
        best = None
        for ref in refs:
            total = weight = 0.0
            for m, w in self.WEIGHTS.items():
                x, y = a.get(m), ref.get(m)
                if x is None or y is None or x.shape != y.shape:
                    continue
                mu, sd = self.norm[m]
                total += w * ((float(np.clip(x @ y, -1, 1)) * 0.5 + 0.5) - mu) / sd
                weight += w
            if weight:
                enough = self.THRESHOLD if weight >= self.WEIGHTS["reid"] else self.THRESHOLD_CLOTHING
                z = total / weight
                if best is None or z - enough > best[0] - best[1]:
                    best = (z, enough)
        return best

    def _comparable(self, vec: Vectors, camera: str) -> Vectors:
        """Numbers made by another version of a method cannot be compared."""
        theirs = self.board.cameras.get(camera, {}).get("probes") or {}
        ours = self.board.probes
        out = {}
        for m, v in vec.items():
            if m in theirs and m in ours:
                a, b = np.asarray(theirs[m], np.float32), np.asarray(ours[m], np.float32)
                if a.shape != b.shape or float(_unit(a) @ _unit(b)) < 0.98:
                    self.board._warn(f"probe {camera} {m}",
                                     f"camera '{camera}' runs another version of the {m} method; "
                                     "its people are not compared by it. Install the same version "
                                     "on both.")
                    continue
            out[m] = v
        return out

    def _put_forward(self, case: Case, p: _Person, z: float, now: float) -> None:
        """Suggest somebody, if they are more alike than anybody before them."""
        sid = self._seen_as.get((case.id, p.key))
        if sid is not None:
            s = case.sightings.get(sid)
            if s is not None and s.same is None and not s.by and z > s.score + 0.2:
                self._send("look", case.id, at=p.last, score=round(z, 2), **self._about(p, sid))
            return
        rivals = [s.score for s in case.sightings.values()
                  if s.camera == self.camera and s.same is None and not s.by]
        if rivals and z < max(rivals) + 0.1:
            return
        s = self._suggest(case, p, now, score=round(z, 2))
        self.put_forward += 1
        self._audit("put forward", case.id, ",".join(case.kinds),
                    f"{p.key} here looks like {case.person} at {case.camera}, score {z:.2f}")
        if self.log:
            self.log.info("Hand-over (for review): %s here looks like the person flagged at %s "
                          "(%s), score %.1f", p.key, case.camera, ", ".join(case.kinds), z)
        if self.on_suggest is not None:
            self.on_suggest(case, s)

    def _found_again(self, case: Case, p: _Person, evidence: str, now: float) -> None:
        """This camera's own watchlist check found somebody another camera is
        already following: one case with two places, not two cases."""
        if (case.id, p.key) not in self._seen_as:
            self._suggest(case, p, now, by="watchlist")
            self._audit("found again", case.id, "watchlist", f"{p.key}: {evidence}")

    def _suggest(self, case: Case, p: _Person, now: float, **more) -> Sighting:
        sid = f"{case.id}/{self.camera}/{p.key}"
        self._seen_as[case.id, p.key] = sid
        self._reported[sid] = (now, False)
        p.sent_quality, p.sent_looks = p.quality, p.n
        self._send("seen", case.id, at=p.last, sighting=sid, first=round(p.first, 3), looks=p.n,
                   person=p.key, to=self.to, vec=pack(p.mean), picture=p.picture, **more)
        return case.sightings[sid]

    # ── notices ──────────────────────────────────────────────
    def _send(self, what: str, case: str, **more) -> None:
        more = {k: v for k, v in more.items() if v is not None}
        self._take_in(self.board.post(what, case, **more))

    def _take_in(self, m: Dict[str, Any]) -> bool:
        with self._lock:
            new = m.get("type") == "flag" and m.get("case") not in self.book.cases
            known = self.book.apply(m)
            case = self.book.cases.get(str(m.get("case")))
            if (new and self.log and case is not None and case.wanted_at(self.camera)
                    and self.now() <= case.expires(self.WINDOW_SEC)):
                self.log.info("Hand-over: looking for somebody flagged at %s (%s)",
                              case.camera, ", ".join(case.kinds))
            return known

    # ── the operator ─────────────────────────────────────────
    def card(self, hold_sec: float = 20.0) -> Optional[Tuple[Case, Sighting]]:
        """The suggestion to show now: the newest one here without an answer,
        while that person is in view and for hold_sec after."""
        with self._lock:
            now = self.now()
            best = None
            for c in self.book.open(now, self.WINDOW_SEC):
                for s in c.sightings.values():
                    if (s.camera == self.camera and s.same is None and not s.by
                            and s.id not in self._put_away and now - s.last <= hold_sec
                            and (best is None or s.first > best[1].first)):
                        best = (c, s)
            return best

    def hide(self, sighting: str) -> None:
        with self._lock:
            self._put_away.add(sighting)

    def decide(self, case: str, sighting: str, same: bool, operator: str) -> bool:
        """The operator says whether two pictures show the same person."""
        with self._lock:
            c = self.book.cases.get(case)
            s = c.sightings.get(sighting) if c else None
            if s is None or not operator:
                return False
            self._send("decision", case, sighting=sighting, same=bool(same), operator=operator)
            self._audit("same person" if same else "not the same", case, ",".join(c.kinds),
                        sighting, operator)
            if self.log:
                self.log.info("Hand-over: %s by %s: %s", "SAME PERSON" if same else "NOT THE SAME",
                              operator, sighting)
            if not same:                           # then who comes next?
                now, table = self.now(), self._scores.get(case, {})
                for key, (z, enough, _) in sorted(table.items(), key=lambda kv: -kv[1][0]):
                    p = self.people.get(key)
                    if z >= enough and p is not None and (case, key) not in self._seen_as:
                        self._put_forward(c, p, z, now)
                        break
            return True

    def judge(self, case: str, right: bool, operator: str, kind: str = "") -> bool:
        """The operator says whether the flag itself was right. Wrong closes the
        case: nobody is looked for on any camera for a false alarm."""
        with self._lock:
            c = self.book.cases.get(case)
            if c is None or not operator:
                return False
            if c.camera != self.camera and kind == "watchlist":
                mine = next((s for s in c.sightings.values()
                             if s.camera == self.camera and s.by and s.same is None), None)
                if mine is not None:               # right or wrong here says nothing of there
                    return self.decide(case, mine.id, right, operator)
            if right:
                self._send("confirm", case, operator=operator)
            else:
                self._send("close", case, operator=operator, why="false alarm", kind=kind or None)
            self._audit("confirmed" if right else "false alarm", case, kind or ",".join(c.kinds), "", operator)
            if self.log:
                self.log.info("Hand-over: case %s %s by %s", case,
                              "confirmed" if right else "closed as a false alarm", operator)
            return True

    # ── for the screen and the API ───────────────────────────
    def looking_for(self) -> List[Case]:
        with self._lock:
            return [c for c in self.book.open(self.now(), self.WINDOW_SEC) if c.wanted_at(self.camera)]

    def tracks(self) -> Dict[int, Tuple[str, bool]]:
        """Track in view -> (what its box should say, confirmed)."""
        with self._lock:
            out: Dict[int, Tuple[str, bool]] = {}
            now = self.now()
            for (cid, key), sid in self._seen_as.items():
                c, p = self.book.cases.get(cid), self.people.get(key)
                s = c.sightings.get(sid) if c else None
                if s is None or p is None or c.closed or s.same is False or now - p.last > 1.0:
                    continue
                what = c.label if "watchlist" in c.kinds and c.label else c.kinds[0].replace("_", " ")
                out[p.track] = ((f"same person as at {c.camera} ({what})" if s.same else
                                 f"looks like {c.camera}'s {what} - not confirmed"), bool(s.same))
            for key, cid in self._mine.items():    # flagged here, and told the others
                c, p = self.book.cases.get(cid), self.people.get(key)
                if c is None or p is None or c.closed or now - p.last > 1.0 or p.track in out:
                    continue
                kinds = ", ".join(k.replace("_", " ") for k in c.kinds)
                out[p.track] = (f"{kinds} - handed over", bool(c.sure))
            return out

    def look_alikes(self, case: str) -> List[Dict[str, Any]]:
        """The people here most alike, put forward or not, best first."""
        with self._lock:
            table = self._scores.get(case, {})
            top = sorted(table.items(), key=lambda kv: -kv[1][0])[:self.SHOW_TOP]
            return [{"person": k, "score": round(v[0], 2),
                     "last_seen": _clock(self.people[k].last) if k in self.people else ""}
                    for k, v in top]

    def picture(self, name: str):
        """A picture from the shared folder, as an image, or None."""
        import cv2
        if not name or ".." in name:
            return None
        if name not in self._pictures:
            try:
                data = np.frombuffer((self.board.folder / name).read_bytes(), np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            except (OSError, ValueError, cv2.error):
                img = None
            if img is None:
                return None                        # perhaps still being written
            if len(self._pictures) > 60:
                self._pictures.clear()
            self._pictures[name] = img
        return self._pictures[name]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            now = self.now()
            silent = self.board.silent()
            undecided = sum(1 for c in self.book.open(now, self.WINDOW_SEC)
                            for s in c.sightings.values()
                            if s.camera == self.camera and s.same is None and not s.by)
            return {"camera": self.camera, "cameras": len(self.board.cameras) + 1, "silent": silent,
                    "looking_for": len([c for c in self.book.open(now, self.WINDOW_SEC)
                                        if c.wanted_at(self.camera)]),
                    "handed_over": sum(1 for c in self.book.cases.values() if c.camera == self.camera),
                    "to_review": undecided, "put_forward": self.put_forward}

    def cases(self) -> List[Dict[str, Any]]:
        """Every case, for the API. The numbers that describe a person's body
        stay out: nothing that reads this needs them."""
        with self._lock:
            now = self.now()
            out = []
            for c in sorted(self.book.cases.values(), key=lambda c: -c.at):
                open_ = not c.closed and now <= c.expires(self.WINDOW_SEC)
                out.append({
                    "case": c.id, "open": open_, "closed": c.closed, "operator": c.operator,
                    "flagged_at": c.camera, "kinds": c.kinds, "label": c.label,
                    "evidence": c.evidence, "time": _clock(c.at), "confirmed": c.sure,
                    "picture": c.picture, "left": c.left,
                    "route": [{"camera": cam, "time": _clock(t), "certain": sure, "left": left}
                              for t, cam, sure, _, left in c.places()],
                    "sightings": [{"sighting": s.id, "camera": s.camera, "time": _clock(s.first),
                                   "score": s.score, "picture": s.picture, "same_person": s.same,
                                   "operator": s.operator} for s in c.sightings.values()],
                    "look_alikes_here": self.look_alikes(c.id),
                    "asserts_identity": False})
            return out

    def _audit(self, action: str, case: str, kind: str, detail: str, operator: str = "") -> None:
        """Who was handed over, suggested, confirmed or cleared, and by whom."""
        if self._csv is None:
            return
        try:
            new = not self._csv.exists()
            with open(self._csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["timestamp", "site_time", "camera", "action", "case", "kind",
                                "detail", "operator"])
                w.writerow([datetime.now().isoformat(timespec="seconds"), _clock(self.now()),
                            self.camera, action, case, kind, detail, operator])
        except OSError:
            pass

    def stop(self) -> None:
        self.board.stop()


# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════
def pack(vec: Optional[Vectors]) -> Dict[str, str]:
    """Vectors as text: half precision, which moves a score by under 0.01."""
    return {k: base64.b64encode(np.asarray(v, np.float16).tobytes()).decode("ascii")
            for k, v in (vec or {}).items()}


def unpack(d: Any) -> Vectors:
    out: Vectors = {}
    for k, s in (d or {}).items():
        v = np.frombuffer(base64.b64decode(s), np.float16).astype(np.float32)
        if v.size and np.isfinite(v).all():
            out[str(k)] = _unit(v)
    return out


def slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s).strip())[:40]


def parse_start(raw: str) -> Optional[float]:
    """When a recording was made, from CROWD_MASTER_START_TIME
    ("2026-12-20 18:30:00"). None when it is not set."""
    if not raw.strip():
        return None
    try:
        return datetime.fromisoformat(raw.strip()).timestamp()
    except ValueError:
        raise ValueError(f"CROWD_MASTER_START_TIME must look like 2026-12-20 18:30:00, "
                         f"got {raw!r}") from None


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _mean(looks) -> Vectors:
    out: Vectors = {}
    for m in {k for v in looks for k in v}:
        vs = [_unit(np.asarray(v[m], np.float32).ravel()) for v in looks if m in v]
        if all(v.shape == vs[0].shape for v in vs):
            out[m] = _unit(np.mean(vs, axis=0))
    return out


def _hidden(i: int, boxes: np.ndarray) -> float:
    """Share of box i covered by somebody standing in front of it (whose feet
    are lower in the picture)."""
    a, worst = boxes[i], 0.0
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    for j, b in enumerate(boxes):
        if j == i or b[3] <= a[3]:
            continue
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        if w > 0 and h > 0:
            worst = max(worst, float(w * h / area))
    return worst


def _side(box: Sequence[float], shape) -> str:
    """Which way somebody went out of the picture, if they went out of it."""
    h, w = shape[:2]
    x1, y1, x2, y2 = box
    gaps = {"to the left": x1 / w, "to the right": (w - x2) / w,
            "towards the camera": (h - y2) / h, "at the top": y1 / h}
    side = min(gaps, key=gaps.get)
    return f"left {side}" if gaps[side] < 0.04 else "lost from view"


def _clock(t: float) -> str:
    return datetime.fromtimestamp(t).isoformat(sep=" ", timespec="seconds")


def _alive(pid: Any) -> bool:
    try:
        pid = int(pid)
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x1000, False, pid)      # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return False
            code = ctypes.c_ulong()
            ok = k.GetExitCodeProcess(h, ctypes.byref(code))
            k.CloseHandle(h)
            return bool(ok) and code.value == 259      # STILL_ACTIVE
        os.kill(pid, 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def ago(sec: float) -> str:
    sec = max(0.0, sec)
    return f"{sec:.0f} s ago" if sec < 90 else f"{sec / 60:.0f} min ago"


# ══════════════════════════════════════════════════════════════
#  ON SCREEN
# ══════════════════════════════════════════════════════════════
BG, TEXT, DIM, ORANGE, GREEN = (16, 18, 23), (232, 236, 242), (150, 158, 170), (240, 150, 40), (120, 205, 120)


class HandOverView:
    """Draws who is being looked for and the suggestion to answer. Panels are
    rendered once and reused until what they say changes."""

    def __init__(self, font: Callable[[str, int], Any]):
        self.font = font
        self._cache: Dict[str, Tuple[Any, np.ndarray]] = {}

    def _panel(self, name: str, key, make) -> np.ndarray:
        got = self._cache.get(name)
        if got is None or got[0] != key:
            import cv2
            got = (key, cv2.cvtColor(np.asarray(make()), cv2.COLOR_RGB2BGR))
            self._cache[name] = got
        return got[1]

    @staticmethod
    def _blend(frame, panel, x, y, alpha=0.92) -> None:
        import cv2
        h, w = frame.shape[:2]
        x, y = max(0, min(x, w - panel.shape[1])), max(0, min(y, h - panel.shape[0]))
        roi = frame[y:y + panel.shape[0], x:x + panel.shape[1]]
        cv2.addWeighted(panel[:roi.shape[0], :roi.shape[1]], alpha, roi, 1 - alpha, 0, dst=roi)

    def draw(self, frame: np.ndarray, ho: HandOver, card: bool = True) -> Optional[Tuple[Case, Sighting]]:
        """Returns the suggestion it drew, which is what Y and U answer."""
        s = max(0.75, min(1.6, frame.shape[1] / 1280.0))
        cases = ho.looking_for()
        if cases:
            self._strip(frame, ho, cases, s)
        shown = ho.card() if card else None
        if shown is not None:
            self._card(frame, ho, *shown, s)
        return shown

    @staticmethod
    def _have(ho: HandOver, name: str) -> bool:
        """Whether a picture can be shown yet. This camera's own pictures are
        written to the shared folder a moment after the notice is taken in, so
        a panel drawn in between must be drawn again once it can be read."""
        return ho.picture(name) is not None

    def _thumb(self, ho: HandOver, name: str, w: int, h: int):
        """A picture fitted into w x h, kept in proportion."""
        import cv2
        from PIL import Image
        out = np.full((h, w, 3), (30, 33, 40), np.uint8)
        img = ho.picture(name)
        if img is not None:
            k = min(w / img.shape[1], h / img.shape[0])
            img = cv2.resize(img, (max(1, int(img.shape[1] * k)), max(1, int(img.shape[0] * k))),
                             interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
            y, x = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
            out[y:y + img.shape[0], x:x + img.shape[1]] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(out)

    def _strip(self, frame, ho: HandOver, cases: List[Case], s: float) -> None:
        """Bottom left: the people other cameras flagged. Where the comparison
        finds nobody, the operator still has the picture to go by."""
        from PIL import Image, ImageDraw
        px = lambda v: max(1, int(round(v * s)))
        now, top = ho.now(), cases[:4]
        say = []
        for c in top:
            t, cam, sure, _, left = c.places()[-1]
            say.append((f"{cam}{'' if sure else ' ?'}", c.kinds[0].replace("_", " "), ago(now - t), left))
        key = (px(1), len(cases), tuple((c.id, c.picture, self._have(ho, c.picture)) for c in top), tuple(say))

        def make():
            tw, th, gap = px(112), px(96), px(10)
            img = Image.new("RGB", (px(20) + len(top) * (tw + gap) - gap, px(34) + th + px(62)), BG)
            d = ImageDraw.Draw(img)
            more = f"  (+{len(cases) - 4})" if len(cases) > 4 else ""
            d.text((px(10), px(8)), "LOOKING FOR" + more, font=self.font("b", px(12)), fill=ORANGE)
            for i, (c, (cam, kind, when, _left)) in enumerate(zip(top, say)):
                x = px(10) + i * (tw + gap)
                img.paste(self._thumb(ho, c.picture, tw, th), (x, px(30)))
                y = px(34) + th
                for text, weight, col in ((cam, "b", TEXT), (kind, "r", ORANGE), (when, "r", DIM)):
                    f = self.font(weight, px(12))
                    while len(text) > 3 and d.textlength(text, font=f) > tw:
                        text = text[:-2].rstrip(" .") + "."
                    d.text((x, y), text, font=f, fill=col)
                    y += px(17)
            return img
        panel = self._panel("strip", key, make)
        self._blend(frame, panel, px(12), frame.shape[0] - panel.shape[0] - px(12))

    def _card(self, frame, ho: HandOver, c: Case, sg: Sighting, s: float) -> None:
        """Top right: two pictures side by side and the question."""
        from PIL import Image, ImageDraw
        px = lambda v: max(1, int(round(v * s)))
        what = ", ".join(k.replace("_", " ") for k in c.kinds)
        if c.label:
            what += f" - {c.label}"
        key = (px(1), c.id, sg.id, c.picture, sg.picture, self._have(ho, c.picture), self._have(ho, sg.picture),
               round(sg.score, 1), what)

        def make():
            W, tw, th = px(400), px(184), px(196)
            img = Image.new("RGB", (W, px(44) + th + px(136)), BG)
            d = ImageDraw.Draw(img)
            d.rectangle([0, 0, W, px(30)], fill=ORANGE)
            d.text((px(12), px(6)), "LOOK-ALIKE  -  NOT CONFIRMED", font=self.font("b", px(14)), fill=(20, 16, 8))
            y = px(38)
            for x, name, cam, t in ((px(12), c.picture, c.camera, c.at),
                                    (W - px(12) - tw, sg.picture, f"{sg.camera} (here)", sg.first)):
                img.paste(self._thumb(ho, name, tw, th), (x, y))
                d.text((x, y + th + px(4)), cam[:22], font=self.font("b", px(13)), fill=TEXT)
                d.text((x, y + th + px(21)), f"{datetime.fromtimestamp(t):%H:%M:%S}",
                       font=self.font("r", px(12)), fill=DIM)
            y += th + px(42)
            f = self.font("r", px(12))
            for text, col in ((f"Flagged there for: {what}", TEXT),
                              (f"Alike: {sg.score:.1f}  (a stranger is about 0, the limit "
                               f"{ho.THRESHOLD:.1f})", DIM)):
                while len(text) > 3 and d.textlength(text, font=f) > W - px(24):
                    text = text[:-2].rstrip(" .") + "."
                d.text((px(12), y), text, font=f, fill=col)
                y += px(18)
            d.line([px(12), y + px(2), W - px(12), y + px(2)], fill=(46, 52, 62))
            d.text((px(12), y + px(8)), "Same person?   [Y] yes   [U] no", font=self.font("b", px(13)), fill=TEXT)
            d.text((px(12), y + px(28)), "[0] false alarm, stop on all cameras   [L] hide",
                   font=f, fill=DIM)
            return img
        panel = self._panel("card", key, make)
        self._blend(frame, panel, frame.shape[1] - panel.shape[1] - px(12), px(12), 0.96)
