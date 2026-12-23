# -*- coding: utf-8 -*-
"""Raising an alarm about a person, and being honest on screen about it.

Three jobs: make a noise, put something unmissable on the display, and write
down what happened so the decision can be reviewed later.

The design constraint that shapes all of it: an alert here says a human being
may be wanted by the police. That is not the same class of statement as "the
hall is crowded", and the interface must not let the two blur together. So:

  * The banner never states an identity. It says CANDIDATE, prints the score
    and the method, and says in words that nobody has confirmed it.
  * The score is shown as a similarity, not as a probability of guilt. 0.94
    clothing similarity does not mean 94% chance this is the man; it means two
    crops of fabric matched. The banner labels which of the two it is.
  * Every alert saves the live crop next to the reference image, because the
    only thing that settles it is a person looking at both.
  * Nothing is ever actuated. No door, no lock, no message to anyone outside.
    The system's entire output is: a sound, a banner, and a row in a log.
"""

from __future__ import annotations

import csv
import json
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


# ══════════════════════════════════════════════════════════════
#  SOUND
# ══════════════════════════════════════════════════════════════
class Siren:
    """A noise the operator cannot miss, on a thread that cannot block frames.

    winsound is used on Windows because it is in the standard library and needs
    no audio stack. Everywhere else this falls back to the terminal bell, which
    is feeble — set CROWD_MASTER_ALERT_CMD to a command that plays a file if
    the room is noisy.
    """

    def __init__(self, enabled: bool = True, cooldown_sec: float = 6.0,
                 command: str = "", logger=None):
        self.enabled = enabled
        self.cooldown = cooldown_sec
        self.command = command
        self.log = logger
        self._last = -1e9
        self._lock = threading.Lock()
        self._winsound = None
        if os.name == "nt":
            try:
                import winsound
                self._winsound = winsound
            except Exception:
                self._winsound = None

    def wail(self, urgent: bool = True) -> bool:
        """Sound the alarm. Returns False if suppressed by the cooldown."""
        if not self.enabled:
            return False
        now = time.monotonic()
        with self._lock:
            if now - self._last < self.cooldown:
                return False
            self._last = now
        threading.Thread(target=self._play, args=(urgent,),
                         daemon=True, name="Siren").start()
        return True

    def _play(self, urgent: bool) -> None:
        try:
            if self.command:
                os.system(self.command)
                return
            if self._winsound is not None:
                # Rising two-tone, twice. Distinct from every Windows system
                # sound, which is the point — this must not be mistaken for a
                # notification.
                for _ in range(2 if urgent else 1):
                    self._winsound.Beep(880, 180)
                    self._winsound.Beep(1320, 260)
                return
            print("\a", end="", flush=True)
        except Exception as e:
            if self.log:
                self.log.warning(f"Siren failed: {e}")


# ══════════════════════════════════════════════════════════════
#  ALERT
# ══════════════════════════════════════════════════════════════
@dataclass
class Alert:
    label: str
    person_id: str
    method: str
    score: float
    track_id: int
    person_uid: int = 0
    frame_id: int = 0
    at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    raised_at: float = field(default_factory=time.monotonic)
    crop_path: str = ""
    reference_path: str = ""
    journey: str = ""
    confirmed: Optional[bool] = None
    operator: str = ""
    case: str = ""                  # the hand-over case, when other cameras were told

    # What the score means, spelled out per method rather than left to the
    # reader. These strings go on the banner.
    MEANING = {
        "face":     "face similarity",
        "reid":     "body appearance similarity",
        "clothing": "clothing colour similarity",
        "gait":     "walking-pattern similarity",
        "reid+clothing": "combined body and clothing score",
    }

    @property
    def age(self) -> float:
        return time.monotonic() - self.raised_at

    def meaning(self) -> str:
        return self.MEANING.get(self.method, f"{self.method} similarity")

    def score_text(self) -> str:
        """The score in the unit it actually has.

        Single methods produce a similarity, shown as a percentage. The fused
        method produces how many standard deviations the sighting sits above
        a typical stranger — printing that as a percentage would invent a
        probability that was never measured.
        """
        if self.method == "reid+clothing":
            return f"{self.score:.2f} sd above a typical stranger"
        return f"{self.score * 100:.1f}%"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("raised_at", None)
        d["age_sec"] = round(self.age, 1)
        d["score_meaning"] = self.meaning()
        d["asserts_identity"] = False
        return d


# ══════════════════════════════════════════════════════════════
#  MANAGER
# ══════════════════════════════════════════════════════════════
class AlertManager:
    """Turns a watchlist candidate into a sound, a banner and a record."""

    def __init__(self, data_dir: str, sound: bool = True,
                 hold_sec: float = 12.0, repeat_sec: float = 25.0,
                 webhook: str = "", sound_cmd: str = "", logger=None):
        self.dir = Path(data_dir)
        self.crops = self.dir / "alerts"
        self.crops.mkdir(parents=True, exist_ok=True)
        self.log = logger
        self.hold_sec = hold_sec          # how long the banner stays up
        self.repeat_sec = repeat_sec      # re-alert on the same person after this
        self.webhook = webhook
        self.siren = Siren(sound, cooldown_sec=6.0, command=sound_cmd, logger=logger)
        self._lock = threading.Lock()
        self.alerts: List[Alert] = []
        self._last_for: Dict[str, float] = {}
        self._csv = self.dir / "alerts.csv"

    # ── raise ────────────────────────────────────────────────
    def raise_alert(self, *, label: str, person_id: str, method: str,
                    score: float, track_id: int, frame: Optional[np.ndarray] = None,
                    box: Optional[np.ndarray] = None, person_uid: int = 0,
                    frame_id: int = 0, journey: str = "",
                    reference_path: str = "") -> Optional[Alert]:
        """Record and announce a candidate. Returns None if suppressed."""
        now = time.monotonic()
        with self._lock:
            if now - self._last_for.get(person_id, -1e9) < self.repeat_sec:
                return None               # same person, still recent — stay quiet
            self._last_for[person_id] = now

        alert = Alert(label=label, person_id=person_id, method=method,
                      score=float(score), track_id=int(track_id),
                      person_uid=person_uid, frame_id=frame_id,
                      journey=journey, reference_path=reference_path)

        if frame is not None and box is not None:
            alert.crop_path = self._save_crop(frame, box, alert)

        with self._lock:
            self.alerts.append(alert)
            if len(self.alerts) > 200:
                self.alerts = self.alerts[-200:]

        self.siren.wail(urgent=(method in ("face", "reid")))
        self._write_row(alert)
        self._notify(alert)
        if self.log:
            self.log.warning(
                "ALERT (UNCONFIRMED): %s | %s %.3f | track %d — needs operator review",
                label, alert.meaning(), score, track_id)
        return alert

    def _save_crop(self, frame: np.ndarray, box: np.ndarray, alert: Alert) -> str:
        try:
            h, w = frame.shape[:2]
            pad = 0.15
            bw, bh = box[2] - box[0], box[3] - box[1]
            x1 = int(max(0, box[0] - bw * pad)); y1 = int(max(0, box[1] - bh * pad))
            x2 = int(min(w, box[2] + bw * pad)); y2 = int(min(h, box[3] + bh * pad))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return ""
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            name = f"{stamp}_{_slug(alert.person_id)}_{alert.method}_{alert.score:.2f}.jpg"
            path = self.crops / name
            cv2.imwrite(str(path), crop)
            return str(path)
        except Exception as e:
            if self.log:
                self.log.warning(f"Alert crop failed: {e}")
            return ""

    def _write_row(self, a: Alert) -> None:
        try:
            new = not self._csv.exists()
            with open(self._csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["timestamp", "label", "person_id", "method",
                                "score", "score_meaning", "track_id",
                                "person_uid", "frame_id", "crop", "confirmed",
                                "operator"])
                w.writerow([a.at, a.label, a.person_id, a.method,
                            f"{a.score:.4f}", a.meaning(), a.track_id,
                            a.person_uid, a.frame_id, a.crop_path, "", ""])
        except Exception:
            pass

    def _notify(self, a: Alert) -> None:
        """Optional outbound webhook, fired on a thread so it cannot stall frames."""
        if not self.webhook:
            return

        def _post():
            try:
                import urllib.request
                payload = dict(a.to_dict())
                payload["warning"] = ("UNCONFIRMED candidate. This system does "
                                      "not assert identity and no action should "
                                      "be taken on this message alone.")
                req = urllib.request.Request(
                    self.webhook, method="POST",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=4).read()
            except Exception as e:
                if self.log:
                    self.log.warning(f"Alert webhook failed: {e}")

        threading.Thread(target=_post, daemon=True, name="AlertHook").start()

    # ── read / decide ────────────────────────────────────────
    def active(self) -> Optional[Alert]:
        """The alert that should be on screen right now, if any."""
        with self._lock:
            live = [a for a in self.alerts
                    if a.confirmed is None and a.age <= self.hold_sec]
        return max(live, key=lambda a: a.raised_at) if live else None

    def pending(self) -> List[Alert]:
        with self._lock:
            return [a for a in self.alerts if a.confirmed is None]

    def recent(self, n: int = 20) -> List[Alert]:
        with self._lock:
            return list(self.alerts[-n:])

    def decide(self, index: int, is_match: bool, operator: str = "") -> bool:
        """Record a human decision against an alert."""
        with self._lock:
            if not 0 <= index < len(self.alerts):
                return False
            a = self.alerts[index]
            a.confirmed = is_match
            a.operator = operator or "unspecified"
        try:
            with open(self._csv, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    datetime.now().isoformat(timespec="seconds"), a.label,
                    a.person_id, a.method, f"{a.score:.4f}", a.meaning(),
                    a.track_id, a.person_uid, a.frame_id, a.crop_path,
                    "CONFIRMED" if is_match else "REJECTED", a.operator])
        except Exception:
            pass
        if self.log:
            self.log.info("Alert %s by %s: %s",
                          "CONFIRMED" if is_match else "REJECTED",
                          a.operator, a.label)
        return True

    def dismiss_active(self) -> bool:
        """Operator pressed dismiss — clear the banner without judging it."""
        a = self.active()
        if a is None:
            return False
        a.raised_at = time.monotonic() - self.hold_sec - 1.0
        return True


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s))[:40]


# ══════════════════════════════════════════════════════════════
#  BANNER
# ══════════════════════════════════════════════════════════════
def draw_alert_banner(frame: np.ndarray, alert: Alert,
                      reference: Optional[np.ndarray] = None) -> np.ndarray:
    """Paint the alert across the top of the display. Deliberately loud.

    Drawn last, over everything, at display resolution. It carries the score,
    what the score actually measures, and an explicit statement that nothing is
    confirmed — so a screenshot of this banner cannot be mistaken for a
    positive identification by whoever it gets forwarded to.
    """
    h, w = frame.shape[:2]
    bh = max(96, int(h * 0.17))

    # Pulse the red so it draws the eye without hiding the footage under it.
    pulse = 0.5 + 0.5 * float(np.sin(time.monotonic() * 6.0))
    red = (0, 0, int(150 + 105 * pulse))

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bh), red, -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (0, 0), (w, bh), (255, 255, 255), 2)

    fs = w / 1280.0
    x = int(16 * fs)

    cv2.putText(frame, "WATCHLIST CANDIDATE", (x, int(34 * fs)),
                cv2.FONT_HERSHEY_DUPLEX, 0.95 * fs, (255, 255, 255), max(1, int(2 * fs)))

    label = alert.label if len(alert.label) <= 34 else alert.label[:33] + "…"
    cv2.putText(frame, label, (x, int(62 * fs)),
                cv2.FONT_HERSHEY_DUPLEX, 0.80 * fs, (255, 255, 255), max(1, int(2 * fs)))

    # The number, and immediately beside it what the number is a number of.
    score_txt = f"{alert.score_text()}  {alert.meaning()}"
    cv2.putText(frame, score_txt, (x, int(86 * fs)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60 * fs, (255, 240, 200), max(1, int(1 * fs)))

    warn = ("NOT CONFIRMED - operator must verify before any action   "
            "[Y] confirm   [U] reject   [L] hide")
    cv2.putText(frame, warn, (x, bh - int(10 * fs)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46 * fs, (255, 255, 255), max(1, int(1 * fs)))

    if alert.journey:
        # On a dark strip of its own, as wide as the panel at least: the panel's
        # numbers are right behind it.
        j = alert.journey if len(alert.journey) <= 96 else alert.journey[:95] + "…"
        style = (cv2.FONT_HERSHEY_SIMPLEX, 0.46 * fs)
        thick = max(1, int(1 * fs))
        (tw, _), _ = cv2.getTextSize(j, *style, thick)
        strip = frame[bh:bh + int(30 * fs), :max(x + tw + x, int(240 * fs))]
        strip[:] = strip // 8
        cv2.putText(frame, j, (x, bh + int(20 * fs)), *style, (60, 220, 255), thick)

    # Live crop beside the reference photo, so the operator compares images
    # rather than trusting a number.
    thumb_w = int(bh * 0.62)
    rx = w - int(12 * fs) - thumb_w
    for img, caption in ((reference, "REFERENCE"), (_load(alert.crop_path), "LIVE")):
        if img is None:
            rx -= thumb_w + int(8 * fs)
            continue
        th = cv2.resize(img, (thumb_w, bh - int(24 * fs)))
        y0 = int(6 * fs)
        frame[y0:y0 + th.shape[0], rx:rx + th.shape[1]] = th
        cv2.rectangle(frame, (rx, y0), (rx + th.shape[1], y0 + th.shape[0]),
                      (255, 255, 255), 1)
        cv2.putText(frame, caption, (rx, bh - int(6 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40 * fs, (255, 255, 255), 1)
        rx -= thumb_w + int(8 * fs)

    return frame


def _load(path: str) -> Optional[np.ndarray]:
    if not path or not os.path.exists(path):
        return None
    try:
        return cv2.imread(path)
    except Exception:
        return None
