# Behaviour flags — what v3 does instead of "pre-crime"

v3 flags a short list of behaviours a camera can actually see happen, and puts
them in a queue for a person to review. It does not predict who will do
something, keeps no risk score about anyone, and never sounds a siren.

---

## Why not prediction

**Base rates.** A doorway with 500 people an hour, 12 hours a day, sees about
180,000 people a month. If one real incident happens in that month, a detector
that catches 90% of incidents and is wrong only 1% of the time raises about
**1,800 false alarms for 0.9 real ones — 0.05% precision.** That is arithmetic
about rare events. No model fixes it.

**Training data.** A dataset of "suspicious people" is a record of whom
somebody chose to watch. A model trained on it learns the watcher. In a place
of worship, that means profiling worshippers.

---

## The flags

Speeds and distances are measured in **body heights**, so one setting means the
same thing near the camera and far from it.

| flag | fires when | default |
|---|---|---|
| `running` | median step speed ≥ 2 body heights/s, held for 0.6 s | on |
| `fall` | an upright box (height/width ≥ 1.6) turns wide (≤ 0.9) and stays still for 1.5 s | on |
| `loitering` | one tracked person stays within 1.5 body heights for 60 s | on |
| `counter_flow` | moving ≥ 120° against a zone's declared direction for 1 s | **silent until a zone is declared one-way** |
| `tailgating` | two people cross a controlled gate in the same direction within 1 s | **silent until a gate is declared controlled** |
| `intrusion` | anyone in a restricted zone during restricted hours | **silent until hours are set** |

The last three are meaningless without site knowledge. Counter-flow fires on
everyone in a two-way space, and tailgating fires on every pair of friends at
an ordinary door. That is why they stay off until configured.

Each event records the measurement that triggered it, for example
`2.2 body heights/s over 0.5 s`. Events are ordered by strength and kept for
review. The person's box turns orange on screen, labelled *"running — for
review"*, and an event clip is saved around it.

---

## Measured on real footage

Four distinct clips of a crowded promenade, 33 seconds, 151 tracker ids.

**Margins between normal walking and the triggers:**

| | on the promenade | trigger |
|---|---|---|
| walking speed | median 0.55, p99 1.25, **max 1.49** body heights/s | ≥ 2.0 |
| box height/width | median 2.78, **p1 1.20**; none below 0.9 | ≤ 0.9 for 1.5 s |

**Flags raised: zero.** That is weak evidence. Zero in 33 seconds only bounds
the false-alarm rate at roughly 330 per hour (rule of three, 95%). A real figure
needs hours of footage from the target camera — see *Measuring* below.

**Loitering cannot fire on this camera.** Tracker ids last 1.5 s at the median
and 8.8 s at the longest, so no id ever survives the 60-second limit. Loitering
needs one id for the whole dwell, which happens only for people standing apart
from a crowd. That is also when it is worth noticing.

---

## Two bugs the tests and the footage found

- **A single box jump read as a sprint.** The first version measured speed from
  the first point of the window to the last. When the tracker hands an id to
  someone else, the box jumps once, and that one jump looked like running. It
  now uses the median of step speeds.
- **Loitering ignored anyone who walked in first.** The spread was measured
  over the whole history, so walking in widened it past the limit permanently.
  Only the last 60 s count now.

And one that was not in this module but broke it — *the tracker
reset* (the warm-up used persist=False, so track ids restarted every frame).
Before that fix, real footage produced ten "runners" at 6–29 body
heights/s in the first second.

---

## Configure

| variable | example | meaning |
|---|---|---|
| `CROWD_MASTER_BEHAVIOUR` | `1` | on/off |
| `CROWD_MASTER_BEHAVIOUR_FLAGS` | `running,fall` | which flags run |
| `CROWD_MASTER_LOITER_SEC` | `60` | loitering limit |
| `CROWD_MASTER_ONE_WAY_ZONES` | `{"Corridor B": [1, 0]}` | zone → allowed direction (x, y) |
| `CROWD_MASTER_CONTROLLED_GATES` | `1,3` | one-at-a-time gates |
| `CROWD_MASTER_RESTRICTED_ZONES` | `{"Store room": ["22:00", "06:00"]}` | zone → restricted hours |
| `CROWD_MASTER_BEHAVIOUR_CLIP` | `1` | save a clip around each event |

## Review

```
GET  /api/behaviour                 pending events, strongest first, + counts
POST /api/behaviour/review          index, real (true/false), operator (required)
```

Every event and every verdict is appended to `DATA/behaviour_events.csv`.
Verdicts are the only way to learn the real false-alarm rate on a site, so
record them.

## Measuring

```bash
..\crowd-master-v2\venv\Scripts\python.exe tools\measure_behaviour.py clip1.mp4 clip2.mp4 --out flags.jpg
```

Prints flags per hour of footage by type and how long tracker ids survive, and
draws each flagged moment with what was measured. On ordinary footage every flag
is either a false alarm or harmless behaviour, so flags per hour is the upper
bound on the review load an operator would carry.

```bash
..\crowd-master-v2\venv\Scripts\python.exe tests\test_behaviour.py
```

23 checks: each flag fires on what it describes and stays quiet on ordinary
movement.
