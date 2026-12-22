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
same thing near the camera and far from it. Every flag pauses while the view
itself is moving — a pan, a zoom, a shaking camera, a train filling the frame —
because positions measured then mean nothing (see *Across ten scenes*).

| flag | fires when | default |
|---|---|---|
| `running` | median step speed ≥ 2 body heights/s, held for 0.6 s, person ≥ 48 px tall and seen at least 4 times in those 0.6 s | on |
| `fall` | an upright box (height/width ≥ 1.6) turns wide (≤ 0.9) and stays still for 1.5 s | on |
| `loitering` | one tracked person stays within 1.5 body heights for 60 s | on |
| `counter_flow` | moving ≥ 120° against a zone's declared direction for 1 s | **silent until a zone is declared one-way** |
| `tailgating` | two people cross a controlled gate in the same direction within 1 s | **silent until a gate is declared controlled** |
| `intrusion` | somebody's feet inside a restricted area, during its hours, for 0.6 s | **silent until an area is drawn (key `1`)** |
| `left_object` | something the size of a bag, not there before, with nobody by it for 30 s | on |

Counter-flow, tailgating and intrusion are meaningless without site
knowledge. Counter-flow fires on everyone in a two-way space, and tailgating
fires on every pair of friends at an ordinary door. That is why they stay off
until configured.

A flagged person is also handed to the site's other cameras, which look for
them ([HANDOVER.md](HANDOVER.md)).

Each event records the measurement that triggered it, for example
`2.2 body heights/s over 0.5 s`. Events are ordered by strength and kept for
review. The person's box turns orange on screen, labelled *"running — for
review"*, and an event clip is saved around it.

---

## Restricted areas

Press `1` and click the corners of the area on the picture, any number of them;
`Enter` finishes, `Backspace` takes the last corner back, `Esc` gives up. It
works zoomed in too. The area is saved to `DATA/restricted_areas.json` as
fractions of the picture, so it survives a change of resolution. Its name and
hours can be changed there:

```json
[{"name": "Store room", "points": [[0.52, 0.61], [0.97, 0.61], [0.97, 0.98], [0.52, 0.98]],
  "closed": ["22:00", "06:00"]}]
```

`"closed"` is when it is restricted; `["00:00", "00:00"]` (the default) is all
day. A file that cannot be read stops intrusion with an error in the log; it
does not quietly become "no restricted areas". On screen
an area is outlined in red with its name and *RESTRICTED* or *open now*, and
filled more strongly while somebody is in it.

**Where somebody is is where their feet are,** the middle of the bottom of
their box. A person standing in front of an area, their body over it in the
picture, is not in it. They must be in it for 0.6 s, so a box that jumps in
for a frame or two flags nothing. Areas may overlap; somebody in two is in
both. Zones restricted in the settings (`CROWD_MASTER_RESTRICTED_ZONES`, the
old way) are judged the same way, as rectangles.

## Things left behind

The detector cannot simply be asked for "a bag": in the CAVIAR lobby a left
backpack is 16x22 pixels, and YOLOv8s names it in none of the frames it lies
there. What a fixed camera can tell at any size is that a piece of the floor
looks different from before and has stayed that way. Every half second, every
pixel no person stands on is compared with what that place looked like before;
a place is known once it was seen for three seconds on end with nobody on it.
A patch of pixels that took on a new look, and kept it, is something that came.
It is flagged when:

- it is the size of something carried: 0.15 to 0.65 of the height of the
  people seen standing near it. A handbag is about 0.15, a large suitcase with
  its handle up 0.6. This is judged when it is found, and again when it would
  be flagged, with room to change: the person setting a thing down often hides
  part of it when it is found, so it may look up to 1.6 times bigger once
  uncovered (ABODA's instrument case: 0.85). A patch that has grown into a
  shadow or a moved chair (1.1 to 2.6 body heights in ABODA) is not flagged;
- somebody was there when it appeared. Nothing walks in by itself: this drops
  patches of sunlight and a door left open;
- it is not up on a wall: people stand right under it, nobody was by it as it
  came, and hardly anybody was ever seen with their feet near its height;
- its outline stands out from the floor more than the floor did from itself.
  Where something was *taken away* it is the other way round, and ten seconds
  later what is seen there is the floor again. So the next thing set down on
  that very spot is something new;
- it is not the same surface in another light: a shadow makes all of a patch
  darker by one factor and keeps its colour. Daylight that creeps over the floor
  until it reaches a thing is cut away from it again; it used to hide a bag
  seconds after it was set down. And in more light every edge stands out more,
  by as much, so a chair's legs in the sun are nothing new. Two things that the
  same light reaches stay two;
- nobody has been standing by it for 30 seconds (`CROWD_MASTER_LEFT_OBJECT_SEC`,
  after PETS 2006's definition). Somebody walking past does not count as being
  with it; somebody who stops does. Whoever was in their place there before it
  came does not, if somebody else came, stopped and was the nearest to it when
  it appeared: in a waiting room there is always somebody close by. The two must
  be seen side by side: whoever gets up, sets their own thing down and sits back
  is one person, and is with it;
- a second detector, on two close-ups of it at full resolution, one wider than
  the other, does not say in both that it is a person or a vehicle. Most left
  things it has no name for. When it says *backpack*, *handbag* or *suitcase*
  the label says *bag*: which of the three it says was wrong as often as right.

What has looked the same for a minute and is no object becomes the place: a
shadow that stays, an edge after the camera was nudged, the light around a
thing. A bag set down there later is seen at once. When the video loops or the
operator seeks, the place is learned again.

It knows nothing about whose it is. If exactly one person was by it when it
appeared, that person is handed to the other cameras, with *"was by a bag when
it appeared, which was then left"*; the card says what it is: somebody to
check, not an owner. On screen the object gets an amber box, *"left bag - for
review"*.

**Measured** with the app's detector and tracker at 8 frames a second and the
close-ups included. *First* is the first published version of this rule,
*earlier* the one before a review of the code. That review traded a little here
for cases these clips do not contain: 38 wrong flags instead of 35 in the 104
minutes at 10 seconds, 5 instead of 4 at 30, and nothing more caught ¹. Most
clips are too short for 30 seconds alone, so all of them were also run with the
limit at 10.

| footage | limit | | first | earlier | now |
|---|---|---|---|---|---|
| things left behind: ABODA's 11 clips (indoors, outdoors, at night in colour and infrared, a busy station) and CAVIAR's 5; 16 things, 25 minutes | 10 s | caught | 12 of 16 | 13 of 16 | **13 of 16** |
| | | other flags | 31 | 13 | **14** |
| | 30 s | caught, of the 5 alone that long | 3 | 4 | **4** |
| | | other flags | 6 | 1 | **1** |
| nothing left: CAVIAR's other clips and the Avenue dataset; 59 clips, 34 minutes | 10 s | flags | 4 | 3 | **3** |
| | 30 s | flags | 1 | 0 | **0** |
| a full bus station waiting room, nothing left (MEVA, camera G331); 6 clips, 30 minutes, looked at while the rule was made | 10 s | flags | 35 | 14 | **16** |
| | 30 s | flags | 9 | 2 | **2** |
| the same room, 3 clips not looked at before the rule was frozen, 15 minutes ² | 10 s | flags | 12 | 5 | **5** |
| | 30 s | flags | 6 | 1 | **2** |

¹ The cases: two things in one light, a bag taken away in it, a bag set down in
a shadow that had stayed, a thing set down in passing behind the people. All are
fixed and have tests. The added wrong flags in the waiting room are somebody the
detector never saw, who sat for over a minute, became the place, and got up.

² As it was frozen, the rule raised 7 and 1 there. The parts about daylight that
creeps and about edges in more light were added after that, from another
recording of the same room, and brought it to 5 and 1.

- Missed: a black bag in a shadow against a box, a small red bag in the busy
  station (the crowd's own changes merge with it into something too big) and
  CAVIAR's bag left at a chair.
- By the labels a thing is alone once the last person with it has gone. Those
  caught were flagged 1 to 15 seconds after that at the 10 second limit: this
  counts from when nobody is within about one and a half body heights to its
  side, or half of that above or below it in the picture.
- The other flags in ABODA are in three clips: two at night and the busy
  station, whose polished floor mirrors the shop lights as people move. In the
  waiting room they are a part of somebody who sits still (a magazine, a red
  hat), or the seat somebody got up from whom the detector had not seen: at the
  lower edge of the picture, from above, in black.
- Every flag in the waiting room was looked at, and every one was wrong.
  **In a room like that keep the limit at 30 seconds or more**, and expect a
  wrong flag now and then. They go to the review queue and never sound the
  siren.

Known limits:

- **the rule is young.** It has some thirty thresholds, set by hand on 16 left
  things, and the only footage it had not seen is 15 minutes of one room. Count
  its flags on your own camera for a day before you rely on it;
- a companion who already sat there is not counted as being with it, so a bag
  left *with* somebody is flagged like a bag left behind;
- what was there when the camera started, and never moved, is the place;
- an evenly grey thing on an evenly grey floor can look like a shadow on it, and
  light that falls on the thing itself can still hide it, a pale one most of
  all. What light hides for 4 seconds is forgotten, and nobody is told;
- a patch of sun with a sharp edge of its own, on a chair or anything else
  uneven, while somebody is there, can be flagged;
- a thing smaller than 6 pixels on the 640 px copy is not seen.

It costs 2.0-2.9 ms a frame on average on CAVIAR's 384x288 and 20-21 ms on ABODA's
busy station at 640x480, at 8 frames a second: it is worked out twice a second,
on a copy at most 640 px wide. Three rounds with nothing else running; the
version before the review, in turn with it, took 2.0-2.3 and 16-18 ms.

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

### Across ten scenes

`tools/measure_scenes.py` ran the monitor over **606 s of footage from ten
scenes** (listed in IDENTITY.md, section 0b). Nothing staged happens in any of
them, so every flag is either a false alarm or harmless behaviour.

The first run raised **20 "running" flags. All 20 were false, checked by eye**,
and they fell into three kinds:

| kind | flags | example |
|---|---|---|
| the view itself moving | 14 | a hand-held tour of a metro station; trains filling the view |
| people too small to measure | 3 | ~25-px people on a metro platform: box jitter divided by a tiny height reads as speed |
| pictures of people on vehicles | 4 | a cyclist printed on a moving bus; an advertisement on a train |

Two changes came out of it:

- **A camera-motion check.** Corners outside every person box are tracked from
  one sample to the next. When the median background shift exceeds 0.5% of the
  frame width per 1/12 s, the view is moving. While it moves, and for 0.6 s
  after, histories are dropped and no flag is raised. It paused **0%** of frames
  on every fixed camera. It paused 4% on the Glasgow street (buses filling the
  view), 31% on the Shibuya clip (an edited compilation with cuts and
  dissolves), 45% on a roller-coaster ride, and 100% on the hand-held tour. For
  a PTZ camera this matters most: while it pans, everyone in view appears to
  run.
- **No speed-based flag on a person under 48 px tall.** Two or three pixels of
  jitter per step reads as 1–1.4 body heights/s on a 25-px person, and under
  0.75 on a 48-px one.

**After both changes: 4 flags in 606 s**, from 20. That is measured on the same
footage that suggested the changes, so it is not an independent test. What is
left:

- **The bus advertisement**, twice — the same moment at 1080p and at 720p. It is
  a picture of a cyclist on a moving bus. It is deliberately not filtered. The
  only filter in reach is "running people have upright boxes", and a rule that
  silences flags by shape would also silence a runner whose box is cut by a
  pillar or a crowd. A false alarm in a review queue costs less than a missed
  one.
- **Two walkers in the Shibuya crowd**, one under an umbrella, at 2.0 and
  2.8 body heights/s. That is two in 58 s of a very dense crossing, about 120
  an hour. **In crowds that dense, expect false "running" flags at that rate.**

No other flag fired. Nobody fell, and no tracker id lived 60 s in any clip, so
loitering could not be tested on this footage either.

**Again at the live rate, with the tracker told the skipped frames** (the
default since December 2026; README, *Tracking at the live rate*). The ten
scenes were run through the app itself, which detects on the frames it keeps up
with. The default tracker raised the same false flags as tracking every frame,
and no new kind: the bus advertisement and the two Shibuya walkers. Stock
ByteTrack raised only the Shibuya two. It loses the cyclist on the fast bus the
way it loses a real runner. In the first run the stock tracker happened to run
at about half the rate on the 720p Glasgow clip and on Shibuya, so the two bus
clips (1080p and 720p) and Shibuya were run again, the two trackers alternating
clip by clip:

| run | default tracker | stock ByteTrack |
|---|---|---|
| all ten scenes, 606 s | 3: the bus at 720p, the two Shibuya walkers | 2: the Shibuya walkers |
| the bus and Shibuya clips again | 4: the bus at 1080p and at 720p, the two Shibuya walkers | 2: the Shibuya walkers |

No fall or loitering flag fired with either tracker.

---

## Measured against labelled events

Ordinary footage can only count false alarms: nothing happens in it.
`tools/measure_behaviour_truth.py` runs the monitor, with the app's detector
and tracker, over three public datasets in which the events are labelled —
41.9 minutes in all:

- **CUHK Avenue** (a campus walkway, 640×360): 21 test clips with their unusual
  events boxed frame by frame. The boxes only say "abnormal"; which events are
  people running was judged by eye — 12 of them. The 16 training clips hold
  ordinary walking, and any flag on them counts as false.
- **UR Fall Detection** (a side camera in a room, 320×240): 30 falls, and 40
  clips of ordinary activity — sitting down, crouching, lying down on a bed.
- **CAVIAR** (a lobby filmed from above, 384×288): people walking, meeting,
  fighting and running off, falling down; every person boxed and labelled by
  hand.

| flag | labelled events | caught | caught, of those it can see | median delay | flags on something else |
|---|---|---|---|---|---|
| running | 18 | 5 | **5 of 12** | 0.7 s | **0** in 41.9 min |
| fall | 34 | 6 | **6 of 8** | 3.4 s | **0** in 41.9 min |
| loitering | 0 | — | — | — | 1 in 41.9 min |

*Can see* means the event is within the rule's reach at all: a runner at least
48 px tall; a faller who was upright before (height/width ≥ 1.6) and lies on
the floor for the 1.5 s the rule waits before the clip ends.

**Running.** The five caught were sprints, 2.2–2.8 body heights/s at their
fastest. Of the seven missed, six peaked at 1.3–1.75 body heights/s, under the
2.0 the rule needs, and the tracker split the seventh into two pieces, 12 and
7 frames long, too short to measure. The six runners in CAVIAR are 17–30 px
tall, below what any speed rule can judge.

**Falls.** The UR Fall clips end soon after the fall: in 22 of the 30 the
person is on the floor for less than 1.5 s before the footage stops, so they
cannot be caught by design. The CAVIAR lobby is filmed from above, where a
standing person is barely taller than wide (height/width 0.8–1.5), so the rule
cannot tell standing from lying there. Of the eight within reach, six were
caught, 3.4 s after the fall began at the median: the fall itself, then the
1.5 s hold. The two missed, from the tracker's own boxes:

- **fall-19** — never found on the floor at all. A person lying down is what
  detectors trained on everyday photos see least.
- **fall-20** — found on the floor, but lying along the camera's line of sight:
  the box is barely wider than tall, height/width 0.9–1.1, around the 0.9 the
  rule needs. Accepting 1.1 would also accept someone crouching.

**False alarms.** No running flag on anything else in 42 minutes. The rule
used to raise one: someone coming out from behind a pillar at a fast pace,
blurred and seen in scattered frames. It no longer does, since the person must
be found in at least half the frames of the window (see *At the rate the live
app runs*). One loitering flag: a man who stood in one spot at
the edge of an Avenue training clip for the whole minute, which is what the rule
describes. No labelled loitering exists in these datasets, so how much it
catches is not measured.

**Why the running threshold stays at 2.0.** The same tracks, replayed at lower
thresholds (measured with the earlier rule, which needed five sightings in the
window and raised the pillar flag above):

| running threshold | runners caught, of the 12 it can see | flags on something else, 41.9 min |
|---|---|---|
| **2.0** (shipped) | 5 | 1 |
| 1.7 | 6 | 3 |
| 1.5 | 9 | 9 |

At 1.5 it catches four more runners and raises eight more false alarms, four
of them on UR Fall clips: at the end of a fall, or on the floor just after it.
Speed alone cannot separate a jog from a brisk walk or a fall — the fastest
ordinary walker on the promenade measured 1.49. Catching joggers needs another
cue, such as the legs from the pose model, and that is not built.

**At the rate the live app runs.** The figures above track every frame of
the footage. The live app detects on as many frames as it keeps up with: on
this laptop about 7.6 a second on a 720p street with identity on, 6–10 on a
1080p street with identity off, and 2.7 with it on. An earlier version of this
section replayed the every-frame tracks at those rates and found 5 runners of
12 at 7 a second. That was wrong: the live tracker never has every-frame
tracks. Tracked at the rate itself (`--rate R --live`), stock ByteTrack lost
the runners, and now the tracker is told the frames it skipped (README,
*Tracking at the live rate*):

| tracker, frames a second | runners caught, of the 12 it can see | false running flags, 41.9 min | falls caught, of 8 | false falls |
|---|---|---|---|---|
| ByteTrack, every frame (25–30) | 5 | 0 | 6 | 0 |
| stock ByteTrack, 10 | 1 | 0 | 2 | 0 |
| stock ByteTrack, 7 | 0 | 0 | 1 | 0 |
| stock, skipped frames predicted, 10 | 3 | 0 | 6 | 0 |
| stock, skipped frames predicted, 7 | 0 | 0 | 5 | 0 |
| **gaps told (default), 10** | **4** | **0** | **6** | **0** |
| **gaps told (default), 7** | **5** | **0** | **5** | **0** |
| Ultralytics Tracker, every frame | 7 | 3 | 4 | 0 |
| Ultralytics Tracker, 10 | 4 | 1 | 4 | 0 |
| Ultralytics Tracker, 7 | 0 | 0 | 4 | 0 |

Six of the seven runners missed at 7 a second are missed at full rate too;
four of them jog at 1.1–1.5 body heights/s, under the threshold. The
Ultralytics Tracker (2026) catches more runners at full rate but raises false
flags and loses half the falls, so it is not used.

Running used to need five sightings inside its 0.6 s window. At 7 frames a
second that is every frame examined, so one missed detection silenced the rule,
and on replayed tracks it caught 3 of the 12. It now needs four sightings, which still gives three
steps, so one tracker jump cannot carry the median. It also needs the person in
at least half the frames examined over the window. That keeps out tracks seen
in only a few scattered frames, which at full rate raised a false flag.

Measuring speed over a fixed 0.15 s instead of frame to frame was also tried,
to make speed independent of the rate. On these tracks it was worse: 6 caught
and 4 false flags at full rate, 3 caught at 7 a second.

Below 5 frames a second running cannot fire at all, and below 2 falls cannot.
The monitor measures its own rate. When the rate is too low it says so in the
log and on screen ("Too slow for: running"): a rule that cannot fire is blind,
not quiet.

This footage is not the target site. The figures say what the rules do; the
false-alarm rate on a site has to be measured there (see *Review*).

---

## Bugs the tests and the footage found

- **A spectator handed a runner's history.** The fall relink below gave a new
  track the history of one that had just vanished, if the new box was low and
  wide where that person stood. Behind a crowd barrier a spectator shows only
  head and shoulders, a box as wide as it is tall. On the Berlin marathon one
  was found just as a runner 730 px tall left the picture in front of it: it
  took over the runner's history and was flagged as running, in two runs of
  two. The new box must now be at least half as long as the vanished person
  stood tall (`FALL_RELINK_MIN_LENGTH`). UR Fall's fallen man lay 0.85 of his
  height; the spectator was 0.09. Over the labelled footage, in all six
  tracker and rate settings, 95 relinks were made with the check off. Every
  one on a fall clip was 0.6 or more; the check cuts relinks on two
  daily-activity clips only (0.43 and 0.18), and neither had led to a flag.

- **A fall lost with the track.** A falling body changes shape faster than the
  tracker's motion model allows, and a person on the floor is harder to detect,
  so trackers lose people exactly as they fall. On UR Fall footage (fall-01)
  the man came back lying down under a new id, with no upright history for the
  rule to compare against, and the fall went unflagged. A new track that
  appears lying (height/width ≤ 1.2) where an upright one vanished in the last
  1.5 s now takes over its history. A newcomer who is standing, or merely
  shorter because something hides their legs, does not. The first version
  measured "where they stood" from the last box before the loss, which is
  mid-fall: squashed, and on fall-01 cut off by the bottom of the picture. It
  missed his lying box by one pixel. It now measures from his upright boxes in
  the second before, and fall-01 is caught.
- **A fallen person read as running.** Speed is divided by body height, and on
  the floor the box is short and jittery: its twitches, divided by the lying
  height, came to 2–3 body heights/s. Three of the 30 UR Fall clips raised
  "running" just after the fall. Speed is now divided by the person's standing
  height over the last 2 s (at least 70% of it). Those three flags are gone. A
  runner crossing the view keeps their height, and is judged as before.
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
| `CROWD_MASTER_RESTRICTED_ZONES` | `{"Store room": ["22:00", "06:00"]}` | zone → restricted hours (areas drawn with `1` are kept in `DATA/restricted_areas.json`) |
| `CROWD_MASTER_LEFT_OBJECT_SEC` | `30` | how long nobody has been by a thing before it is flagged |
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
venv\Scripts\python.exe tools\measure_behaviour.py clip1.mp4 clip2.mp4 --out flags.jpg
```

Prints flags per hour of footage by type and how long tracker ids survive, and
draws each flagged moment with what was measured. On ordinary footage every flag
is either a false alarm or harmless behaviour, so flags per hour is the upper
bound on the review load an operator would carry.

```bash
venv\Scripts\python.exe tools\measure_behaviour_truth.py --caviar DIR --urfd DIR --avenue DIR --cache tracks
venv\Scripts\python.exe tools\measure_behaviour_truth.py --caviar DIR --urfd DIR --avenue DIR --cache tracks --run-speed 1.5
venv\Scripts\python.exe tools\measure_behaviour_truth.py --caviar DIR --urfd DIR --avenue DIR --cache tracks --rate 7
```

Catches and false alarms against the labelled datasets above (where to get
them is in the tool's header). The first run keeps the detector's tracks in
`tracks/`; later runs replay them on the CPU in minutes, which is how a
different threshold is tried. `--rate` examines only that many frames a
second, as the live app does.

```bash
venv\Scripts\python.exe tests\test_behaviour.py
```

51 checks: each flag fires on what it describes and stays quiet on ordinary
movement; somebody's feet in a drawn area are flagged after 0.6 s and a body
in front of it, or a box jumping in for three frames, is not; restricted hours
are kept; a panning camera raises nothing; a 25-px person is not judged on
speed; a fall is still caught when the tracker loses the person mid-fall and
finds them again lying down, and a standing newcomer does not inherit anyone's
history; a fallen person's twitching is not running; a runner is flagged and a
walker is not at 25, 8 and 6 frames a second, and a track seen in one frame of four is not judged; a rate too low for a rule is
reported.

```bash
venv\Scripts\python.exe -m pytest tests/unit/test_left_objects.py tests/unit/test_zones.py
```

Things left behind, on scenes drawn by the test: a bag left is flagged once,
after its time, also where another bag had lain and was taken away; nothing
while somebody stands by it, for something too big, for a patch that grows too
big before its time is up, for something that appeared with nobody near, for a
shadow, a change of light, something up on a wall, the floor where a bag was
taken away, or the seat somebody got up from, or while the camera moves;
whoever sat there before somebody else brought it is not with it, whoever
brought it is; the close-ups can say *person*, both of them, or name the bag.
Areas: an L-shaped area, feet
not the middle of the box, hours across midnight, broken files, drawing with
the mouse and keys, and the old rectangles.
