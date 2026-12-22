# Hand-over between cameras

A person flagged at one camera is looked for at the next ones. Each camera tells
the others of the site whom it flagged and why, with a picture and what the
person looks like as numbers. The next cameras compare everybody they see with
those numbers, and put the best look-alike on a card for an operator to answer.

**A look-alike is a suggestion, never an identification.** The card says
*LOOK-ALIKE - NOT CONFIRMED* and shows the picture from the first camera beside
the one here. Only an operator's answer, with their name, makes it the same
person. Nothing here acts on its own.

This works for every flag of v3:

| flagged at the first camera | what is handed over |
|---|---|
| a watchlist candidate (IDENTITY.md) | the person, with the watchlist entry they were matched to |
| running, a fall, loitering, counter-flow, tailgating | the person who was flagged |
| entering a restricted area (key `1`, BEHAVIOUR.md) | the person, with the area's name |
| something left behind | the one person who was by it when it appeared, if there was exactly one. It may be theirs, it may not; with nobody or several, nobody is handed over |
| an operator marking somebody (key `2`) | that person, with the operator's name |

Off until the cameras are given a shared folder (`CROWD_MASTER_SITE`).

---

## On screen

- **Bottom left, LOOKING FOR:** who other cameras handed to this one, why, from
  where and how long ago, with their picture.
- **Top right, the card:** the best look-alike here of somebody handed over.
  - `Y`: the same person. They are followed on from here, and this camera's
    picture of them is compared at the next cameras too.
  - `U`: not them. The next best look-alike, if any, is put forward.
  - `L`: hide the card, unanswered.
  - `0`: false alarm. The flag at the first camera was wrong; nobody is looked
    for any longer, on any camera.
- **Boxes:** amber with *"looks like gate's running - not confirmed"* on a
  look-alike nobody has answered yet; orange-red with *"same person as at gate
  (running)"* once an operator said yes. At the first camera, the flagged
  person's box says *"running - handed over"*.
- **HUD, HAND-OVER:** this camera's name, how many people it is looking for,
  how many cards wait for an answer, how many it handed on, and **No word from**:
  any camera that has said nothing for 20 seconds. Silence from a camera that
  stopped is not "nobody went that way".

The siren sounds at the next camera for one case only: somebody on the
watchlist whom an operator confirmed. A look-alike of a behaviour flag is a
card, never an alarm.

`Y`, `U` and `0` are recorded only with `CROWD_MASTER_OPERATOR` set, the same
as for the watchlist. While a watchlist banner is up the card waits, so that
`Y` and `U` answer one question at a time.

---

## Running a site

Every camera is its own Crowd Master, on one machine or several. They need a
folder they can all write to; for cameras on different machines, a network
share.

```bash
venv\Scripts\python.exe tools\run_site.py D:\site gate=rtsp://10.0.0.5/live hall=rtsp://10.0.0.6/live --next gate:hall
```

or, by hand, for each camera:

| variable | example | meaning |
|---|---|---|
| `CROWD_MASTER_SITE` | `D:\site` | the shared folder; turns hand-over on |
| `CROWD_MASTER_CAMERA` | `gate` | this camera's name (default: from the source) |
| `CROWD_MASTER_NEXT` | `hall,lift` | where somebody leaving this camera can go next; empty: every camera looks |
| `CROWD_MASTER_HANDOVER_SEC` | `300` | how long after the last sighting they are looked for |
| `CROWD_MASTER_HANDOVER_KEEP_HOURS` | `24` | after this, notices and pictures are deleted |
| `CROWD_MASTER_START_TIME` | `2026-12-20 18:30:00` | for a recording: when it was made |

With `CROWD_MASTER_SITE` set, each camera's own data (gates, areas, clips,
logs) goes in `DATA/<camera>`, and the watchlist is the site's, in the site
folder. Enrol into it with `CROWD_MASTER_SITE` set (`tools/enrol.py`).

**Clocks.** A live camera goes by the computer's clock, so the computers of a
site must agree on the time (Windows does this by itself on a network; check
it if cameras are on separate networks). A notice from more than 60 seconds in
the future is held until its time comes. A recording goes by
`CROWD_MASTER_START_TIME` plus its own position, so recordings made one after
another can be played one after another, or at once, and line up.

**One machine, little memory.** Every camera loads its own models: count on
about 1.5 GB each. `run_site.py --one-by-one` plays recordings one after the
other; a later camera reads what the earlier ones reported as its own clock
reaches it.

---

## What goes between cameras

In the site folder:

- `notices/<camera>.jsonl`: everything a camera said, one line each, appended.
  A flag (who, why, when, which cameras next), looks (where they are, the
  numbers as they get better, how they left: through which gate or which side
  of the picture), look-alikes, answers, confirmations and false alarms.
- `people/*.jpg`: the pictures on the cards.
- `cameras/<camera>.json`: rewritten every 5 seconds, so the others know it is
  there and which version of each method it runs.

The numbers are the identity engine's body network (`reid`) and clothing
colours (`clothing_wb`): what somebody looks like today, in these clothes. They
are not a face template, and no face template is made of anybody who was only
flagged. Pictures and notices are deleted after `HANDOVER_KEEP_HOURS`.

A camera that runs another version of a method says so in its heartbeat, and
the others do not compare its numbers by that method (a warning in the log
says which).

---

## How a look-alike is chosen

1. Everybody in view who is at least 48 px tall and not more than about a third
   hidden behind somebody else is looked at, up to four times a second each: one
   look a frame, three while somebody is being looked for. A look is one set of
   numbers; the last 12 are averaged. Nobody is compared on fewer than 4.
2. A person is compared with every picture that is certainly the flagged one:
   the first camera's, and any an operator said yes to.
3. Each comparison is in standard deviations above a typical stranger,
   weighted 0.75 body network and 0.25 clothes. It must reach **2.2** to be put
   forward; with clothes alone (no body network) 2.35.
4. One card per case at a camera at a time: somebody else is put forward only
   if they score more than the person already on the card. After a `U`, the
   next best who reached 2.2 is put forward.

At the first camera, a flag raised before the person has been looked at four
times is sent anyway; their numbers follow as they are taken.

---

## Measured

`tools/measure_handover.py`, on ChokePoint (Wong et al., 2011): the same 23–25
people walking through a portal, filmed by three cameras in each of two
sessions. Camera A is one camera of session 1, camera B another camera of
session 2: a different camera and a different moment, the same clothes. That
is the hand-over this is for: minutes apart, not days.

Everything is the real code: the app's detector and tracker at the rate the
app runs them (7.5 frames a second), the identity engine's numbers, and
`handover.py` writing and reading the shared folder. At A, every labelled
person is flagged about a second after they come into view. At B, the operator
is played by ChokePoint's labels: yes if it is the person flagged at A, no if
not. Smaller people are the same recordings shrunk before the hand-over looks
at them, as a ceiling camera would see them.

| people in view | right person put forward | wrong suggestions a case |
|---|---|---|
| ~387 px tall | 60 of 73 (82%) | 0.16 |
| ~97 px | 62 of 73 (85%) | 0.18 |
| ~70 px | 57 of 73 (78%) | 0.23 |
| ~54 px | 43 of 73 (59%) | 0.15 |

Three pairs of cameras; one of them is clearly harder (the first session's
third camera to the second session's first: 52–70%). The right person was put
forward a median 0.8–1.9 s after coming into view at B. The hand-over costs
B 2–7 ms a frame on average (95th percentile 10–22 ms) on an RTX 3050, on top
of the detection pass.

**What this does not show.** 25 people is a small crowd: in a busier place a
flagged person has more look-alikes, and more wrong suggestions come with them.
Different clothes defeat it: the numbers describe what somebody wears. Uniforms
do too. When the tracker swaps two people who cross, what is gathered about
one runs on under the other: on a busy street, a card's picture of the
look-alike was later replaced by a clearer one of the woman who had walked in
front of him. The card says "look-alike", and the operator answers from the
pictures, but a picture can change under them. Nothing here was measured on
your cameras; the answers your operators give are the measurement there
(`handover.csv`).

---

## Record

`DATA/<camera>/handover.csv`, one line for each thing done: who was handed
over and why, who was put forward and with what score, every answer and who
gave it, every confirmation and false alarm.

```
GET  /api/cases            the cases this camera knows, with their route
POST /api/cases/decide     case, sighting, same (true/false), operator (required)
POST /api/cases/judge      case, right (true/false), operator (required)
```

Answering a behaviour event (`/api/behaviour/review`) or a watchlist alert
(`/api/identity/decide`) that was handed over answers the case too: a false
alarm closes it on every camera.

---

## Tests

```bash
venv\Scripts\python.exe -m pytest tests/unit/test_handover.py
```

Cameras sharing a temporary folder: the right person put forward and nobody
else; the answer reaching the first camera; a false alarm closing the case
everywhere, and one wrong flag of two keeping the other; a camera that is not
next not looking; the window running out; a broken or half-written line not
stopping anybody; two cameras with the same name; the one person who stood by
a spot, and nobody when it was nobody or several.
