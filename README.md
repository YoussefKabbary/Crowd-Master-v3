# Crowd Master v3

[![The film: eight new features in 94 seconds](docs/film.jpg)](https://github.com/YoussefKabbary/Crowd-Master-v3/releases/tag/v3.0.0)

**[The film](https://github.com/YoussefKabbary/Crowd-Master-v3/releases/tag/v3.0.0)**, 94 seconds, eight new features · **[The recordings it was cut from](https://github.com/YoussefKabbary/Crowd-Master-v3/releases/tag/v3.0.0)**, unedited

> **Finished.** v3 is complete: the line after Crowd Master v2.2. The counting,
> tracking and speed work is tested and measured (see "Speed" and "Tests").
> Watchlist matching, the hand-over between cameras, behaviour flags,
> restricted areas and things left behind are measured on public footage and
> research datasets — but **not on any site's own camera**. They propose
> candidates and flags for a person to review; nothing here is to be acted on
> alone. The audited v2 line is
> [Crowd-Intelligence-System](https://github.com/YoussefKabbary/Crowd-Intelligence-System).

Real-time crowd analytics for video files and live cameras: person detection and
tracking, gate (door) entry/exit counting, per-zone occupancy, heatmaps, anomaly
alerts with saved video clips, and a per-session PDF/CSV report.

Built on YOLOv8 (detection + pose) with ByteTrack, PyTorch and OpenCV. On a laptop
RTX 3050, finding and following the people takes about 30 ms a frame, and about
20 ms with the optional TensorRT engines. The whole app, live, with identity,
behaviour flags and left objects on and the picture drawn, examined 5 to 24
frames a second on the same laptop, by the scene and by how much memory other
programs left it (see "Speed").

![The watchlist alarm on a street: the banner, the candidate in red, everybody else in green](docs/screenshot.jpg)

*What the operator sees. The person on the watchlist is a passer-by standing in,
matched from behind with a picture from the same clip. Footage: University of
Edinburgh LTW, CC BY-SA 3.0, Wikimedia Commons; both pictures here are CC BY-SA
4.0, with the film's other credits in the [release notes](https://github.com/YoussefKabbary/Crowd-Master-v3/releases/tag/v3.0.0).*

> **v3 adds a watchlist layer** — matching people against reference photos,
> following one person between gates and zones, and a control-room alert.
> It is capability-gated: on 640x360 footage face matching is impossible and the
> system says so instead of returning silence. See **[IDENTITY.md](IDENTITY.md)**
> for what it can do on your camera, the measured costs, and how to use it.
>
> It also adds **behaviour flags** — running, falls, loitering, counter-flow,
> tailgating, entering a restricted area drawn on the picture, things left
> behind — as a review queue rather than a prediction. See
> **[BEHAVIOUR.md](BEHAVIOUR.md)**. And it fixes a tracker reset that had broken
> the counting of people crossing a gate together.
>
> And **a hand-over between cameras**: somebody flagged at one camera, by any of
> the above or by an operator, is looked for at the next ones, and the best
> look-alike is put on a card for an operator to answer. See
> **[HANDOVER.md](HANDOVER.md)**.

## What it does

Fifteen things: eight that are new in v3, and the seven of v1 and v2.

**New in v3**

1. **Watchlist alarm.** People are compared with reference photos by face, body
   and clothing, as far as the camera's pixels allow; in a crowd, whoever looks
   like somebody on the list first. A candidate is put on a red banner with its
   confidence, and a siren; a person answers ([IDENTITY.md](IDENTITY.md)).
2. **Journeys between gates.** Who came in by which gate, through which zones
   and out by which, for everybody the tracker could follow.
3. **Search by photo.** Everybody in a recording, ranked by resemblance to one
   picture, with the times.
4. **Face matching** from 30 px between the eyes, for the alarm and the search
   alike. Below that it declines instead of guessing.
5. **Behaviour flags.** Running, falls, loitering, walking against the flow,
   tailgating: movement only, for a person to review
   ([BEHAVIOUR.md](BEHAVIOUR.md)).
6. **Restricted areas**, drawn on the picture, with hours. Whoever steps in is
   flagged for review.
7. **Hand-over between cameras.** Somebody flagged at one camera is looked for
   at the next ([HANDOVER.md](HANDOVER.md)).
8. **Things left behind.** Something set down that nobody has been by for 30
   seconds: 13 of 16 caught on research footage. A packed waiting room can
   still fool it, and [how often is measured](BEHAVIOUR.md#things-left-behind).

**From v1 and v2**

- **Counts people** per frame, fusing body detections with pose-derived head
  positions.
- **Counts through gates.** Draw a line on the video; crossings are tallied by
  direction. Reliable for people crossing one at a time — see
  [the limits](#what-gate-counting-can-and-cannot-do).
- **Tracks named zones** (a doorway, a hall, a corridor) and records peak and
  average occupancy for each, so "how full was the hall at 18:30" is answerable
  after the fact.
- **Flags anomalies** — density surges, rapid evacuation, running — from optical
  flow and count dynamics, and saves a video clip either side of each one.
- **Forecasts** occupancy 5 s to 5 min ahead from a robust trend fit.
- **Serves it live** over a small REST API, and writes a session report as
  TXT/PDF plus a CSV time series.
- **Runs on any source**: a video file, a webcam or an RTSP camera, in a window
  or headless.

## Version

**v2** — the system audited, measured and fixed. Every performance figure here
was measured on the hardware named beside it; `AUDIT.md` records what was broken
and how each finding was reproduced.

**v3, finished (this repository)** — watchlist identity matching (face /
appearance re-identification / clothing), gated on whether a camera's pixels
actually support the method; search of recorded footage by photo; journeys;
behaviour flags; and the v2.2 speed work. Face matching is measured on public
footage (ChokePoint: at its threshold no comparison between two different
people passed in 81,792, and every face from 30 px between the eyes was
matched); appearance matching on this project's own footage; behaviour flags
against labelled public datasets (falls: 6 of the 8 a camera could see;
running: 5 of the 12 runners it could see, every sprint, also at the 7 frames a
second the live app examines; no false fall or running flag in 42 minutes); the
hand-over between cameras end to end on ChokePoint (the right person put
forward in 78–85% of cases with people 70–390 px tall, 59% at 54 px, about 0.2
wrong suggestions a case). Gait was measured and dropped: it could not tell
people apart. Nothing is calibrated on your camera yet, and nothing is to be
acted on until it is.

## Honest limits

This project keeps its measurements in the open, including the unflattering
ones. Two worth knowing before you rely on it:

- **Gate counting depends on tracker identity.** It is dependable for people
  crossing one at a time and not dependable for dense two-way flow through a
  wide opening. Measured and explained
  [below](#what-gate-counting-can-and-cannot-do).
- **Counting accuracy is unmeasured on real footage.** Detection is measured
  on public labelled footage ([Model choice](#model-choice)): in an overhead
  lobby the detector finds 29% of people 30–48 px tall and 55% of those
  48–96 px, at 86% precision. How well that adds up to a count is measured by
  a harness ([below](#measuring-accuracy)) that needs frames you have counted
  by hand, and none have been.

`AUDIT.md` records a full code review with the defects found, how each was
measured, and what remains outstanding.

---

## Quick start

```bash
python -m venv venv
venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then either double-click `run_crowd_master.cmd`, or:

```bash
venv\Scripts\python.exe crowd_master_v3.py
```

With no `CROWD_MASTER_VIDEO` set, a launcher window opens so you can browse for
a video or pick a camera.

## Keys

| Key | Action | Key | Action |
|-----|--------|-----|--------|
| `Q` | quit | `G` | gate draw mode (click + drag) |
| `P` | pause | `TAB` | select next gate |
| `N` | stats panel | `R` | reverse selected gate / reset view |
| `B` | boxes | `X` | delete selected gate / clear all |
| `H` | heads | `ESC` | deselect gate |
| `M` | heatmap | `S` | save snapshot |
| `Z` | zones | `V` / `C` | volume up / down |
| `F` | fullscreen | `+` / `-` | playback speed |
| `I` | image enhance | `]` / `[` | zoom |
| `T` | test-time augmentation | `W A D` + arrows | pan |
| `O` | detection on/off | `.` / `,` | seek ±5 s |
| `K` | controls overlay | `E` | export CNN to ONNX |
| `Ctrl+R` | trigger retrain | `J` | write the journey report now |
| `Y` / `U` | yes / no: the watchlist candidate on screen, else the hand-over card | `L` | hide the banner or the card, unanswered |
| `1` | draw a restricted area: click its corners, `Enter` | `2` | mark a person: click them to hand them to the other cameras |
| `0` | the hand-over card: the flag was a false alarm, stop looking on every camera | | |

Gates are saved to `DATA/gates.json` and reloaded automatically.

`Y`, `U`, `0` and `2` are not recorded until `CROWD_MASTER_OPERATOR` holds the
reviewer's name: every decision in the audit log has one. Adding someone to the watchlist
is in [IDENTITY.md](IDENTITY.md#3-using-it).

## Configuration

Everything is overridable by environment variable — no code edits needed. The
watchlist's settings are listed in [IDENTITY.md](IDENTITY.md#settings), the
behaviour flags' in [BEHAVIOUR.md](BEHAVIOUR.md), the hand-over's in
[HANDOVER.md](HANDOVER.md#running-a-site).

| Variable | Default | Meaning |
|---|---|---|
| `CROWD_MASTER_VIDEO` | `test_video.mp4` beside the app | video file; skips the launcher |
| `CROWD_MASTER_INPUT_MODE` | `file` | `file` \| `webcam` \| `rtsp` |
| `CROWD_MASTER_CAMERA_INDEX` | `0` | webcam index |
| `CROWD_MASTER_CAMERA_URL` | — | RTSP URL |
| `CROWD_MASTER_DATA_DIR` | `DATA` beside the app (`DATA/<camera>` on a site) | all outputs, logs and reports |
| `CROWD_MASTER_SITE` | — | the folder the cameras of a site share; turns the hand-over on ([HANDOVER.md](HANDOVER.md)) |
| `CROWD_MASTER_CAMERA` | from the source | this camera's name on the site |
| `CROWD_MASTER_NEXT` | — | the cameras somebody leaving this one reaches next; empty: all |
| `CROWD_MASTER_DEVICE` | auto | `cuda` \| `cpu` |
| `CROWD_MASTER_IMGSZ` | `640` | network input size; `960` = crowd mode (see "Speed") |
| `CROWD_MASTER_TARGET_FPS` | `10` | the input size steps down when the two networks alone cannot run 80% of this many times a second; `0` = it never changes |
| `CROWD_MASTER_MEMORY_HOLD_SEC` | `600` | after the card ran out of memory, how long the input stays smaller; the panel shows *GPU memory low* meanwhile |
| `CROWD_MASTER_TRT` | `1` | use TensorRT engines when present (see "Speed") |
| `CROWD_MASTER_FP16` | `0` | FP16 for the PyTorch models; measured no faster, so off |
| `CROWD_MASTER_BODY_MODEL` | `yolov8s.pt` | body detector weights |
| `CROWD_MASTER_HEAD_MODEL` | `yolov8s-pose.pt` | pose model used for heads |
| `CROWD_MASTER_TRACKER` | `trackers/bytetrack-gaps.yaml` | ByteTrack told the frames between detections ("Tracking at the live rate"); `bytetrack.yaml` is the stock one |
| `CROWD_MASTER_ONLINE_LEARNING` | `0` | see "Online learning" below |
| `CROWD_MASTER_LOG_EVERY_SEC` | `2` | CSV sampling interval |
| `CROWD_MASTER_CUDNN_BENCHMARK` | `0` | cuDNN autotune — see "Startup time" |
| `CROWD_MASTER_CONTROLS_SEC` | `12` | seconds before the controls panel auto-hides (0 = never) |
| `CROWD_MASTER_HUD_MIN_WIDTH` | `1280` | draw overlays at this width minimum (0 = off) |
| `CROWD_MASTER_SPEED_THRESH` | `30` | optical-flow magnitude that counts as running |
| `CROWD_MASTER_DENSITY_JUMP` | `8` | count jump that counts as a surge |
| `CROWD_MASTER_EVENT_CLIPS` | `1` | save a video clip around each anomaly |
| `CROWD_MASTER_EVENT_PRE` | `5` | seconds of footage kept *before* the trigger |
| `CROWD_MASTER_EVENT_POST` | `5` | seconds kept after |
| `CROWD_MASTER_EVENT_COOLDOWN` | `30` | minimum seconds between clips |
| `CROWD_MASTER_EVENT_WIDTH` | `960` | clips are downscaled to this width |
| `CROWD_MASTER_EVENT_BUFFER_MB` | `192` | cap on the pre-roll buffer |
| `CROWD_MASTER_HEADLESS` | `0` | no window, no sound, no key waits |
| `CROWD_MASTER_MAX_FRAMES` | `0` | stop after N frames (0 = unlimited) |
| `CROWD_MASTER_LOOP` | `1` (`0` headless) | loop the video at end |
| `CROWD_MASTER_RECORD` | — | also save what the operator sees (boxes, HUD, alert banner) to this video file, at the source's timing; costs CPU (see "Boxes on the frame they were found on") |
| `CROWD_MASTER_DISPLAY_HOLD` | `0.6` | most seconds the picture is held back so boxes sit on the frame they were found on; `0` = no hold |
| `CROWD_MASTER_ZONES` | one prayer hall's | JSON `{"name": [x1, y1, x2, y2]}` in frame fractions; `{}` for none (see "Zones") |
| `CROWD_MASTER_CROWD_THRESHOLD` | `15` | people in view that count as crowded: boxes are green below half of it, orange below it, red from it, and the panel says CROWDED; the hour-of-day factors lower it. One prayer hall's value: a busy street holds that many on an ordinary afternoon, so set it per camera. Detection does not change with it |
| `CROWD_MASTER_API_HOST` | `127.0.0.1` | see "API" below |
| `CROWD_MASTER_API_PORT` | `5055` | |
| `CROWD_MASTER_API_KEY` | — | required to bind off-loopback |
| `CROWD_MASTER_API_ORIGINS` | — | comma-separated CORS origins |

### Model choice

`yolov8s` is the default for both detectors. Measured at a real 960 px input,
the `s` pair costs about 5 ms more than the `n` pair and finds about 5 % more
people. (An older note here said `s` was faster; that was measured at 640 px
FP32 while labelled 960×540 FP16, see "Speed".)

**YOLO26, the newest family, was measured and not adopted**
(`tools/compare_detectors.py`, the app's own settings, public labelled footage):

| | `yolov8s` (default) | `yolo26s` |
|---|---|---|
| people found, 30–48 px tall (CAVIAR) | 29% | 55% |
| people found, 48–96 px tall (CAVIAR) | 55% | 86% |
| person lying on the floor found (UR Fall) | 83% | 93% |
| boxes that are a labelled person (CAVIAR) | **86%** | **42%** |
| time per frame, PyTorch, RTX 3050 | **11.7 ms** | 14.3 ms |

It finds far more people, small or lying down, but at the app's confidence
(0.25) most of its extra boxes are furniture: the same chairs and wall frames,
frame after frame. A box that never moves becomes a permanent "person" — in the
occupancy count and, after a minute, as a loitering flag. Adopting it needs its
own confidence threshold measured, and the identity and behaviour figures
measured again with it. To try it: `CROWD_MASTER_BODY_MODEL=yolo26s.pt`.

### Speed

**The floor, not the ceiling.** Every speed in this file comes from one mid-range
laptop: an RTX 3050 with 4 GB, an i5-11400H and 8 GB of memory, most of it in use
by other programs. Stronger hardware has room to raise them: more frames examined
a second, a shorter delay, and a larger network input, which finds more of the
people far away (not measured here). What no computer changes is the camera: a
face still needs its 30 px between the eyes.

The detection changes from Crowd Master v2.2, ported here:

- **Input size and precision are what the app says they are.** Earlier builds
  reported 960×540 FP16 and ran 640 FP32. `CROWD_MASTER_IMGSZ` and
  `CROWD_MASTER_FP16` are now passed on every call.
- **Body and pose networks run in parallel threads.** Same boxes, less time,
  steadier worst case.
- **The networks get the frame itself.** Each frame used to be shrunk to 960 px
  first, and the networks shrink what they get to 640 px once more. Shrunk
  twice, small people blur away: of the heads of spectators across a street,
  58% were found, and now 86%. Same networks, same size, no slower; the tables
  are below.
- **What needs only the picture is worked out beside the networks.** Did the view
  itself move, and what colour is the light: both used to wait until the people
  were found. On a thread of their own, and with the heat map on a quarter-size
  grid, the live app went from 5.2-8.0 to 9.5-12.1 detections a second on a
  1080p clip: three rounds, old and new in turn, on this laptop while other
  programs held most of its memory. The answers are the same (unit tests).
- **A laptop's card slows down under a light load.** Within five seconds of those
  runs it had gone from 1740 to 400-800 MHz, and the body network took 22 ms
  instead of 7. The driver decides that. *Power management mode: Prefer maximum
  performance* for `python.exe` in the NVIDIA Control Panel is the setting made
  for it (not tried here).
- **Adaptive size changes the network input, not the frame.** Shrinking the
  frame while the network scaled it back up saved nothing and lost detail. It
  is judged on the time the two networks take, and on nothing else. Judged on
  the whole pass, which since v3 also holds identity, behaviour and left
  objects, it took the input from 640 to 320 px within 15 seconds on this
  laptop. Half the people were lost, and it was no faster: a smaller input
  makes only the networks faster. From 40 people in view the picture is also
  read in tiles, and with **T** mirrored as well. The size then stays where it
  is: the networks share the card with those passes, so their time says nothing
  about it. The panel shows the size whenever it is below the one asked for.
- **Aspect ratio kept**; 4:3 and portrait video are no longer squashed.
- **Drift score bounded** to [0, 1]; an empty room used to show values like 176666.
- **TensorRT** (optional, NVIDIA): `pip install "tensorrt-cu13==10.16.1.11"`
  then `python tools/export_trt.py` (about 4 min per model, once per machine).
  The app uses the engines on its own and falls back to the `.pt` if an engine
  does not load. TensorRT 11 builds FP16 only through `nvidia-modelopt`, so use 10.x.

The detection pass alone, without identity, behaviour, left objects or display
(`tools/profile_worker.py`, 400 frames, RTX 3050 laptop, run back to back):

| Clip | v3 before | v3 now, PyTorch | v3 now, TensorRT |
|---|---|---|---|
| Glasgow, dense crowd | 38.0 ms (p95 46.7) · 19.0 people | 30.2 ms (p95 38.2) · 19.7 | **19.6 ms** (p95 24.4) · 19.8 |
| Shibuya, distant people | 37.2 ms (p95 48.3) · 3.6 | 27.9 ms (p95 35.6) · 3.6 | **17.3 ms** (p95 23.0) · 3.6 |

People found are detections at conf 0.25, not verified matches.

Then the networks were given the frame itself. Both ways back to back, 400
frames each:

| Clip | shrunk to 960 px first | the frame itself |
|---|---|---|
| Glasgow, 720p | 19.6 ms · 20.1 people, 11.3 heads | **18.7 ms** · **20.5** people, **12.0** heads |
| Shibuya, 720p | 17.4 ms · 4.5 people, 2.2 heads | **16.9 ms** · **4.7** people, **2.8** heads |
| Waiting room, 1080p | 34.2 ms · 12.0 people, 10.1 heads | **30.8 ms** · 11.9 people, 10.1 heads |

What that finds, on 40 frames of nine clips, checked against the same networks
at 1280 px (`tools/measure_input_frame.py`). No labels: it compares a network
with itself on a larger input, not with the truth. *Confirmed* is the share of
what was found that the larger input sees too.

| Clip | People found | confirmed | Heads found | confirmed |
|---|---|---|---|---|
| Waiting room, 1080p | 83% → **84%** of 412 | 84% → 81% | 85% → **90%** of 408 | 100% → 99% |
| Glasgow, 720p | 72% → **74%** of 1036 | 98% → 98% | 71% → **79%** of 732 | 98% → 98% |
| Shibuya, 720p | 36% → **40%** of 768 | 99% → 99% | 32% → **36%** of 782 | 93% → 94% |
| Marathon, spectators far behind the runners, 1080p | 66% → **69%** of 763 | 91% → 94% | 16% → **27%** of 259 | 89% → 91% |
| Marathon, spectators across the street, 1080p | 95% → 95% of 585 | 99% → 98% | 58% → **86%** of 487 | 97% → 97% |
| Four clips of 1 to 4 people, 404 to 432 lines | 100% → 100% of 234 | 100% → 100% | 99% → 99% of 230 | 98% → 98% |

### Boxes on the frame they were found on

Detection runs behind the picture. Its newest result is for a frame one to
five frames older than the newest frame. The tracker's box itself trails a
fast mover, because it is a Kalman estimate. The display used to draw the
newest result on the newest frame. With people walking, that did not show.
On a marathon clip, a runner's box sat beside the runner.

Now the picture is held back until the detector has seen it. Each frame is
drawn with the detector's own boxes from the detections on either side of
it, interpolated per track (`frame_sync.py`). The hold follows how long
detection takes, the 95th percentile of recent waits, and is never more than
`CROWD_MASTER_DISPLAY_HOLD` seconds (0.6). The HUD shows it as **Delay**. A
frame whose detection comes later than that is drawn with the newest boxes
carried forward. Counting, behaviour and identity still use the tracker's
boxes, on which they were measured.

Berlin marathon clip, 1080p, RTX 3050 laptop, identity on. Runners 350 px
and taller; each drawn box is compared with a full-resolution reference
detection on the same frame (`tools/measure_box_alignment.py`):

| Drawn | Runs | Detection a second | Picture delay, median | Box overlap (median IoU) | IoU 0.5 or more | Runners with a box |
|---|---|---|---|---|---|---|
| Before: newest result on the newest frame ¹ | 1 | 15 | none | 0.36 | 27% | 20% |
| `CROWD_MASTER_DISPLAY_HOLD=0`: newest boxes carried forward | 3 | 18-24 | none | 0.54-0.59 | 58-68% | 49-62% |
| **Held back** (default) | 4 | 14-22 | 0.11-0.30 s | **0.87-0.95** | **92-99%** | **74-91%** |
| Held back, stock ByteTrack | 3 | 16-22 | 0.11-0.17 s | 0.93-0.95 | 96-98% | 75-89% |
| Held back, while recording | 4 | 11-23 | 0.11-0.22 s | 0.89-0.95 | 95-99% | 78-90% |

¹ Measured while recording, with the recording as it was before the change below.

Each range is over the runs listed, on the same laptop. Its speed varied from
run to run, and boxes follow detection: the low ends come from the slow runs.
In the run with the longest hold (a median 0.30 s, 95th percentile 0.45 s),
74% of runners had a box; in the steady runs, 89-91%. Held back or not is
never close: 0.87 or more against 0.59 or less.

Measured again on 23 December 2026, four runs while other programs held most of
the laptop's memory: 7 to 11 detections a second, overlap 0.81-0.86, and 63-67% of
the runners with a box.

Telling the tracker the skipped frames matters most when detection is slow.
In the first runs, at 14-16 a second, 81% of runners had a box with it and 75%
with stock ByteTrack. Those stock runners without a box were nearly all found
by the detector (97%) but not yet taken up by the tracker (80%): a new track is
shown from its second detection, and half of them were at the edge of the
frame. At 22 a second the two trackers were within two points (89-91%).

**Recording** (`CROWD_MASTER_RECORD`) encodes each frame shown once, on a
low-priority thread. When the session ends, it rewrites the file to the
source's timing. It used to encode on the display thread, which held the
recording to the frames the display managed, so at 1080p the file played 1.7
times too fast. Encoding costs CPU: 16 ms per 1080p frame with OpenCV's MPEG-4
encoder, the cheapest one available here. In the first runs on the laptop
above, detection fell from 14 to 11 a second while recording. Repeated when the
laptop ran the same configuration at 22 a second, recording did not lower it
(21.9 with, 21.8 without, back to back).

### Tracking at the live rate

The app detects on as many frames as it keeps up with, of 25 or 30. On the
laptop above that was 14 to 24 a second on the marathon clip and about 7.6 on a
720p street, both with identity on (BEHAVIOUR.md), and 5 to 12 on the marathon
clip while other programs held most of the memory (Speed). ByteTrack as ultralytics ships
it assumes it sees every frame. Each update moves every track on by one frame,
so a runner detected every third frame was predicted a third of the way,
missed, and given a new id. A new track is confirmed only if its next
detection overlaps its first, and with frames skipped a sprinter's does not,
so a runner first seen mid-stride was never tracked at all.

`gap_tracker.py` (`trackers/bytetrack-gaps.yaml`, the default) tells the
tracker how many frames passed since its last update. Every track is moved on
by all of them, and a new track is confirmed by a detection of the same size
within the distance a sprint, 4 body heights a second, covers in that time.
Detected on every frame it tracks exactly as ByteTrack does (a unit test).

Labelled footage (BEHAVIOUR.md, 41.9 minutes), tracked at the rate the live
app examines:

| tracker, detections a second | runners caught, of 12 | falls caught, of 8 | false running or fall flags |
|---|---|---|---|
| stock ByteTrack, 7 | 0 | 1 | 0 |
| **gaps told, 7** | **5** | **5** | **0** |
| stock ByteTrack, 10 | 1 | 2 | 0 |
| **gaps told, 10** | **4** | **6** | **0** |
| either, every frame | 5 | 6 | 0 |

On the ten ordinary scenes (606 s, BEHAVIOUR.md) it raised the same false
running flags as tracking every frame: a cyclist printed on a moving bus, and
two walkers in the dense Shibuya crowd. Stock ByteTrack raised only the
Shibuya two. It loses the bus the way it loses a runner.

On the marathon clip, 45-48% of a near runner's steps from one detection to
the next ended its track with stock ByteTrack; 19-22% with the skipped frames
only predicted, and 17-24% with the gaps told, the default (two runs each).
Gate counting passes unchanged. The Ultralytics Tracker (2026) was tried too:
4 falls of 8 at every rate, and false running flags.
`CROWD_MASTER_TRACKER=bytetrack.yaml` gives the stock tracker back.

### Startup time

Roughly 11 seconds from launch to the first detection, most of which is
importing torch/ultralytics and initialising the CUDA context — largely fixed
costs. Two things that used to make it far worse:

`torch.backends.cudnn.benchmark` is **off**. It autotunes convolution algorithms
per input shape, which only pays off when the shape never changes; ultralytics
letterboxes frames to varying sizes, so the search is repeated rather than
amortised. Measured over four alternating runs it cost about 20 seconds of
startup and made steady state no faster:

| | benchmark=False | benchmark=True |
|---|---|---|
| first inference | 9.0 / 18.4 s | 26.9 / 32.6 s |
| startup total | 31.6 / 41.7 s | 51.8 / 52.6 s |
| steady state | 79 / 134 ms | 82 / 149 ms |

The second detector used by sliced inference and TTA is loaded on first use
rather than at launch, since slicing only engages once a scene is dense.

Note the spread in those steady-state figures: the same binary measures 43 ms on
an idle machine and over 130 ms with a couple of busy background processes. Take
any single timing here as indicative, not exact.

### Zones

`Config.ZONES` maps a name to a rectangle in frame fractions `(x1, y1, x2, y2)`.
The built-in set is one prayer hall's; for any other camera set your own, e.g.
`CROWD_MASTER_ZONES='{"Left pavement": [0, 0.35, 0.5, 1]}'`. Journeys report
where a person went by these names, so wrong zones mean wrong routes. A
malformed value stops the program with a message rather than falling back.
Occupancy per zone is written to `crowd_log.csv` as a `zone_*` column, summarised
in the session report (peak, average, busiest moment), and exposed on
`/api/status`. That is what turns "how many people are in frame" into "how full
was the hall at 18:30", which is usually the question worth asking.

Two zone names that differ only by case are counted as separate areas and are
indistinguishable in a report, so the tracker warns if it sees a pair.

### Event clips

When an anomaly fires, the seconds either side of it are written to
`DATA/events/` with an `events.csv` index. Frames are buffered in memory ahead of
the trigger, downscaled to `EVENT_WIDTH` and capped by `EVENT_BUFFER_MB`, so a
5-second pre-roll costs a bounded amount however large the camera's frames are —
at 1080p an uncapped buffer would be roughly 780 MB.

### Online learning

The CNN crowd regressor and its online trainer are **off by default**. Measured
on this hardware they cost 40–60% of the frame rate (20.0 FPS → 7.7–12.8 FPS)
while contributing a count of 0 in every logged session, because they train on
the detector's own output rather than on ground truth. Enable with
`CROWD_MASTER_ONLINE_LEARNING=1` if you want to work on them.

### API

`GET /api/status` returns live counts, gate totals, forecasts and anomalies;
`GET /api/health` is a liveness probe.

The server binds **loopback only** by default. To expose it on the network you
must set both `CROWD_MASTER_API_HOST` and `CROWD_MASTER_API_KEY` — it refuses to
start off-loopback without a key, and clients then send `X-API-Key`.

## Headless / batch

```bash
CROWD_MASTER_HEADLESS=1 CROWD_MASTER_MAX_FRAMES=400 \
CROWD_MASTER_VIDEO=clip.mp4 CROWD_MASTER_DATA_DIR=out \
venv/Scripts/python.exe crowd_master_v3.py
```

Runs with no window, stops on its own, and writes the CSV, TXT and PDF reports.
Add `CROWD_MASTER_RECORD=view.mp4` to keep a video of exactly what the operator
would have seen, at the source's timing — the demo recordings are made this way.
Recording takes CPU from detection; see "Boxes on the frame they were found on".

## Tests

```bash
pip install -r requirements-dev.txt
pytest                                   # 175 unit tests, no GPU, about a minute
ruff check .
python tests/test_gate_counting.py       # end to end, real models
```

CI (`.github/workflows/checks.yml`) runs ruff, the unit tests, then the gate
test on CPU.

Generates clips with a known number of people crossing a known line. This is the
regression test for the v5.2 bug where enabling sliced inference silently zeroed
every gate count.

It runs two groups:

**Sequential crossings — asserted.** People cross one at a time, so identity is
unambiguous and the count must match exactly.

**Simultaneous crossings — asserted.** This case was once only reported, on
the belief that three people crossing together defeat the tracker. The real
cause was a bug: warm-up bound the tracker to `persist=False`, so every live
frame started a fresh tracker. With that fixed the count is exact, and it is
asserted so the bug cannot return unnoticed.

### What gate counting can and cannot do

It is dependable when people cross a line one at a time or clearly separated —
a doorway, a turnstile, a corridor. It is **not** dependable for dense two-way
flow through a wide opening, because the count is only as good as the tracker's
ability to keep one ID on one person. Fixing that properly means
re-identification (appearance features), not tuning thresholds.

## Measuring accuracy

Every other benchmark here measures speed. To find out whether the counts are
*right*, label some frames by hand and compare:

```bash
venv\Scripts\python.exe tools\extract_frames.py clip.mp4 --count 200
# fill in the count column of clip_labels/labels.csv
venv\Scripts\python.exe tests\measure_accuracy.py clip.mp4 clip_labels/labels.csv
```

It reports MAE, RMSE and bias for each figure the system produces (`bodies`,
`fused`, `smooth`, `accurate`), so you can see which to trust. Bias matters as
much as MAE: a system consistently 2 low is easy to correct, one scattering ±4 is
not. `--no-heads`, `--model` and `--imgsz` let you measure a change without
editing code — for instance whether the pose model earns its 17-34 ms.

Counting 200 frames takes about an hour, once. Until it exists, no change can be
judged on accuracy — only on speed.

## Outputs

Everything lands in `DATA/` (or `CROWD_MASTER_DATA_DIR`):

| File | Contents |
|---|---|
| `crowd_log.csv` | time series: counts, forecasts, anomaly and drift scores |
| `crowd_report.txt` | session report — peaks, crowded periods, gate totals |
| `crowd_report.pdf` | the same report, formatted |
| `crowd_master.log` | run log |
| `gates.json` | gate geometry, reloaded on next run |
| `restricted_areas.json` | restricted areas drawn with `1`, and their hours |
| `behaviour_events.csv` | every behaviour flag and every verdict on it |
| `handover.csv` | who was handed to or from other cameras, every look-alike put forward and every answer |
| `drift_events.csv` | scene-drift events |
| `events/*.mp4` | clips saved around anomalies |
| `events/events.csv` | index of those clips |

## Project layout

| Path | What it is |
|---|---|
| `crowd_master_v3.py` | the whole application |
| `tests/test_gate_counting.py` | gate-counting regression test |
| `tests/measure_accuracy.py` | accuracy against hand-counted frames |
| `tools/extract_frames.py` | pulls frames out for hand-counting |
| `tests/unit/` | unit tests: gates, NMS, fusion, density, drift, adaptive size |
| `tools/profile_worker.py` | times each stage of the real detection thread |
| `tools/bench_speed.py` | times the two networks alone |
| `tools/measure_input_frame.py` | what the networks lose when the picture is shrunk before they get it |
| `tools/export_trt.py`, `tools/export_reid_trt.py` | build the TensorRT engines: the detectors, and the body network of the watchlist |
| `frame_sync.py` | holds the picture back so each frame is drawn with its own boxes |
| `tools/measure_box_alignment.py` | how well the drawn boxes sit on the people, on any clip |
| `gap_tracker.py`, `trackers/bytetrack-gaps.yaml` | ByteTrack told how many frames passed between detections |
| `identity.py`, `alerts.py`, `journey.py` | the watchlist, the control-room alert, journeys ([IDENTITY.md](IDENTITY.md)) |
| `behaviour.py`, `zones.py`, `left_objects.py` | behaviour flags, restricted areas, things left behind ([BEHAVIOUR.md](BEHAVIOUR.md)) |
| `handover.py`, `tools/run_site.py` | the hand-over between cameras, and starting the cameras of a site ([HANDOVER.md](HANDOVER.md)) |
| `tools/measure_queue.py` | whether, in a crowd, the wanted person is compared before they are gone |
| `tools/measure_handover.py` | the hand-over measured end to end on ChokePoint |
| `AUDIT.md` | code review: defects, measurements, what is outstanding |

## Notes

`AUDIT.md` records the 2026-09-04 review — what was broken, how each finding was
measured, and what is still open. Several fixes in it came from writing the
tests rather than from reading the code.

## License

Copyright (C) 2026 Youssef Kabbary. Free software under the
[GNU Affero General Public License v3.0](LICENSE): use it, study it, change it,
share it. Whoever passes on a changed version, or runs one as a service, has to
offer its source under the same licence. For other terms, write to me on
[LinkedIn](https://www.linkedin.com/in/youssef-kabbary/).

- YOLOv8, which it is built on, is AGPL-3.0 as well (Ultralytics sells its own
  licence for closed products).
- The face weights are not part of this repository. InsightFace licenses them
  for non-commercial research only ([IDENTITY.md](IDENTITY.md), section 2).
- Up to commit `cb75f20` this repository was published under MIT; those
  versions stay under it.
