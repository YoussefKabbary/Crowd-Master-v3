# Crowd Master v3 — work in progress

> **In development.** This is the line after Crowd Master v2.2. The counting,
> tracking and speed work is tested and measured (see "Speed" and "Tests").
> Watchlist matching and behaviour flags are measured on public footage —
> faces on ChokePoint, appearance on ten public scenes, behaviour against three
> labelled datasets — but **not yet on any site's own camera**. They propose
> candidates and flags for a person to review; nothing here is to be acted on
> alone. For the finished, audited version see
> [Crowd-Intelligence-System](https://github.com/YoussefKabbary/Crowd-Intelligence-System).

Real-time crowd analytics for video files and live cameras: person detection and
tracking, gate (door) entry/exit counting, per-zone occupancy, heatmaps, anomaly
alerts with saved video clips, and a per-session PDF/CSV report.

Built on YOLOv8 (detection + pose) with ByteTrack, PyTorch and OpenCV. The whole
detection pass takes about 30 ms per frame on a laptop RTX 3050, and about 20 ms
with the optional TensorRT engines (see "Speed").

![Crowd Master running](docs/screenshot.jpg)


> **v3 adds a watchlist layer** — matching people against reference photos,
> following one person between gates and zones, and a control-room alert.
> It is capability-gated: on 640x360 footage face matching is impossible and the
> system says so instead of returning silence. See **[IDENTITY.md](IDENTITY.md)**
> for what it can do on your camera, the measured costs, and how to use it.
>
> It also adds **behaviour flags** — running, falls, loitering, counter-flow,
> tailgating, intrusion — as a review queue rather than a prediction. See
> **[BEHAVIOUR.md](BEHAVIOUR.md)**. And it fixes a tracker reset that had broken
> the counting of people crossing a gate together.

## What it does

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

## Version

**v2** — the system audited, measured and fixed. Every performance figure here
was measured on the hardware named beside it; `AUDIT.md` records what was broken
and how each finding was reproduced.

**v3, in progress (this repository)** — watchlist identity matching (face /
appearance re-identification / clothing), gated on whether a camera's pixels
actually support the method; search of recorded footage by photo; journeys;
behaviour flags; and the v2.2 speed work. Face matching is measured on public
footage (ChokePoint: at its threshold no comparison between two different
people passed in 81,792, and every face from 30 px between the eyes was
matched); appearance matching on this project's own footage; behaviour flags
against labelled public datasets (falls: 6 of the 8 a camera could see;
running: 5 of the 12 runners it could see, every sprint, also at the 7 frames a
second the live app examines; no false fall or running flag in 42 minutes). Gait was measured and dropped: it could not tell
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
| `Ctrl+R` | trigger retrain | | |

Gates are saved to `DATA/gates.json` and reloaded automatically.

## Configuration

Everything is overridable by environment variable — no code edits needed.

| Variable | Default | Meaning |
|---|---|---|
| `CROWD_MASTER_VIDEO` | `test_video.mp4` | video file; skips the launcher |
| `CROWD_MASTER_INPUT_MODE` | `file` | `file` \| `webcam` \| `rtsp` |
| `CROWD_MASTER_CAMERA_INDEX` | `0` | webcam index |
| `CROWD_MASTER_CAMERA_URL` | — | RTSP URL |
| `CROWD_MASTER_DATA_DIR` | `./DATA` | all outputs, logs and reports |
| `CROWD_MASTER_DEVICE` | auto | `cuda` \| `cpu` |
| `CROWD_MASTER_IMGSZ` | `640` | network input size; `960` = crowd mode (see "Speed") |
| `CROWD_MASTER_TARGET_FPS` | `25` | adaptive input size aims for this; `0` = off |
| `CROWD_MASTER_TRT` | `1` | use TensorRT engines when present (see "Speed") |
| `CROWD_MASTER_FP16` | `0` | FP16 for the PyTorch models; measured no faster, so off |
| `CROWD_MASTER_BODY_MODEL` | `yolov8s.pt` | body detector weights |
| `CROWD_MASTER_HEAD_MODEL` | `yolov8s-pose.pt` | pose model used for heads |
| `CROWD_MASTER_TRACKER` | `bytetrack.yaml` | or `botsort.yaml` |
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
| `CROWD_MASTER_HEADLESS` | `0` | no window, no key waits |
| `CROWD_MASTER_MAX_FRAMES` | `0` | stop after N frames (0 = unlimited) |
| `CROWD_MASTER_LOOP` | `1` (`0` headless) | loop the video at end |
| `CROWD_MASTER_RECORD` | — | also save what the operator sees (boxes, HUD, alert banner) to this video file |
| `CROWD_MASTER_ZONES` | one prayer hall's | JSON `{"name": [x1, y1, x2, y2]}` in frame fractions; `{}` for none (see "Zones") |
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

The detection changes from Crowd Master v2.2, ported here:

- **Input size and precision are what the app says they are.** Earlier builds
  reported 960×540 FP16 and ran 640 FP32. `CROWD_MASTER_IMGSZ` and
  `CROWD_MASTER_FP16` are now passed on every call.
- **Body and pose networks run in parallel threads.** Same boxes, less time,
  steadier worst case.
- **Adaptive size changes the network input, not the frame.** Shrinking the
  frame while the network scaled it back up saved nothing and lost detail. It
  is judged on detection time, so a slow camera is not read as a slow GPU.
- **Aspect ratio kept**; 4:3 and portrait video are no longer squashed.
- **Drift score bounded** to [0, 1]; an empty room used to show values like 176666.
- **TensorRT** (optional, NVIDIA): `pip install "tensorrt-cu13==10.16.1.11"`
  then `python tools/export_trt.py` (about 4 min per model, once per machine).
  The app uses the engines on its own and falls back to the `.pt` if an engine
  does not load. TensorRT 11 builds FP16 only through `nvidia-modelopt`, so use 10.x.

Whole detection pass (`tools/profile_worker.py`, 400 frames, RTX 3050 laptop,
run back to back):

| Clip | v3 before | v3 now, PyTorch | v3 now, TensorRT |
|---|---|---|---|
| Glasgow, dense crowd | 38.0 ms (p95 46.7) · 19.0 people | 30.2 ms (p95 38.2) · 19.7 | **19.6 ms** (p95 24.4) · 19.8 |
| Shibuya, distant people | 37.2 ms (p95 48.3) · 3.6 | 27.9 ms (p95 35.6) · 3.6 | **17.3 ms** (p95 23.0) · 3.6 |

People found are detections at conf 0.25, not verified matches. The identity
stage still receives the full-resolution frame; only detection is affected.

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
would have seen, frame for frame — the demo recordings are made this way.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                                   # 67 unit tests, no GPU, a few seconds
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
not. `--no-heads`, `--model` and `--infer-width` let you measure a change without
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
| `tools/export_trt.py` | builds TensorRT engines |
| `AUDIT.md` | code review: defects, measurements, what is outstanding |

## Notes

`AUDIT.md` records the 2026-09-04 review — what was broken, how each finding was
measured, and what is still open. Several fixes in it came from writing the
tests rather than from reading the code.

## License

MIT — see `LICENSE`.
