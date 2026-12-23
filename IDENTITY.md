# Watchlist matching, journeys and alerts — the v3 layer

What was added on top of v2: match people against a watchlist, follow one person
between gates and zones, and raise an alarm a control room cannot miss.

Read the first two sections before the rest. They decide what this is worth on
your camera, and they are the difference between a working tool and a
confident-looking one.

---

## 0. The short version — measured on real footage

Everything in this section was measured on **real 640×360 CCTV of a crowded
promenade** — four distinct clips, 2,634 person crops — with
`tools/measure_real_pairs.py`. Ground truth needed no labelling: two people
detected in the same frame are different people, and the same tracker ID half a
second later is almost always the same one.

**1. Face identification is impossible on this camera.** Eyes measured
**2.9 px apart** (median; p90 4.1 px). Identification needs about 90.

**2. Appearance can hold on to a person for about a second, not longer.**
How often the *same* person still clears the threshold, by time apart:

| same person, this long apart | ReID | clothing, white-balanced |
|---|---|---|
| 0.5–1 s | 81% | 67% |
| 1–2 s | 47% | 35% |
| 2–4 s | **13.5%** | **8%** |
| 4–10 s | **1.3%** | **3.6%** |

Meanwhile the typical stranger scores 0.67 (ReID) and 0.75 (clothing), and the
top 1% of strangers sit right at the thresholds. After a few seconds the real
person is statistically indistinguishable from a stranger. A reference photo
taken on another day — in other clothes — has no chance at all.

**So on this camera an automatic watchlist alarm does not work, and lowering a
threshold cannot make it work.** The end-to-end test confirmed it: two real
people were enrolled from a clip, the full application was run on that same
clip, and neither was flagged — their best scores were 0.909 and 0.948 against
thresholds of 0.937 and 0.949, at moments two to four seconds from the
reference. Lowering the white-balanced clothing threshold to 0.909 to catch the
first would flag **11% of stranger pairings** at least once — about one in nine.
The second missed by 0.001, which is noise, not a margin; tuning to it would be
fitting one sample.

The first end-to-end run of the full application was invalid. Its tracker ids
were being reset every frame by a warm-up bug (the warm-up track() call used
persist=False, which ultralytics then applied to every later call), so each burst
mixed sightings of different people. **Re-run with the tracker fixed:** one
alert was raised, and it was wrong. It flagged a woman in black whose box also
held the purple sleeve of the enrolled man walking beside her (0.943 against
0.937). Neither enrolled person was flagged in their own right. In a crowd,
neighbours' clothes inside a box are the dominant source of false matches.
Taking the histogram from the centre of the box was tried to stop it, and
measured to change nothing (frame d' 1.76 / 1.72 / 1.70 at 100 / 60 / 40% width):
narrowing removes the neighbour and the person in about equal measure.

**3. Ranking works far better than thresholding.** Asked not "is this him?" but
"who looks most like him?", the real person is near the top of the list:

| same person, this long apart | in the top 5 | in the top 10 |
|---|---|---|
| under 2 s | **99%** | 99.5% |
| 2–4 s | 77% | 87% |
| 4–10 s | 53% | 72% |

(ReID fused with clothing; galleries of about 20 people, where chance alone
gives 25% and 50%.) Showing an operator the ten closest people is useful.
Sounding a siren on the first one is not.

**4. Appearance-based stitching of journeys makes mostly wrong joins here.**
Every join the stitcher would make at lower thresholds was drawn as two crops
side by side and checked by eye: at 0.80, 8 of 20 looked right; at 0.90 one of
three was a man in white joined to a man in black. The stitching threshold
stays at 0.95, which on this footage means no joins — a journey here is a single
tracker fragment. A wrong join tells you someone went where they never went,
which is worse than a journey that stops.

**5. What does help, measured.** Deciding on a burst of six sightings (about
half a second) instead of one crop, and fusing ReID with clothing, raised
separation from d' 1.76 to 3.61, and at 1% false accepts cut misses on
short-gap pairs from 66% to 17.5%. That is now how decisions are made. It does
not change points 2–4: it makes short-range matching sharper, not long-range
matching possible.

*Re-measured on 2026-12-15, after a library update changed the ReID input.*
Ultralytics 8.4.99 handed the ReID model its crops as BGR; 8.4.239 hands them
over as RGB, the order the model was trained on. On the same four clips
(2,633 crops) ReID alone now separates people better: d' 2.34 per crop (was
1.76) and 3.66 per burst (was 3.29). Fused, the burst d' is 3.74 (was 3.61), so
clothing now adds little to ReID. Misses at 1% false accepts rose from 17.5% to
27%. That point rests on about ten different-person pairs, so it swings with
small changes. The thresholds in `identity.py` are the re-measured ones (fused
z 2.490, was 2.262). The other tables in this section and in 0b were measured
with 8.4.99 and have not been re-run yet. Section 3, *After a library update*,
covers how the app now catches this kind of change.

**What would make the watchlist work is a different camera, not different
code:** a face-capable camera placed for it (subject within about 3.5 m of a
1080p camera with a typical 60° lens, 7 m at 4K, twice that with a 30° lens),
or far fewer people per frame. Face matching itself is measured and works from
30 px between the eyes — section 2.

---

## 0b. The same measurements across ten scenes

Section 0 is one camera. To test whether it holds elsewhere,
`tools/measure_scenes.py` was run (with Ultralytics 8.4.99, before the ReID
colour change in section 0, point 5) over **606 seconds of footage from ten
scenes**, all ordinary public video:

- the four promenade clips
- Buchanan Street, Glasgow, at 1080p and at 720p
- the Shibuya crossing (1080p) — an edited compilation, with cuts and
  dissolves between several camera positions, so not a single fixed camera
- two metro stations
- a "shopping mall" clip that turned out to be mostly a roller-coaster ride
  filmed from the car — a moving camera, kept as a test of the motion check
- four Intel test clips: an office room, people crossing one at a time, a store
  aisle, and people walking towards the camera

It reports one table per scene (the full run is in
`docs/measurements/scenes-2026-12-14.md`); the lines that matter are below. Ground truth is the same as in section 0. The genuine pairs are one
person continuously in view, so every "same person" figure is a best case. A
reference taken on another day, in other clothes, does worse.

**Faces: only the clip made for face analytics comes close.** With people
walking straight at the camera, eyes were **15 px apart** at the median and
32 px at the 90th percentile — so about one person-frame in ten reaches the
30 px face matching needs (section 2; this table was taken against the old
90 px gate, which none reached). Glasgow at 1080p gave 9 px. A face watchlist
needs a camera placed for faces. A better stock camera does not get there.

**Separation is a property of the scene, and it varies about threefold.**
Burst d' with ReID and clothing fused:

| scene | burst d' (fused) |
|---|---|
| store aisle | 5.55 |
| Glasgow 1080p / 720p | 5.05 / 4.90 |
| face-on walkers (Intel) | 3.03 |
| Shibuya | 2.88 |
| promenade, four clips | 2.33 – 3.66 |
| office room (Intel) | 1.03 |

The office room fails for a reason worth knowing. People in grey and black
crossed an orange wooden floor. The clothing histogram ignores unsaturated
pixels by design, so what was left in every box was floor. White balance
estimated from a scene that is mostly orange floor made it worse: d' 0.04.
**Clothing colour cannot tell apart people in black, grey and white.**

**How long appearance holds a person also depends on the scene.** Same person
still over the shipped ReID threshold 4–10 s later:

| scene | still over the threshold |
|---|---|
| promenade | 0 – 1% |
| office room, face-on walkers | 0% |
| Shibuya | 37% (n 19) |
| store aisle | 38% |
| Glasgow | 48 – 51% |
| people crossing one at a time | 71% |

It fades fast where a person's look on camera keeps changing: walking towards
the camera (size and view change), or occluded in a dense crowd. It lasts where
people cross the view sideways at a steady size and stay unobstructed.

**The shipped thresholds transfer.** They were set to 1% on the promenade. On
every other scene with enough pairs, strangers over the **fused** threshold
stayed at **2% or less**. Single methods reached 4–5% in places: clothing on the
face-on walkers, white-balanced clothing in the office room. Fusion is the rule
to rely on.

**Search holds up in large crowds.** In the two scenes with big galleries, the
real person's place among every other person in the clip:

| scene | gallery | top 5, 0.5–1 s | top 5, 4–10 s | chance |
|---|---|---|---|---|
| Glasgow | 160 – 174 people | 90 – 92% | 67 – 74% | 3% |
| Shibuya | ~180 people | 99% | 67% (n 6) | 3% |

In scenes with a handful of people the chance level is too high for the figure
to mean anything.

**Resolution bought little.** The same Glasgow footage at 1080p and at 720p:

| | 1080p | 720p |
|---|---|---|
| eye distance | 9.1 px | 6.3 px |
| burst d' (fused) | 5.05 | 4.90 |
| still over threshold, 4–10 s | 51% | 48% |
| search | — | about the same |

What separates Glasgow from the promenade is mostly the scene itself: people
are larger in frame, move sideways and are less occluded.

**So the answer to "does the watchlist alarm work?" is: it depends on the
camera, and the tool now measures which case you are in.** Two kinds of camera
showed up in this footage:

- **Low-resolution, crowded, people walking towards the camera** (the
  promenade). An alarm does not work, and search is the useful mode.
- **Higher-resolution, people crossing sideways, little occlusion** (Glasgow,
  the store aisle). Strangers stay under the thresholds, and the same person is
  still above them 4–10 seconds later about half the time. An alarm for "the
  person seen a moment ago is back" is plausible there.

It is still not identification from a photograph taken on another day. Run the
tool on footage from your own camera before deciding which case you are in:

```bash
venv\Scripts\python.exe tools\measure_scenes.py clip1.mp4 clip2.mp4 --out scenes.md
```

---

## 1. What your camera can support

Identification methods need different amounts of image detail, and no model
closes that gap. Capability is measured per person, per frame, and only methods
the pixels actually support are allowed to run.

| method | needs | what a match licenses you to say |
|---|---|---|
| `face` | 30 px between the eyes | "this is that person" |
| `reid` | 96 px person height | "this is the same body I saw before" |
| `clothing` | 48 px person height | "dressed the same, this session, this light" |
| `gait` | — | nothing: measured, it cannot tell people apart (*Gait — measured*) |

Measured on this project's own 640×360 CCTV clip: **3.2 px** between the eyes
(median), **94 px** person height. So on that footage face matching is
impossible — off by a factor of nine — ReID is just out of reach, and clothing
is the only method available. The system says so at startup rather than
returning silence you could mistake for "nobody here is wanted": it logs how
close a face must come to this camera to be matched.

Face recognition needs a camera placed for it: subject within **about 3.5 m
of a 1080p camera** with a typical 60° lens, **7 m at 4K**, twice that with a
30° lens. That is a deployment decision, not a code change.

---

## 2. Measured on this machine

Synthetic 1280×720 clip, three people crossing two gates, RTX 3050,
onnxruntime 1.29 (CPU-only build), 700 frames.

| configuration | startup | ms/frame | gates in/out | best match |
|---|---|---|---|---|
| identity off (baseline) | 2.5 s | 117.4 | 0/0 | — |
| clothing only *(default)* | **2.5 s** | **107.7** | **3/0 ✓** | **0.987** |
| with ReID forced on | **26 s** | — | 0/0 | 0.874 |

Frame times on this machine vary enormously with load — the same build measured
108 ms idle, 218 ms with other work running, and 616 ms while the GPU was under
pressure. Treat any single figure as indicative and compare rows from the same
sitting, never across sessions.

*Later, with TensorRT engines and the v2.2 detection changes:* on the Glasgow
street at 720p, about 19 people in view, everything on (matching with ReID,
journeys, behaviour) runs at **68 ms a frame**, against 55 ms with identity off.
Before a fix it ran at 749 ms. White balance converted the whole frame for every
person's journey signature, and the slowdown fed itself (HANDOFF, section 4).

Two things follow from this, and both are now the default:

**ReID is skipped unless onnxruntime has a GPU provider.** On a CPU-only install
it costs ~232 ms per inference and ~26 s just to load. On the 10-second test clip
the run finished before detection began — the feature did not degrade, it
produced nothing while appearing to be switched on. Install `onnxruntime-gpu` to
get ReID back, or force it with `CROWD_MASTER_ID_REID=1`.

*Correction:* an earlier version of this page said clothing "scored higher" than
ReID here (0.987 against 0.874). Those were self-match scores on a synthetic
clip and said nothing about telling people apart. Measured properly on real
footage (section 0), **ReID separates people better than clothing** — d' 2.20
against 1.76 per frame, 3.29 against 2.62 over a burst. Skipping it on a CPU-only
install is a decision about cost, and it costs accuracy.

**Face matching is built in and needs two model files,** deliberately not
bundled: OpenCV's YuNet face detector (`face_detection_yunet_2023mar.onnx`, MIT
licence, 0.2 MB) and the ArcFace recogniser from InsightFace's buffalo_l pack
(`w600k_r50.onnx`, 174 MB — InsightFace licenses these weights for
non-commercial research only; check that before any other use). Put both next
to `identity.py`:

```powershell
curl.exe -L -o face_detection_yunet_2023mar.onnx https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx
curl.exe -L -o buffalo_l.zip https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
tar -xf buffalo_l.zip w600k_r50.onnx
venv\Scripts\python.exe tools\export_face_trt.py w600k_r50.onnx
```

The last line builds a TensorRT engine in about two minutes: ArcFace then takes
8 ms a face on the GPU instead of 75 ms on the CPU, and its embeddings agree
with the ONNX model's to a cosine of 0.99994. If the `insightface` package is
installed instead, it is used. Either way, face matching is the
highest-consequence part of the system and is switched on by a decision.

### Faces — measured on ChokePoint

ChokePoint (NICTA, CC BY-NC 4.0) films 25 people walking through a doorway
towards three cameras above it, 800×600, and labels every face with who it is
and where the eyes are. Each person was enrolled from the five closest frames
of one recording, and every face in a second recording — from all three
cameras, two of them looking from the side — was matched against all 25:
3,409 faces, 81,792 comparisons between different people, through the app's
own face code (`tools/measure_faces.py`).

| eyes apart | faces | found | right person ranked first | matched at 0.72 |
|---|---|---|---|---|
| 15–20 px | 59 | 100% | 98% | 81% |
| 20–25 px | 259 | 100% | 100% | 94% |
| 25–30 px | 491 | 100% | 100% | 98% |
| 30–40 px | 1,263 | 100% | 100% | 100% |
| 40 px and more | 1,337 | 100% | 100% | 100% |

Three decisions follow from it:

- **The threshold is 0.72**, the lowest at which none of the 81,792
  comparisons between different people passed. The 0.62 it replaces let 0.4%
  through — on a busy camera, tens of strangers an hour.
- **The gate is 30 px between the eyes**, not the 90 px this used to require.
  90 px is the passport-photo standard; the recogniser needs far less. 30
  rather than 25 is margin for what this footage lacks.
- **A face still decides from a single look, once a second per person**: from
  30 px up the true match was never missed.

What the numbers do not cover: everyone was filmed indoors, on one day,
walking towards the camera in good light. Motion blur, night, compression, a
cap, a mask or a niqab all lower them. And zero in 81,792 is not zero: those
comparisons come from 600 pairs of different people, each seen many times, so
they say little about how often two of thousands of strangers look alike to the
recogniser. A large watchlist needs its threshold measured on a large set of
people who are not on it.

**End to end, in the real app.** One ChokePoint recording made into a video,
the app run on it headless, one person enrolled from a head-and-shoulders photo
cut from the other recording: one candidate in 79 seconds — the right man, at
0.854, the first time his eyes measured past the gate (30.7 px) — and none for
the 24 other people who walked through.

That run also found that the face path had never worked live: the check
re-measured the eye distance on its crop without the pose keypoints, read 0 px,
and refused face matching for everyone the gate had just let in. Enrolment had
the opposite problem: it looked for the face in the top of a photo, where the
live path looks on a body, and cut a head-and-shoulders photo through the face.
Both are fixed and tested (`tests/unit/test_face.py`).

### Gait — measured, and not used

The gait method described a walk by how the person's box width/height ratio
oscillates with the stride. `tools/measure_gait.py` asked it the easiest
question there is: cut one walk into two stretches a second apart — same
person, same camera, same clothes — and see whether they look more alike than
the walks of two different people. On CUHK Avenue, 83 people walking at 128 px
or taller:

| | similarity |
|---|---|
| same person, two stretches of one walk | 0.945 ± 0.046 |
| two different people | 0.943 ± 0.052 |

A separation of d′ = 0.05: none. The right person's other stretch ranked first
0% of the time (chance 1%), and 82% of strangers passed the 0.90 threshold,
exactly as often as the right person did. A method strangers pass as often as
the right person cannot even corroborate, so the engine no longer runs it;
`CROWD_MASTER_ID_GAIT=1` logs why and does nothing. Gait recognition needs a
real silhouette and a trained network, and a box ratio is neither. The class
and the tool stay, so that a better descriptor is measured the same way before
anything uses it.

### False accepts

`tests/test_identity.py` enrols one real person and tests three others who are
not on the watchlist:

```
non-enrolled people tested: 3
highest similarity to the enrolled person: 0.822
threshold: 0.93     margin: +0.108
no stranger was flagged: 0/3
```

Three people is not a false-accept rate. **Measure it on your camera**, with a
watchlist of people who are not in the footage, before anyone acts on output.
The thresholds in `identity.py` are uncalibrated placeholders.

`tools/measure_false_accepts.py` does that measurement on a video. Give it frame
ranges where the enrolled person is on screen; everyone else detected is treated
as a stranger:

```bash
venv\Scripts\python.exe tools\measure_false_accepts.py clip.mp4 --truth w1:0-78
```

It reports the score distribution for the real person and for strangers, the
false accepts and false rejects at the configured threshold, and the lowest
threshold that gives zero false accepts on that footage — with what it costs in
missed sightings. It scores exactly the way the live system does.

### Who is compared first

On a street some twenty people want comparing at once, and only a few can be.
Until 2026-12-23 they took turns, least recently compared first. The far crowd's
tracks break all the time, every new one joined at the front, and a person could
cross the picture and be gone before their second turn. The same Glasgow clip was
played to the app eight times that night, with the same passer-by on the
watchlist: the alarm sounded in four.

Now whoever looks like somebody on the list goes first, and again after a
second. The look costs nothing extra: everybody's clothing is taken twice a
second anyway, for the journeys (so with `CROWD_MASTER_JOURNEY=0` people still
take turns). **It decides nothing.** The six sightings and the threshold they
have to clear are what they were. Three are compared at a time. One of those
places always stays the line's, so that many look-alikes cannot keep everybody
else waiting, and people who have left the picture no longer hold theirs.
Played four times more, the alarm sounded every time, 8 to 9 s into the clip;
before, when it did sound, 13 to 14 s in.

One passer-by is an anecdote, so `tools/measure_queue.py` makes everybody the
wanted person once: everybody who is 100 px tall for 3 s or more, enrolled from
the last six looks of their own track, with the app's own scheduler running over
the clip until they leave.

| clip | people | before | in turn, places freed | look-alikes first | compared at every moment |
|---|---|---|---|---|---|
| Glasgow, one frame in 4 examined | 63 | 23% | 35% | **63%** | 75% |
| Glasgow, one in 2 | 68 | 18% | 19% | **57%** | 76% |
| Berlin marathon, one in 3 | 15 | 60% | 80% | **100%** | 100% |

The last column is the most any order could reach; the rest is the matching.

- **More wrong candidates come up as well**, since more people who look alike are
  compared: 6 over the 63 Glasgow runs instead of 3, none on the marathon. Of
  everybody raised there, about one in seven was wrong, before and after.
- **It costs about 2 ms a pass** on that street: the matching takes 17 ms instead
  of 15. A fourth place took 8 ms and raised nobody more to speak of (67%).
- **It measures the order, not the matching.** A picture from the same walk
  through the same light is the best there is. With one from another day fewer
  come up, in any order (section 0).

### Lighting — the failure that mattered most

Clothing matching was measured to be robust to brightness and size, and fragile
to the **colour** of the light:

| same person | similarity |
|---|---|
| unchanged | 1.000 |
| 30% darker (shade) | 0.964 |
| half the size | 0.999 |
| **warm indoor light** | **0.551** |

0.551 is far under the 0.93 threshold. A sunlit doorway and a lamp-lit hall
differ in exactly this way, so the wanted person went silent the moment they
walked from one gate's lighting into another's.

The fix is grey-world white balance, estimated from the scene **around** the
person — never from the person, which would neutralise the colour being
matched. It only works when both sides are corrected, so a white-balanced
signature is stored only when enrolling **from a frame of the camera's own
footage**, and is only ever compared with other white-balanced signatures.
A standalone photo has no scene to judge the light from and is matched as before.

Measured through the whole pipeline, on the test clip with the scene turned warm:

| enrolled from | real person missed | strangers flagged |
|---|---|---|
| a photo | **33 / 33 (100%)** | 0 / 66 |
| a frame of the footage | **11 / 33 (33%)** | 0 / 66 |

A large improvement, and not a complete one: a third of sightings still fall
under 0.93. On that clip a threshold of 0.585 would have caught every sighting
with no false accepts — but the "strangers" there are recoloured copies of one
person, and a threshold is not lowered on the strength of that. Measure it on
your camera.

**Enrol from footage whenever footage of the person exists.**

---

## 3. Using it

### Enrol someone

```bash
# preferred — from a frame of this camera's own footage
venv\Scripts\python.exe tools\enrol.py add-from-video --id w1 --label "Name" --video clip.mp4 --frame 40

# from a photo, when no footage exists
venv\Scripts\python.exe tools\enrol.py add --id w1 --label "Name" photo.jpg

venv\Scripts\python.exe tools\enrol.py list
venv\Scripts\python.exe tools\enrol.py remove --id w1
venv\Scripts\python.exe tools\enrol.py check photo.jpg
```

`add-from-video` stores a white-balanced clothing signature as well, which is
what keeps the match alive under different lighting (see *Lighting* above). If
the frame holds more than one person it refuses to guess and lists each box;
pass the right one with `--box x1,y1,x2,y2`.

**Several cameras** share one watchlist, in the site folder: enrol with
`CROWD_MASTER_SITE` set, and every camera of the site picks up the change
within a few seconds, without a restart. A candidate found at one camera is
handed to the next ones ([HANDOVER.md](HANDOVER.md)); a decision on the alert
answers the case on every camera.

### Search footage by photo

```bash
venv\Scripts\python.exe tools\enrol.py add --id w1 --label "Name" photo.jpg
venv\Scripts\python.exe tools\search.py --id w1 recording.mp4 --top 10 --out sheet.jpg
```

Ranks everyone in a recording by resemblance to the entry, in standard
deviations above a typical stranger, and draws a contact sheet for a person to
look through. Where someone comes close enough for their face (30 px between
the eyes) and the entry has one — from a photo, say — the face ranks them on
its own; everyone else is ranked by appearance.

Measured end to end on ChokePoint: one man enrolled from a single
head-and-shoulders photo cut from one recording, and the other recording
searched — 79 s, 25 people walking through, all of them scored. He ranked
first, 13.1 standard deviations above a typical stranger; the next, a
stranger, 3.2. The highest any stranger reached on ChokePoint was 6.8.

The tool reports which methods it could extract from each photo. A clothing
signature is only taken from a **full-body** photo — from a head-and-shoulders
mugshot the histogram would describe skin, hair and background, and would then
match strangers. The first photo is copied to `DATA/watchlist_refs/<id>.jpg` and
shown on the alert banner beside the live crop.

### Run

```bash
venv\Scripts\python.exe crowd_master_v3.py
```

### Keys

| key | does |
|---|---|
| `Y` | confirm the candidate on screen |
| `U` | reject it |
| `L` | hide the banner without judging it |
| `J` | write the journey report now |

`Y` and `U` require `CROWD_MASTER_OPERATOR` to be set to the reviewer's name. An
unattributed decision about whether a person is wanted is not an audit trail.

### API

Same guard as the rest of the API — loopback only, or an explicit `X-API-Key`.
These endpoints carry a person's route through a building, so if you move
`API_HOST` off loopback, set a key first; the server refuses to start otherwise.

```
GET  /api/identity              capability, backends, counts, thresholds
GET  /api/identity/alerts       recent alerts and how many are pending
POST /api/identity/decide       index, is_match, operator (operator required)
GET  /api/journeys              recent journeys + stitch statistics
GET  /api/journeys/{uid}        one journey, with its route as text
GET  /api/watchlist             entries — never the embeddings
```

### Settings

| variable | default | meaning |
|---|---|---|
| `CROWD_MASTER_IDENTITY` | `1` | watchlist matching on/off |
| `CROWD_MASTER_ID_FACE` | `1` | needs the two face model files (section 2) |
| `CROWD_MASTER_ID_REID` | `auto` | `1` forces it on a CPU-only install |
| `CROWD_MASTER_ID_CLOTHING` | `1` | the workhorse at CCTV resolution |
| `CROWD_MASTER_ID_GAIT` | `0` | no effect: gait is measured useless and does not run; `1` logs why |
| `CROWD_MASTER_ID_RATE` | `6` | watchlist checks per second |
| `CROWD_MASTER_ID_ZOOM` | `1` | re-inspect at native resolution |
| `CROWD_MASTER_ZOOM_MIN_W` | `1280` | only on a source at least this wide |
| `CROWD_MASTER_FACE_DET`, `CROWD_MASTER_FACE_REC` | `face_detection_yunet_2023mar.onnx`, `w600k_r50.onnx` | the two face model files, beside the app (section 2) |
| `CROWD_MASTER_JOURNEY` | `1` | build journeys |
| `CROWD_MASTER_ALERT_SOUND` | `1` | siren on a new candidate |
| `CROWD_MASTER_ALERT_CMD` | — | a command to run instead of the built-in siren |
| `CROWD_MASTER_ALERT_CLIP` | `1` | save a video clip with each alert |
| `CROWD_MASTER_ALERT_HOLD` | `12` | seconds the banner stays up |
| `CROWD_MASTER_ALERT_REPEAT` | `25` | quiet period per person |
| `CROWD_MASTER_ALERT_WEBHOOK` | — | POST each candidate as JSON |
| `CROWD_MASTER_OPERATOR` | — | reviewer's name, required to decide |

### After a library update

A new version of a library can change what a model sees without any error.
That happened here. Ultralytics 8.4.239 started handing the ReID model RGB
instead of BGR. A person enrolled under the old version then scored z 1.81
against a threshold of 2.26, so an alert that should have fired never did, and
nothing in the log said why.

So every reference now records a fingerprint: what its method gives for a
fixed synthetic image (`identity.probe_scene`). At start the app embeds that
image again. A cosine under 0.99 means the model, or the way pixels reach it,
has changed:

- references of that method are set aside (they stay in the file) and the
  log asks for the person to be enrolled again; enrolling again replaces them;
- a calibration file measured the other way is ignored, with a warning;
- if the built-in thresholds were measured another way, the log says so.

The fingerprints shipped with the code are in `identity_probes.json`; rewrite
them with `tools/write_probes.py` after re-measuring. Measured: swapping the
colour channels moves the fingerprint to cosine 0.72 for ReID, 0.86 for faces
and 0.06 for clothing. TensorRT and ONNX builds of the same model stay above
0.9999, so they count as the same model.

Ultralytics can also install packages while the app runs. For example, it
fetches onnxruntime-gpu when an ONNX model is asked to run on CUDA. One such
install failed half-way on this machine and left onnxruntime broken. The app
turns this off (`YOLO_AUTOINSTALL=false`) unless you set
`YOLO_AUTOINSTALL=true` yourself.

---

## 4. Following a person between gates

A tracker ID is not a person. Measured on this project's footage the tracker
issues **8.47 distinct IDs per person on screen**, with a mean unbroken run of 37
frames. Ask "where did he go" using raw track IDs and the answer is a second and
a half long.

`journey.py` keeps a layer above the tracker: a person is a chain of track
fragments stitched together by appearance, position and elapsed time. A person
unseen for 0.1–3 s is a candidate; a new fragment continues their journey if it
looks the same (similarity ≥ 0.95), is about the same size, and sits where they
could have walked to — within two body heights per second of where their
recent motion predicts.

**On the project's real footage this produces no joins, by design** — see
section 0, point 4. Lower thresholds were tried and checked by eye; most joins
were between different people. Two defects were fixed along the way and stay
fixed, because they matter on any camera where stitching can work:

- A person only became a stitching candidate a full second after vanishing,
  but trackers reissue an id within a few frames — so every new fragment
  arrived before the person it belonged to was eligible. Candidates are now
  everyone unseen for 0.1 s or more.
- The distance limit was a fixed 600 px/s, which let a person "move" across
  most of a 640-px frame in a second. It is now measured in the person's own
  height, from where their motion predicts they would be.

To evaluate stitching on your own camera, collect crops once with
`tools/measure_real_pairs.py ... --cache crops.pkl`, then run
`tools/measure_stitching.py crops.pkl <clip folder> joins.jpg 0.95,0.90,0.85`
and look at the contact sheet it draws: each join is the old fragment's last
crop beside the new fragment's first. Only lower the threshold if the joins at
the lower value are right.

Output looks like this:

```
Person #1 — Wanted Person A   seen 00:00:03-00:00:09  (6s, 2 fragments)
  stitched across 1 break(s), weakest join 0.97
00:00:03  Gate 1 entry
00:00:04  Entrance Door
00:00:06  Prayer Hall Front
00:00:08  Gate 2 exit
  => Gate 1 entry  |  Entrance Door -> Prayer Hall Front  |  Gate 2 exit
```

**Stitching is wrong in both directions.** It misses joins when someone is
occluded too long or the light changes, and it makes wrong joins when two people
dressed alike pass the same doorway seconds apart — which in a prayer hall full
of white robes is not a corner case. Every join records the similarity that
produced it, and `stats()` reports the join rate, so a journey can be audited
instead of believed. A journey with joins is a reconstruction, not an
observation.

---

## 5. Auto-zoom

Detection runs on a downscaled frame. A person 94 px tall there may be 280 px
tall in the original frame — pixels that were captured, discarded for speed, and
are still sitting in memory. `AutoZoom` goes back for them and re-inspects the
person at native resolution.

Measured on a 1280×720 source, using eye-to-eye distance:

| | inter-ocular |
|---|---|
| same scene downscaled to 640×360 | **30.1 px** |
| cropped from the native frame | **60.7 px** |

Exactly double — exactly the downscale ratio. The detail was thrown away by the
resize and recovered by going back for it. That is the benefit, and it is real.

**Upscaling the crop is not part of it.** That was assumed when this was written,
and the measurement refused it:

| | inter-ocular |
|---|---|
| native crop | 60.7 px |
| native crop enlarged 3× | unchanged |
| native crop at `imgsz=1280` | 53.8 px (worse) |

The models resize their input to a fixed size regardless, so enlarging
beforehand does nothing, and forcing a larger inference size made the estimate
worse. Upscaling is off by default (`max_upscale=1.0`).

Reproduce all of it on your own camera:

```bash
venv\Scripts\python.exe tools\measure_zoom.py clip.mp4
```

If the native row is still far below 30 px, face recognition on that camera is
not a tuning problem — it needs the subject closer or a longer lens. On a
640×360 camera there is nothing to go back for, and auto-zoom correctly changes
nothing.

---

## 6. What this system will not do

- **It never asserts an identity.** Output is a candidate with a score, for a
  person to confirm or reject.
- **The score is a similarity, not a probability of guilt.** 0.94 clothing
  similarity means two crops of fabric matched. The banner prints which of the
  two it is, next to the number.
- **It never acts.** No door, no lock, no message to anyone outside. The entire
  output is a sound, a banner, and a row in a log.
- **Every enrolment, candidate and decision is written to
  `DATA/identity_audit.csv` and `DATA/alerts.csv`**, append-only.

A false positive here flags a person as wanted. That is a different class of
consequence from miscounting a crowd, and the whole design is shaped around it.

---

## 7. When detection itself fails

Found while testing this layer: a CUDA out-of-memory killed the detection thread
mid-run, and the application carried on — window, HUD, CSV, API — publishing
zeros. A dead producer and an empty room look identical from the outside, and
the session report said "0 people, 0 gate crossings" as though the footage had
been empty.

The worker now survives a failed frame: it logs the error, drops the GPU cache,
steps the inference resolution down, and retries. After ten consecutive failures
it publishes `detection_error`, which appears as a red **DETECTION STOPPED**
chip on screen and in `/api/status`.

If you see that field set, every count in that response is the absence of
detection, not a measurement — do not average those zeros into anything. The
usual causes are another application holding the GPU, or a laptop GPU too small
for the configured resolution; `CROWD_MASTER_DEVICE=cpu` will keep it running,
slowly.
