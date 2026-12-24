# Dataset Inspection and Validation Report

This document records what the **supplied dataset actually contains**, what can and
cannot be concluded from it, and how the application compensates for what is missing.
Every number below was produced by running the inspection tools in this repository
against the real files — nothing here is assumed from the dataset's description.

Reproduce any of it with:

```powershell
python .\Dataset\prepare_dataset.py "<folder containing train/valid/test>"
powershell -ExecutionPolicy Bypass -File .\scripts\prepare_dataset.ps1
```

---

## 1. What was inspected

The dataset shipped with this repository (root folders `train/`, `valid/`, `test/`),
described in `README.roboflow.txt` as the Roboflow project **"8 ball detector" v2**
(`https://universe.roboflow.com/8ball/8-ball-detector-jcbfd`), licence **CC BY 4.0**,
annotated in TensorFlow Object Detection (CSV) format.

The repository the dataset arrives in also contains a C++ overlay that reads the
game's process memory. **That approach was deliberately not copied.** Only its physics
mathematics was studied; this application uses screen capture and image processing
exclusively. See `Documentation/PHYSICS_AUDIT.md`.

## 2. Measured contents of the supplied files

| Split | Annotated images | Boxes | `ball` | `collision` |
|---|---|---|---|---|
| train | 1,263 | 22,655 | 21,980 | 675 |
| valid | 122 | 2,316 | 2,244 | 72 |
| test | 60 | 1,115 | 1,077 | 38 |
| **total** | **1,445** | **26,086** | **25,301** | **785** |

* Classes present in the annotations: **`ball` and `collision` only.**
* Image sizes found: 1216×684 and 1705×1091.
* Ball boxes are near-square (median about 32×32 px, aspect ratio ≈ 1.0), consistent
  with the balls being roughly circular in the source frames.

The dataset's own `README.roboflow.txt` claims 1,451 images. The local export contains
1,445 annotated images; six are missing their annotation rows. The inspection tool
reports what is on disk rather than what the README claims.

## 3. Annotations the dataset does **not** contain

This was checked programmatically, not assumed:

| Needed annotation | Present in the supplied dataset? | How the application obtains it instead |
|---|---|---|
| Ball position | **yes** (`ball` boxes) | detector output |
| Collision markers | **yes** (`collision`, 785 boxes) | used for validation experiments only |
| **Pocket positions** | **NO** | automatic geometry estimate, then the user's manual markers **P1–P6** |
| **Table / playing-surface area** | **NO** | colour-independent table detection (`table_detector.py`) + manual corner calibration |
| **Cushion / boundary lines** | **NO** | derived from the calibrated table corners and the cushion inset |
| **Ball sub-classes (cue / solid / stripe / eight)** | **NO** | appearance classifier (`classify_ball()`) with manual correction in the UI |

Because the requested requirement is that **table and pocket boundaries must be
calibrated manually or detected automatically, never assumed from the dataset**, this
application does exactly that. The calibration profile (four corners, cushion lines,
six pocket markers) is stored locally and **a complete manual calibration always takes
priority over any automatic result**; automatic detection is refused outright when its
confidence is below 0.35.

To create real pocket and table annotations from your own footage, use:

```powershell
python .\Dataset\annotate_pockets.py
```

## 4. Leakage in the supplied split — the supplied numbers cannot be trusted

The supplied `train/`, `valid/` and `test/` folders are **not independent**. All
annotated frames come from only **three source videos**:

* `8-ball-pool-miniclip-game-playing-tactics-_mp4` (837 / 77 / 42 frames)
* `Screen-Recording-2024-07-07-at-2_13_48-AM_mov` (318 / 31 / 15 frames)
* `THE-WORST-8-BALL-POOL-BREAK-OF-ALL-TIME-i-bet-you-will-laugh-_mp4` (108 / 14 / 3 frames)

(each triple is train / valid / test).

**Every one of those three videos appears in all three splits.** No filename is
literally duplicated (0 shared filenames between any pair of splits), but consecutive
frames from the same video share the same table, the same lighting, the same felt
colour and nearly the same ball positions. Any accuracy measured on the supplied split
is therefore **optimistic and cannot support a performance claim**.

`check_leakage()` reports this explicitly (`leaky: true`, with a warning naming the
shared videos for each pair of splits), and the WPF application shows the same warning
in **Dataset and Model → Inspect dataset**.

### The fix: resplit grouped by source video

`resplit_by_video()` rebuilds the dataset so that **each source video appears in exactly
one split**. Because there are only three videos and YOLO needs a non-empty validation
split, one video is donated to validation. Verified output of a real run:

```
written {'train': 956, 'val': 125, 'test': 364}
```

one distinct video per split, no shared videos. Use it through:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\prepare_dataset.ps1
# or directly
python .\scripts\train_model.py --dataset-root "<root>" --out .\Dataset\yolo --convert-only
```

**Even this honest split evaluates on gameplay from three videos, not on your own
screen.** Treat model metrics as indicative only and use the Validation page for
measured accuracy on your own recordings.

## 5. Detection accuracy actually measured so far

No YOLO model has been trained in this repository's development environment (no
`ultralytics`/`torch` install was available), so the measured numbers below are from
the **classical OpenCV detector** (`VisionEngine/detection/ball_detector.py`) on the
synthetic table renderer shipped for testing (`VisionEngine/models/synthetic_table.py`).
These are **not** measurements on real 8 Ball Pool gameplay.

Executed results, 6 felt colours × 3 lighting levels (126 balls total):

| Measure | Result |
|---|---|
| Table found | 6/6 felt colours, confidence 0.95–0.98, aspect ratio 1.97–1.99, 6/6 pockets |
| Ball position correct (within 8 px) | **115 / 126 = 91.3 %** |
| Ball class correct (cue/solid/stripe/eight) | **117 / 126 = 92.9 %** |
| Per-ball centre error, green reference frame | 0.2 – 1.5 px |
| Residual errors | 9 cases of stripe misread as solid, low-chroma yellow at lighting 0.6 |

Known and documented weaknesses:

* The pocket centres were initially reported as 8-balls; a pocket-position rejection
  filter plus a radius-consistency filter (needs ≥3 candidates and the median radius,
  tolerance ≈0.3) removed this. **Balls sitting directly over a pocket are still the
  hardest case.**
* Class labels come from appearance, not from training data, because the dataset has
  no sub-class labels. Yellow stripes under dim light are the weakest case measured.

## 6. Trajectory validation — what the application will and will not tell you

`VisionEngine/validation/trajectory_validator.py` compares a prediction against
observed ball positions recorded from your own game window and reports **measured**
errors: mean trajectory error (table units and pixels), stopping-position error,
pocket prediction accuracy, collision counts predicted/observed/matched, and a list of
calibration hints.

It is deliberately conservative:

* With too few samples it returns `reliable = False`, `simulation_confidence = 0.0`
  and the verdict **"No accuracy claim can be made."**
* It never reports a perfect score from a synthetic observation as real accuracy; the
  WPF "Run self-check" button states in the UI that a synthetic check only proves the
  measurement code works.

**Therefore this application makes no claim of perfect trajectory accuracy and no claim
that its physics matches the original game.** Both statements require the user to run a
recording in the Validation page; until that evidence exists, the correct answer is
"not measured".

## 7. Licence and permitted use

* Dataset: Roboflow "8 ball detector" v2, **CC BY 4.0** — attribution required.
* The reference repository's C++ cheat code: **not used, not copied.** Its memory
  offsets, process reading, DLL injection and game hooks were explicitly excluded by
  design. This project re-implements only the physics mathematics and works solely
  from screen pixels.

## 8. Summary

| Question | Answer |
|---|---|
| Does the dataset contain ball annotations? | **Yes** — 25,301 `ball` boxes |
| Does it contain pocket annotations? | **No** — they must be calibrated manually (P1–P6) |
| Does it contain table/boundary annotations? | **No** — detected automatically or calibrated manually |
| Does it contain cue/solid/stripe/eight labels? | **No** — produced by an appearance classifier, correctable by hand |
| Is the supplied train/valid/test split usable for honest evaluation? | **No — it leaks all three source videos across all three splits** |
| Is a leakage-safe alternative provided? | **Yes** — `resplit_by_video()`, verified: 956 / 125 / 364 |
| Has real-game accuracy been measured? | **No.** Only synthetic-table measurements exist so far |
