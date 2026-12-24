# Dataset folder

Tools for inspecting, converting and extending the supplied ball-detection dataset.
Everything here runs **locally** — no cloud service and no paid API.

## What the supplied dataset really contains

The dataset shipped with this repository (the `train/`, `valid/` and `test/` folders
one level up) was inspected file by file. It contains:

* **1,445 annotated images** — train 1,263 / valid 122 / test 60
* **26,086 boxes** — `ball` 25,301 and `collision` 785, and **nothing else**
* three source videos, each of which appears in **all three supplied splits**
  (the supplied split therefore leaks and cannot be used for honest evaluation)
* **no pocket annotations, no table annotations, no boundary annotations, and no
  cue/solid/stripe/eight sub-class labels**

Full measured detail, including the leakage evidence, is in
`../Documentation/DATASET_VALIDATION.md`.

This is why the application does **not** take the table, the cushions or the six
pockets from the dataset: pockets P1–P6 and the table corners are detected
automatically from the screen and/or placed by the user by hand, and a manual
calibration always wins.

## Tools

| File | Purpose |
|---|---|
| `prepare_dataset.py` | Inspect the supplied dataset (image/box/class counts, source videos, leakage report) and convert CSV annotations to YOLO format. |
| `annotate_pockets.py` | Interactive OpenCV tool for adding the **missing** pocket and table annotations to your own frames, plus an `AnnotationStore` for reading/writing them. |

### Inspect and check for leakage

```powershell
python .\Dataset\prepare_dataset.py "<folder containing train/valid/test>"
```

Prints JSON with totals, classes present, per-split counts, whether pocket/table/
boundary/sub-class annotations exist, and a `leakage` object with `leaky: true|false`
and human-readable warnings. The WPF application calls exactly this command in
**Dataset and Model → Inspect dataset**.

### Convert to YOLO format with a leakage-safe split

```powershell
python ..\scripts\train_model.py --dataset-root "<dataset folder>" --out .\yolo --convert-only
```

`resplit_by_video()` groups frames by their source video so no video appears in more
than one split. A verified run produced `{'train': 956, 'val': 125, 'test': 364}` with
one distinct video per split. `--dry-run` inspects and explains the plan but writes
nothing.

### Add the annotations the dataset lacks

```powershell
python .\Dataset\annotate_pockets.py
```

Opens an OpenCV window: mark the four table corners and the six pockets P1–P6 on your
own captured frames. These annotations are what a future pocket/table detector would
be trained on; until then the application uses manual calibration.

## Licence and attribution

The supplied dataset is Roboflow **"8 ball detector" v2**
(<https://universe.roboflow.com/8ball/8-ball-detector-jcbfd>), licensed **CC BY 4.0**.
Attribution is required when it is redistributed or used in published results.

## Rules this project follows

1. The dataset's contents are reported as measured, never as claimed in a README.
2. Evaluation numbers from the supplied split are never presented as honest accuracy,
   because the split leaks source videos across train/valid/test.
3. Table and pocket geometry is **never** assumed from the dataset — it comes from the
   user's calibration or from automatic screen detection.
