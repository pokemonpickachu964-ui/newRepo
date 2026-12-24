# 8 Ball Pool Vision Assistant

A standalone **Windows desktop application** that overlays a transparent analysis
layer over your own pool game and predicts ball trajectories.

* **Stack:** C# / .NET 8 WPF transparent overlay + a local Python / OpenCV / PyTorch
  detection service, talking over newline-delimited JSON on stdin/stdout.
* **Input:** screen capture and image processing **only**.
* **No** Unity, **no** game modification, **no** memory offsets, **no** process memory
  reading, **no** DLL injection, **no** hooks, **no** code injection, **no** automated
  gameplay input, **no** cloud service and **no** paid API.

> **Scope.** This tool is for development, testing and analysis of **your own game or
> an authorised offline environment**. It deliberately contains no gameplay automation
> and nothing designed to gain an advantage in third-party online multiplayer games.
> The C++ project this repository was derived from does read game memory; that part was
> explicitly **not** copied — only its physics mathematics was studied and
> re-implemented independently. See `Documentation/PHYSICS_AUDIT.md`.

---

## What it does

| Area | What is implemented |
|---|---|
| Transparent overlay | Borderless, always-on-top, non-activating WPF window covering the screen, per-monitor DPI aware, click-through and lock toggles, opacity 10–100 %, hotkeys Ctrl+Shift+F9/F10/F11 |
| Screen capture | Entire screen, a chosen **monitor**, or a chosen **window by title** — pixels only, through Win32 GDI `BitBlt` (or `mss`), with multi-monitor enumeration |
| Table detection | Colour-independent detection using edges, geometry and CIE Lab felt uniformity — works on green, blue, red or any felt |
| Manual calibration | Four table corners, draggable boundary lines, six pocket markers **P1–P6** (move, resize, remove), cushion inset, table size, save/load named profiles |
| Priority rule | **A complete manual calibration always overrides automatic detection**; automatic results below confidence 0.35 are refused |
| Ball detection | Classical OpenCV detector by default, or a trained YOLO model when present; cue / solid / stripe / eight / unknown classified from **appearance**, not colour alone |
| Tracking | Motion-aware association, per-ball velocity, coasting through missed frames, cue-ball identification, low-confidence flagging |
| Manual correction | Click a ball to select it, set it as **cue** or **target**, reclassify, add a missing ball by clicking, remove a ball, hide its outline (**hiding the cue ball's outline never stops it being tracked**) |
| Shot wizard | 3 steps — target ball → pocket 1–6 → shot type (direct / bank / combination / trick / automatic) |
| Trajectory prediction | Full simulation of **every affected ball** past the first collision, with collision, cushion-bounce, pocket-entry, pocketed and stopping markers plus direction arrows |
| Physics menu | Initial speed presets Low/Medium/High + multiplier + custom value, **observed-speed estimation from real screen movement**, friction, cushion restitution, ball-ball restitution, spin on/off + magnitude, simulation quality Balanced/High accuracy/Maximum detail |
| Validation | Record your own gameplay and compare it with the prediction; reports **measured** errors and refuses to claim accuracy from insufficient data |
| Diagnostics | Live status dots for overlay, capture, vision service, table, cue ball, pockets and physics; full log with copy/clear |

### Honesty built into the UI

* The speed slider is labelled as changing the **simulation's assumed initial velocity**;
  it never claims to change the game's speed. Observed speed is measured separately
  from real screen movement.
* Every prediction is flagged as **using estimated parameters** (the original's
  power→speed mapping is not in the supplied source), and the UI says so.
* Physics parameters are labelled **CONFIRMED / RECONSTRUCTED / ESTIMATED** in the app
  and in `Documentation/PHYSICS_AUDIT.md`.
* **No claim of perfect trajectory accuracy and no claim that the physics matches the
  original game.** Both require measured evidence from the Validation page.

---

## Requirements

| Component | Needed for |
|---|---|
| **Windows 10/11** | the WPF overlay (WPF is Windows-only) |
| **.NET 8 SDK** | building and running the desktop application |
| **Python 3.10+** with `numpy`, `opencv-python` | the vision service (required) |
| `mss` (optional) | alternative capture backend |
| `torch` + `ultralytics` (optional) | training/running a YOLO model locally; without them the classical OpenCV detector is used and Diagnostics says so |

No internet connection, cloud account or paid API is required at any point.

## Quick start

```powershell
cd 8BallPoolVisionAssistant

# 1) install the local Python dependencies
powershell -ExecutionPolicy Bypass -File .\scripts\install_dependencies.ps1

# 2) build the solution (requires the .NET 8 SDK, Windows only)
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1

# 3) run the application
powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1

# 4) run every automated test suite
powershell -ExecutionPolicy Bypass -File .\scripts\run_tests.ps1
```

Then, inside the application:

1. **Live Overlay → Start overlay**, choose a capture source (entire screen, monitor,
   or window by title).
2. **Table Calibration → Detect table automatically**, or **Select four table corners**
   and **Place six pocket markers** by hand. Save the calibration profile.
3. **Ball Detection** — check the ball list, correct any misclassification, click the
   cue ball if it was not identified automatically.
4. **Shot Analysis** — walk through target → pocket → shot type, then **Calculate
   trajectory**.
5. **Validation** — record a shot in your own game window and read the measured errors.

## Repository layout

```
8BallPoolVisionAssistant/
├── 8BallPoolVisionAssistant.sln      Visual Studio solution (7 projects)
├── DesktopApp/                       WPF overlay application (C#, net8.0-windows)
│   ├── Overlay/                      transparent window, Win32 helpers, renderer
│   ├── Services/                     analysis loop, calibration model/store
│   ├── Settings/                     persisted local settings (JSON)
│   └── MainWindow*.cs                the nine application pages
├── VisionEngine/                     Python service (OpenCV / PyTorch)
│   ├── capture/                      Win32 GDI / mss capture, monitors, windows
│   ├── detection/                    table detector, ball detector/classifier
│   ├── tracking/                     multi-ball tracker and cue-ball selection
│   ├── calibration/                  screen↔table transform, profiles
│   ├── validation/                   measured prediction-vs-observed validation
│   ├── service/                      newline-JSON service used by the WPF app
│   └── VisionBridge/                 C# client for that service
├── PhysicsEngine/
│   ├── Physics/                      Python physics (reference-derived)
│   └── CSharp/                       independent C# port used by the desktop app
├── TrajectoryEngine/                 shot analysis + trajectory prediction (Python and C#)
├── Dataset/                          dataset inspection, conversion, pocket annotation
├── Tests/                            Python (pytest) and C# (xunit) test suites
├── scripts/                          PowerShell install/build/run/test/package/dataset/train
├── config/                           default configuration
└── Documentation/                    PHYSICS_AUDIT.md, DATASET_VALIDATION.md
```

## Automated tests

| Suite | Command | Status on the development machine |
|---|---|---|
| Python — physics, trajectory, vision, capture, integration | `python -m pytest Tests/ -q` | **177 passed, 1 skipped** |
| C# — physics, trajectory, integration | `dotnet test` | **not run — no .NET SDK was available on the machine where this code was written** |

The single skipped Python test enumerates real window titles and can only run on
Windows. The C# projects have been authored, reviewed and statically checked but have
**never been compiled**; the first `build.ps1` run on a Windows machine is the real
verification step for that code, and any compiler error should be reported rather than
assumed absent.

## Known limitations (stated plainly)

1. **The C#/WPF application has never been compiled or executed** — no .NET SDK and no
   Windows machine were available during development.
2. **The physics is not proven to match the game.** Confirmed literals from the supplied
   reference source are reproduced, but power→speed mapping, spin magnitude, the table
   shape polygon and the real pocket positions were read from game memory in the original
   and are therefore **estimated** here (the original author's own comment reads
   `maximumPower = 1.0; // not really exact`).
3. **Pocket and cushion geometry is reconstructed.** The original read real pocket
   positions from memory; here they come from the user's calibration, which is the
   correct screen-capture-only substitute but means predictions depend on calibration
   quality.
4. **The supplied dataset contains only `ball` and `collision` boxes** — no pocket,
   table, boundary or cue/solid/stripe/eight annotations — and **its train/valid/test
   split leaks all three source videos across all three splits**. See
   `Documentation/DATASET_VALIDATION.md`.
5. **Measured detection numbers come from a synthetic table renderer, not real
   gameplay** (115/126 ball positions, 117/126 classes over 6 felt colours × 3 lighting
   levels). Real-world accuracy is unmeasured until you record your own play.
6. **Ball-on/near-pocket detection and low-chroma stripes in dim light** are the weakest
   measured cases.
7. Window-title capture, per-monitor DPI behaviour and the global hotkeys are
   implemented but **untested on Windows**.
8. No gameplay automation is included, by design.

## Documentation

* `Documentation/PHYSICS_AUDIT.md` — line-by-line audit of the reference physics,
  CONFIRMED / RECONSTRUCTED / ESTIMATED classification, C#↔Python parity, test evidence.
* `Documentation/DATASET_VALIDATION.md` — measured dataset contents, leakage evidence,
  measured detection accuracy, validation rules.
* `Dataset/README_DATASET.md` — dataset tooling, licence, and what is missing from it.

## Licence note

The supplied dataset is Roboflow **"8 ball detector" v2** (CC BY 4.0) — attribution
required. The supplied reference C++ source was used **only** as a specification of the
physics mathematics; its memory-reading and injection architecture was not reproduced.
