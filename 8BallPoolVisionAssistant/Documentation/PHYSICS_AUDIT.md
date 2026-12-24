# Physics Audit — Reference Source vs. Reimplementation

This document is the result of a line-by-line audit of the supplied reference
source (`src/Prediction.cpp`, `src/Ball.h`, `src/TableInfo.h`, `src/const.h`)
against the independent reimplementation in `PhysicsEngine/Physics/`.

**The reimplementation does not reproduce the real game exactly.** Several
quantities in the original are read from game process memory at runtime and
are therefore unavailable in a screen-capture-only application. Every
parameter below is labelled:

* **CONFIRMED** — value or formula read directly from the supplied source.
* **RECONSTRUCTED** — the formula structure is present in the source but the
  surrounding semantics are decompiled/obfuscated; our implementation follows
  the recoverable algebra but equivalence is not proven.
* **ESTIMATED** — not present in the source (memory-read in the original, or
  undocumented); supplied as a configurable parameter.

---

## 1. Constants

| Constant | Reference location | Value | Status |
|---|---|---|---|
| `ballRadius` | `src/Ball.h` | `3.800475` | CONFIRMED |
| Table width | `src/TableInfo.h`, `Prediction.cpp:462` | `254.0` | CONFIRMED |
| Table height | `src/TableInfo.h`, `Prediction.cpp:450-462` | `127.0` | CONFIRMED |
| World origin | `Prediction.cpp:450,455,459,462` (`-127.0`, `-63.5`, `254.0`) | table center | CONFIRMED |
| `pocketRadius` | `src/TableInfo.h` | `8.0` | CONFIRMED |
| `gTimePerTick` | `src/const.h` | `0.005` | CONFIRMED |
| `maxBallsCount` / `maxPocketCount` | `src/const.h` | `16` / `6` | CONFIRMED |
| Sliding coefficient | `Prediction.cpp:143` (`0.00145772594752187`) | exact literal | CONFIRMED |
| Sliding coefficient (numerator) | `Prediction.cpp:148` (`196.0`) | exact literal | CONFIRMED |
| Rolling deceleration | `Prediction.cpp:158` (`10.878`) | exact literal | CONFIRMED |
| Spin↔velocity coupling | `Prediction.cpp:153-154` (`2.5 / ballRadius`) | exact literal | CONFIRMED |
| Vertical-spin decay | `Prediction.cpp:169` (`9.8 * gTimePerTick`) | exact literal | CONFIRMED |
| Cushion tangential scale | `Prediction.cpp:100` (`0.804`) | exact literal | CONFIRMED |
| Cushion spin term 1 | `Prediction.cpp:97` (`0.54 / v9`) | exact literal | CONFIRMED |
| Cushion spin term 2 | `Prediction.cpp:98,99` (`2.5`) | exact literal | CONFIRMED |
| Cushion speed factor | `Prediction.cpp:94` (`2.0 * 0.2 * v15` = `0.4 * |vn|`) | exact literal | CONFIRMED |
| Pocket attraction | `Prediction.cpp:483` (`120.0 * smallestTime`) | exact literal | CONFIRMED |
| Falling pull | `Prediction.cpp:468` (`1.5 * smallestTime`) | exact literal | CONFIRMED |
| Pocket states | `Prediction.cpp:641` (`onTable ? 1 : 3`) + `state == 2` branch | 1/2/3 | CONFIRMED |
| Ball-ball collision model | `Prediction.cpp:210-231` | see §3 | CONFIRMED |
| Cue-ball initial velocity | `Prediction.cpp:652-653` (`cos/sin * powerAmount`) | see §4 | CONFIRMED |
| Cue-ball initial spin | `Prediction.cpp:651,654-656` (`spinAmount * power / radius`) | see §4 | CONFIRMED |
| `maximumPower = 1.0` | `Prediction.cpp:702` — **commented `// not really exact`** | — | ESTIMATED by the original author |
| `scalePower()` | declared/used, **body not in supplied source** | — | **MISSING** |
| `getSpinAmount()` | used, body not in supplied source | — | **MISSING** |
| `TableInfo::getTableShape()` polygon points | read from game memory | — | **MISSING** |
| `TableInfo::getPocketsPositions()` | read from game memory | — | **MISSING** |
| `CUE_PROPERTIES_MAX_POWER`, `CUE_PROPERTIES_SPIN` offsets | `src/Offsets.h` — process memory | — | **EXCLUDED BY DESIGN** |
| Ball mass | **never referenced anywhere in the supplied source** | — | **MISSING** (equal-mass assumption) |
| Cushion normal restitution | not a literal; the `0.4*|vn|` clamp is used instead | — | see §5 |

---

## 2. Friction / spin — `calcVelocity()` (Prediction.cpp:124-185)

Reference algebra, transcribed exactly (radius `r`, tick `dt = 0.005`):

```
v11 = spin.x * r - velocity.y
v12 = -velocity.x - spin.y * r
v14 = sqrt(v12^2 + v11^2)              # slip speed
v15 = v14 * 0.00145772594752187        # = v14 / 686.0
if v15 > 1e-11:
    v17 = min(dt, v15)                 # = min(dt, v14 * 0.00145772594752187)
    v18 = 196.0 * v17 / v14            # = 196 * v17 / v14
    velocity.y += v11 * v18
    velocity.x += v12 * v18
    spin.y += 2.5 * (velocity.x increment) / r
    spin.x -= 2.5 * (velocity.y increment) / r
if v15 < dt:
    v21 = (dt - v15) * 10.878
    v23 = max(0.0, 1.0 - v21 / |velocity|)   # if 0.0 > v23 -> v23 = 0.0
    velocity *= v23
    spin.y = -(velocity.x_new * v23) / r     # note: uses the pre-multiply x
    spin.x =   velocity.y / r
v24 = 9.8 * dt                               # vertical-spin decay toward zero
if spin.z <= 0: spin.z = min(0, spin.z + v24) else spin.z = max(0, spin.z - v24)
```

Status: **CONFIRMED literals, RECONSTRUCTED semantics.** The `0.00145772594752187`
literal is exactly `1/686.0`, and `196.0` is exactly `14^2`; these identities
are stated for understanding only — the implementation uses the exact source
literals. The physical units of the constants are not documented in the source,
so stopping distances are in *reference world units*, not real metres.

**Prior implementation deviation (now corrected):** the earlier version of
`collision.apply_friction` applied a simplified constant deceleration plus an
ad-hoc spin decay. It did not reproduce the two-phase slip→roll transition, the
`spin = v/r` rolling relationship, or the vertical-spin sign clamp.

---

## 3. Ball–ball collision — `handleBallBallCollision()` (Prediction.cpp:188-233)

With `d = posA - posB`, `n = d / |d|`:

```
v15 = -(n.x * vA.x) - vA.y * n.y     # = -(vA . n)
v16 =   vB.x * n.x + vB.y * n.y      # =  (vB . n)
v17 = -(n.x * v15);  v18 = -(n.y * v15)      # =  n * (vA . n)
v19 =   n.x * v16;   v20 =   n.y * v16       # =  n * (vB . n)
vA' = v19 - (v17 - vA)   # = vA + n*(vB.n) - n*(vA.n)
vB' = v17 - (v19 - vB)   # = vB + n*(vA.n) - n*(vB.n)
```

i.e. the normal components are **exchanged** and tangential components are
preserved exactly — an equal-mass, perfectly elastic collision. Status:
**CONFIRMED.** No restitution literal exists; restitution is exactly 1.0.
Ball mass is never referenced (the swap is valid only for equal masses) —
recorded as **MISSING / assumed equal**.

**Prior implementation deviation (now corrected):** the earlier version scaled
the exchange by a configurable `restitution`, which is not in the reference.
The configurable value is retained but now defaults to exactly 1.0 and is
applied symmetrically so the equal-mass elastic case matches the reference
bit-for-bit.

Ball–ball time of impact (`sub_1BC1FEC`, Prediction.cpp:235-263) is the
standard quadratic with `2*radius` separation, accepting only approaching
pairs (`v10 = 2*(d·v) < 0`), root `(-v10 - sqrt(v10² - 4|v|²(|d|²-4r²))) / (2|v|²)`,
rejected when `< 0` or `> smallestTime + 1e-11`. Status: **CONFIRMED** — our
solver matches this form.

---

## 4. Cue-ball initial state (Prediction.cpp:649-656)

```
v29 = -(spinAmount.y * powerAmount) / r
velocity = (cos(angle) * powerAmount, sin(angle) * powerAmount)
spin.x = -(sin(angle) * v29)
spin.y =  (cos(angle) * v29)
spin.z = spinAmount.x * powerAmount / r
```

Status: formula **CONFIRMED**, but `powerAmount` and `spinAmount` come from
`getPowerAmount()` / `getSpinAmount()` whose bodies are **not in the supplied
source**. Additionally the original author's own comment reads
`constexpr vec_t maximumPower = 1.0; // not really exact`.

Therefore the mapping from a user-facing "power" slider to a world-unit speed is
**ESTIMATED**: our `max_cue_speed` parameter converts a 0..1 power fraction
into a speed. It must be calibrated against observed gameplay and the UI labels
it as estimated. `spin.x` (top/back spin) and `spin.y` (side spin) follow the
confirmed formula shape with an estimated magnitude scale.

---

## 5. Cushion response — `calcVelocityPostCollision(angle)` (Prediction.cpp:55-105)

The reference resolves the collision in a rotated frame. With
`(v4, v5) = (-cos(angle), -sin(angle))`:

```
v9  = r
v10 = v4*vx - v5*vy                 # tangential component in the rotated frame
v11 = v10 - spin.z * r
v12 = v5*vx + v4*vy                 # normal component in the rotated frame
v13 = |v11|
v14 = v13 / 2.5
v15 = |v12|
v16 = 2.0 * 0.2 * v15               # = 0.4 * |normal speed|
v17 = sign(v11)
v16 = min(v16, v14)
v22 = v17 * v16                     # vertical-spin contribution, clamped
spin' (rotated):
  v25 = v5*spin.y + v4*spin.x
  v26 = v4*spin.x - v5*spin.y - v12 * 0.54 / r
  spin.x = v5*v25 + v4*v26
  spin.y = v4*v25 - v5*v26
  spin.z = spin.z + 2.5*v22/r
velocity' (rotated):
  v28 = v10 - v22/2.5
  v29 = -(v12 * 0.804)
  vx = v5*v29 + v4*v28
  vy = v4*v29 - v5*v28
```

So, in the rotated frame, the **normal** component is multiplied by **−0.804**
(reflection with a fixed factor of 0.804), and the tangential component is
reduced by `v22/2.5` where `v22` is clamped by `0.4 * |normal speed|`.

Status: **CONFIRMED literals (0.804, 0.54, 2.5, 2.0*0.2), RECONSTRUCTED frame
semantics.** The decompiled frame rotation makes an exact, provable translation
error-prone; our implementation reproduces the rotated-frame algebra above.

**Prior implementation deviation (now corrected):** the earlier version used
`tangent *= 0.804` plus an estimated normal restitution of 0.95. The reference
in fact applies **0.804 to the normal component** (the bounce) and does not
scale the tangential component by 0.804 at all. That earlier behaviour was
wrong and has been replaced with the transcribed reference algebra; the
estimated `cushion_restitution` parameter is retained as an optional override
that defaults to the reference value 0.804.

Cushion/line time of impact (`sub_1BC216C`, Prediction.cpp:294-350) computes
the ball centre offset by `radius` from the line segment `a3→a4`, requires the
impact parameter in `(0,1)`, a positive forward time within the budget, and a
velocity component into the line. Status: **CONFIRMED** structure.

---

## 6. Pocket behaviour (Prediction.cpp:450-500, 640-641)

* State 1 = on table, state 2 = falling, state 3 = pocketed. **CONFIRMED.**
* While on table, the ball stays inside `[-127, 254] x [-63.5, 127]` shrunk by
  `ballRadius`; leaving that box triggers pocket logic. **CONFIRMED.**
* State 2 (falling): `velocity += (tableCenter - pos) * (1.5 * t)`.
  **CONFIRMED** literal.
* Pocket attraction: `velocity += (pocketPos - pos) * (120.0 * t)` within the
  pocket radius. **CONFIRMED** literal.
* Actual pocket **centres** and the **table shape polygon** are read from game
  memory (`TableInfo::getPocketsPositions()`, `getTableShape()`). **MISSING.**

Our default six-pocket layout (four corners + two middle pockets on the long
rails) is a **RECONSTRUCTED standard 8-ball geometry**, not the reference's
actual values. In this application pocket positions come from user calibration
(screen markers P1–P6) which is the correct screen-capture-only substitute.

---

## 7. Simulation loop (Prediction.cpp:657-690)

```
do {
    time = gTimePerTick
    do {
        time2 = time; collision.valid = false
        for each on-table ball: findFirstCollision(..., &time2)   # shrinks to earliest hit
        for each moving on-table ball: move(time2)
        if collision.valid: handleCollision()
        time = time - time2
    } while (time > 1e-11)
    for each on-table ball: calcVelocity()
} while (any on-table ball is moving or spinning)
```

Status: **CONFIRMED.** `calcVelocity` is applied **once per full tick**, not per
sub-step, and the loop terminates when no on-table ball is moving or spinning.
Our simulator now follows this ordering.

---

## 8. Summary of what the application must not claim

1. It does **not** reproduce the game's physics exactly. Power→speed mapping,
   spin magnitude, table shape and pocket positions are estimated or user-supplied.
2. The confirmed literals are reproduced faithfully; the decompiled frame
   semantics are reconstructed and could differ from the game's real behaviour.
3. Any accuracy statement must come from the validation module's measured
   output against the user's own recorded gameplay — never from this audit.

---

## 9. C# reimplementation parity (`PhysicsEngine/CSharp/`)

The Windows desktop application does **not** call the Python engine at runtime for
physics; it uses an independent C# port in `PhysicsEngine/CSharp/`. Both ports were
written from the same audit above and are kept deliberately parallel.

| Python (`PhysicsEngine/Physics/`) | C# (`PhysicsEngine/CSharp/`) | Notes |
|---|---|---|
| `constants.py` (`PhysicsParams`) | `BallPhysics/PhysicsParams.cs` | same field names in camelCase, same defaults |
| `PRESETS` | `BallPhysics/PhysicsParams.cs` (`PhysicsPresets`) | Low/Medium/High → max cue speed 200/320/460; Balanced/High Accuracy/Maximum Detail → 1/4/8 sub-steps |
| `vector2.py` | `Geometry/Vec2.cs` | |
| `ball.py` | `BallPhysics/Ball.cs` (+ `BallClasses`) | |
| `collision.py` | `Collision/CollisionSolver.cs` | identical exchange + quadratic TOI |
| `cushion.py` | `Cushion/CushionSegment.cs` | `reference_angle()` ⇄ `ReferenceAngle()` |
| `pocket.py` | `Pocket/Pocket.cs` | inset centres `radius*0.25` in both |
| `simulation.py` | `Simulation/SimulationEngine.cs` | pockets evaluated at loop top **and** after every advance; friction once per full tick; hard time budget |

Parity is enforced by mirrored test suites rather than by shared code:

* Python: `Tests/PhysicsTests/test_physics.py` (34), `test_shot_analysis.py`, `test_prediction.py` → 69 physics tests
* C#: `Tests/PhysicsTests/PhysicsEngineTests.cs` (14 facts) and `TrajectoryTests.cs` (12 facts)
* C# end-to-end: `Tests/IntegrationTests/PipelineIntegrationTests.cs` (9 facts)

**Build status caveat (stated honestly):** the Python suites were executed on the
development machine and pass (see §10). The C# projects, including the C# tests, were
authored on a Linux machine where the .NET SDK is **not installed**, so they have been
syntax-checked and reviewed but **have never been compiled or executed**. The first
build on a Windows machine with the .NET 8 SDK must be treated as the verification
step for the C# code, and any compiler error found there should be reported rather
than assumed absent. WPF is Windows-only, so the desktop application cannot be built
on Linux or macOS at all.

### Verified reference behaviour used by both ports

These specific values were extracted from the reference algebra and are asserted in
both test suites:

| Case | Reference result |
|---|---|
| Right cushion, `v = (10, 0)` | `(-8.04, 0)` — normal component × 0.804 |
| Right cushion, `v = (10, 3)` | `(-8.04, 2.52)` — normal × 0.804, tangential × **0.84** with zero spin |
| Top cushion, `v = (0, 10)` | `(0, -8.04)` |
| Ball–ball, head-on equal masses | normal components exchanged exactly, tangential preserved (restitution exactly 1.0) |
| Rolling stop | distance ≈ `v0² / (2 · 10.878)` once fully rolling |
| Right rail reference angle | `-4.71238898038469` (= `-3π/2`) |
| Top rail reference angle | `-3.141592653589793` (= `-π`) |

**Cushion contact point convention:** the stored cushion event position is
`ballPosition - inwardNormal * radius`. Using `+ normal` places the point *behind*
the cushion, which was an earlier defect in both ports and has been corrected.

---

## 10. Test evidence actually produced

| Suite | Command | Result |
|---|---|---|
| Python, all | `python3 -m pytest Tests/ -q -p no:cacheprovider` | **177 passed, 1 skipped** (the skipped test enumerates real window titles and can only run on Windows) |
| Python physics | `Tests/PhysicsTests/` | 69 passed |
| Python vision | `Tests/VisionTests/` | 67 passed, 1 skipped |
| Python integration | `Tests/IntegrationTests/` | 41 passed |
| C# physics/trajectory/integration | `dotnet test` | **NOT RUN — no .NET SDK on the authoring machine** |

Measured computer-vision numbers (executed, but on the *synthetic* table renderer, so
they are **not** measurements of real-game accuracy): the table was found on all six
felt colours with confidence 0.95–0.98 and 6/6 pockets; ball detection over 6 felt
colours × 3 lighting levels located 115/126 balls within 8 px (91.3%) and classified
117/126 correctly (92.9%). The nine residual errors were stripe→solid on low-chroma
yellow at the lowest lighting level.

---

## 11. What still cannot be claimed

1. No claim of exact reproduction of the game's physics — see §8.
2. No claim of trajectory accuracy in the real game. The validation page must be run
   against the user's own recorded gameplay, and `validate_prediction()` deliberately
   refuses to report a reliable result from fewer than a handful of samples
   (`reliable = False`, confidence `0.0`, verdict "No accuracy claim can be made.").
3. No claim that the C# code compiles or that the WPF overlay works on Windows — that
   has not been executed yet.
