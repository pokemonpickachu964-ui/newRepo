"""Physics constants and tunable parameters for the 8 Ball Pool Vision Assistant.

Every constant below is tagged in the accompanying table. Tags:

  CONFIRMED      - literal value read directly from the supplied reference
                   source (src/Prediction.cpp, src/Ball.h, src/TableInfo.h,
                   src/const.h). Reproduced exactly.
  RECONSTRUCTED  - the formula structure exists in the source but the code is
                   decompiled/obfuscated; we reproduce the recoverable algebra
                   but equivalence with the real game is NOT proven.
  ESTIMATED      - not present in the supplied source (the original reads it
                   from game process memory, or it is undocumented). Exposed as
                   a configurable parameter that the user must calibrate.

See Documentation/PHYSICS_AUDIT.md for the line-by-line justification. This
application does NOT claim to reproduce the game's physics exactly.
"""

from __future__ import annotations
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# CONFIRMED constants (exact literals from the supplied reference source)
# ---------------------------------------------------------------------------
BALL_RADIUS = 3.800475           # src/Ball.h                                   CONFIRMED
TABLE_WIDTH = 254.0             # src/TableInfo.h + Prediction.cpp:462         CONFIRMED
TABLE_HEIGHT = 127.0            # src/TableInfo.h + Prediction.cpp:450-462     CONFIRMED
POCKET_RADIUS = 8.0             # src/TableInfo.h                              CONFIRMED

TICK = 0.005                    # src/const.h gTimePerTick                     CONFIRMED
MAX_BALLS = 16                  # src/const.h maxBallsCount                    CONFIRMED
MAX_POCKETS = 6                 # src/const.h maxPocketCount                   CONFIRMED

# World origin sits at the table centre; the reference hardcodes -127.0 (x min),
# -63.5 (y min) and 254.0 (x extent) in Prediction.cpp findFirstCollision.  CONFIRMED
TABLE_MIN_X = -127.0
TABLE_MIN_Y = -63.5

# --- friction / sliding (Prediction.cpp calcVelocity) -----------------------
SLIP_FRICTION_LINEAR = 0.00145772594752187   # Prediction.cpp:143   CONFIRMED literal
SLIP_FRICTION_COEFF = 196.0                  # Prediction.cpp:148   CONFIRMED literal
ROLLING_DECELERATION = 10.878                # Prediction.cpp:158   CONFIRMED literal
SPIN_VEL_COUPLE = 2.5                        # Prediction.cpp:153   CONFIRMED literal
VERTICAL_SPIN_DECAY_RATE = 9.8               # Prediction.cpp:169   CONFIRMED literal
SLIP_TIME_EPSILON = 1e-11                    # Prediction.cpp:144   CONFIRMED literal

# --- cushion response (Prediction.cpp calcVelocityPostCollision) ------------
# NOTE: 0.804 is applied to the NORMAL component (the bounce) in the reference,
# not to the tangential component. See PHYSICS_AUDIT.md section 5.
CUSHION_NORMAL_REFLECT = 0.804               # Prediction.cpp:100   CONFIRMED literal
CUSHION_SPIN_COUPLE_1 = 0.54                 # Prediction.cpp:97    CONFIRMED literal
CUSHION_SPIN_COUPLE_2 = 2.5                  # Prediction.cpp:98,99 CONFIRMED literal
CUSHION_NORMAL_SPEED_FACTOR = 0.4            # Prediction.cpp:94 (2.0*0.2) CONFIRMED literal

# --- pocket behaviour (Prediction.cpp findFirstCollision) -------------------
POCKET_ATTRACT_COEFF = 120.0                 # Prediction.cpp:483   CONFIRMED literal
POCKET_FALL_PULL_COEFF = 1.5                 # Prediction.cpp:468   CONFIRMED literal
POCKET_STATE_ON_TABLE = 1                    # Prediction.cpp:641   CONFIRMED
POCKET_STATE_FALLING = 2                     # Prediction.cpp      CONFIRMED
POCKET_STATE_POCKETED = 3                    # Prediction.cpp:641   CONFIRMED

# --- ball-ball collision (Prediction.cpp handleBallBallCollision) -----------
# Normal components are exchanged exactly -> equal mass, perfectly elastic.
BALL_RESTITUTION_DEFAULT = 1.0               # CONFIRMED (implied by the swap)

# --- simulation loop (Prediction.cpp:657-690) -------------------------------
LOOP_TIME_EPSILON = 1e-11                    # CONFIRMED literal


# ---------------------------------------------------------------------------
# ESTIMATED / MISSING quantities (NOT available in the supplied source)
# ---------------------------------------------------------------------------
# The reference reads the following from game process memory, which this
# application never does. They are therefore configurable and must be labelled
# as estimated wherever they influence a displayed prediction.
MAX_CUE_SPEED_DEFAULT = 320.0   # ESTIMATED  world units/s for power fraction 1.0
MAX_CUE_SPIN_DEFAULT = 1.0      # ESTIMATED  magnitude of spinAmount components


@dataclass
class PhysicsParams:
    """All tunable physics parameters.

    Defaults are the CONFIRMED reference literals where one exists; everything
    else is ESTIMATED and must be calibrated by the user against their own
    observed gameplay.
    """

    # --- confirmed-but-exposed (editable for calibration experiments) ---
    ball_radius: float = BALL_RADIUS
    table_width: float = TABLE_WIDTH
    table_height: float = TABLE_HEIGHT
    pocket_radius: float = POCKET_RADIUS
    tick: float = TICK

    slip_friction_coeff: float = SLIP_FRICTION_COEFF
    slip_friction_linear: float = SLIP_FRICTION_LINEAR
    rolling_deceleration: float = ROLLING_DECELERATION
    spin_vel_couple: float = SPIN_VEL_COUPLE
    vertical_spin_decay_rate: float = VERTICAL_SPIN_DECAY_RATE
    slip_time_epsilon: float = SLIP_TIME_EPSILON

    cushion_normal_reflect: float = CUSHION_NORMAL_REFLECT
    cushion_spin_couple_1: float = CUSHION_SPIN_COUPLE_1
    cushion_spin_couple_2: float = CUSHION_SPIN_COUPLE_2
    cushion_normal_speed_factor: float = CUSHION_NORMAL_SPEED_FACTOR

    pocket_attract_coeff: float = POCKET_ATTRACT_COEFF
    pocket_fall_pull_coeff: float = POCKET_FALL_PULL_COEFF

    # --- ESTIMATED: cue power/spin mapping (reference reads these from memory) ---
    # speed = max_cue_speed * power_fraction, power_fraction in [0, 1].
    # The reference's own comment says "maximumPower = 1.0; // not really exact".
    max_cue_speed: float = MAX_CUE_SPEED_DEFAULT
    # spinAmount components are expressed in the game's own units, which are
    # unknown; we expose a scale applied to the user's spin selection in [0, 1].
    max_cue_spin: float = MAX_CUE_SPIN_DEFAULT

    # --- restitution (reference is exactly 1.0; exposed for calibration) ---
    ball_restitution: float = BALL_RESTITUTION_DEFAULT
    # Optional override for the cushion normal reflection. The reference value
    # is 0.804; setting another value is an explicit user calibration choice.
    use_custom_cushion_reflect: bool = False
    custom_cushion_reflect: float = CUSHION_NORMAL_REFLECT

    # --- simulation quality ---
    substeps_per_tick: int = 1          # extra accuracy sub-steps (not in reference)
    max_simulation_seconds: float = 60.0
    rest_speed_threshold: float = 0.05  # below this a ball counts as stopped
    rest_spin_threshold: float = 0.05
    enable_spin: bool = True            # reference always simulates spin

    def clone(self) -> "PhysicsParams":
        return PhysicsParams(**vars(self))

    def to_dict(self) -> dict:
        return vars(self).copy()

    @staticmethod
    def from_dict(d: dict) -> "PhysicsParams":
        p = PhysicsParams()
        for k, v in d.items():
            if hasattr(p, k):
                setattr(p, k, v)
        return p

    def effective_cushion_reflect(self) -> float:
        return self.custom_cushion_reflect if self.use_custom_cushion_reflect else self.cushion_normal_reflect

    def estimated_fields(self) -> dict:
        """Parameters that are ESTIMATED (not confirmed by the reference)."""
        return {
            "max_cue_speed": self.max_cue_speed,
            "max_cue_spin": self.max_cue_spin,
            "use_custom_cushion_reflect": self.use_custom_cushion_reflect,
            "custom_cushion_reflect": self.custom_cushion_reflect,
            "substeps_per_tick": self.substeps_per_tick,
            "rest_speed_threshold": self.rest_speed_threshold,
        }


# Simulation-quality presets for the physics calibration menu.
PRESET_LOW = "Low"
PRESET_MEDIUM = "Medium"
PRESET_HIGH = "High"
PRESET_BALANCED = "Balanced"
PRESET_MAX_ACCURACY = "High Accuracy"
PRESET_MAX_DETAIL = "Maximum Detail"

PRESETS: dict = {
    PRESET_LOW: {"max_cue_speed": 200.0, "substeps_per_tick": 1},
    PRESET_MEDIUM: {"max_cue_speed": 320.0, "substeps_per_tick": 1},
    PRESET_HIGH: {"max_cue_speed": 460.0, "substeps_per_tick": 1},
    PRESET_BALANCED: {"substeps_per_tick": 1},
    PRESET_MAX_ACCURACY: {"substeps_per_tick": 4},
    PRESET_MAX_DETAIL: {"substeps_per_tick": 8},
}
