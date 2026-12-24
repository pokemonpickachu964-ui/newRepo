namespace PoolVision.Physics.BallPhysics;

/// <summary>
/// Physics constants. Values marked CONFIRMED are exact literals read from the
/// supplied reference source (src/Prediction.cpp, src/Ball.h, src/TableInfo.h,
/// src/const.h). Values marked ESTIMATED are NOT available in the source (the
/// original reads them from game process memory, which this application never
/// does) and are therefore configurable and must be calibrated by the user.
/// See Documentation/PHYSICS_AUDIT.md.
/// </summary>
public static class PhysicsConstants
{
    // ---- CONFIRMED ----
    public const double BallRadius = 3.800475;        // src/Ball.h
    public const double TableWidth = 254.0;          // src/TableInfo.h
    public const double TableHeight = 127.0;         // src/TableInfo.h
    public const double PocketRadius = 8.0;          // src/TableInfo.h
    public const double Tick = 0.005;                // src/const.h gTimePerTick
    public const int MaxBalls = 16;                  // src/const.h
    public const int MaxPockets = 6;                 // src/const.h
    public const double TableMinX = -127.0;          // Prediction.cpp:450
    public const double TableMinY = -63.5;           // Prediction.cpp:459

    public const double SlipFrictionLinear = 0.00145772594752187; // Prediction.cpp:143
    public const double SlipFrictionCoeff = 196.0;                // Prediction.cpp:148
    public const double RollingDeceleration = 10.878;             // Prediction.cpp:158
    public const double SpinVelCouple = 2.5;                     // Prediction.cpp:153
    public const double VerticalSpinDecayRate = 9.8;             // Prediction.cpp:169
    public const double SlipTimeEpsilon = 1e-11;                 // Prediction.cpp:144

    public const double CushionNormalReflect = 0.804;            // Prediction.cpp:100
    public const double CushionSpinCouple1 = 0.54;               // Prediction.cpp:97
    public const double CushionSpinCouple2 = 2.5;                // Prediction.cpp:98,99
    public const double CushionNormalSpeedFactor = 0.4;          // Prediction.cpp:94 (2.0*0.2)

    public const double PocketAttractCoeff = 120.0;              // Prediction.cpp:483
    public const double PocketFallPullCoeff = 1.5;               // Prediction.cpp:468

    public const double LoopTimeEpsilon = 1e-11;                 // Prediction.cpp

    public const int PocketStateOnTable = 1;
    public const int PocketStateFalling = 2;
    public const int PocketStatePocketed = 3;

    public const double BallRestitutionDefault = 1.0;            // implied by the swap

    // ---- ESTIMATED (not in the supplied source) ----
    /// <summary>ESTIMATED world units per second at power fraction 1.0.
    /// The reference's own comment says "maximumPower = 1.0; // not really exact".</summary>
    public const double MaxCueSpeedDefault = 320.0;
    /// <summary>ESTIMATED scale applied to the user's spin selection.</summary>
    public const double MaxCueSpinDefault = 1.0;
}
