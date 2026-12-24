namespace PoolVision.Physics.BallPhysics;

/// <summary>
/// All tunable physics parameters. Defaults are the CONFIRMED reference literals
/// where one exists; everything else is ESTIMATED and must be calibrated by the
/// user against their own observed gameplay.
/// </summary>
public sealed class PhysicsParams
{
    public double BallRadius { get; set; } = PhysicsConstants.BallRadius;
    public double TableWidth { get; set; } = PhysicsConstants.TableWidth;
    public double TableHeight { get; set; } = PhysicsConstants.TableHeight;
    public double PocketRadius { get; set; } = PhysicsConstants.PocketRadius;
    public double Tick { get; set; } = PhysicsConstants.Tick;

    public double SlipFrictionCoeff { get; set; } = PhysicsConstants.SlipFrictionCoeff;
    public double SlipFrictionLinear { get; set; } = PhysicsConstants.SlipFrictionLinear;
    public double RollingDeceleration { get; set; } = PhysicsConstants.RollingDeceleration;
    public double SpinVelCouple { get; set; } = PhysicsConstants.SpinVelCouple;
    public double VerticalSpinDecayRate { get; set; } = PhysicsConstants.VerticalSpinDecayRate;
    public double SlipTimeEpsilon { get; set; } = PhysicsConstants.SlipTimeEpsilon;

    public double CushionNormalReflect { get; set; } = PhysicsConstants.CushionNormalReflect;
    public double CushionSpinCouple1 { get; set; } = PhysicsConstants.CushionSpinCouple1;
    public double CushionSpinCouple2 { get; set; } = PhysicsConstants.CushionSpinCouple2;
    public double CushionNormalSpeedFactor { get; set; } = PhysicsConstants.CushionNormalSpeedFactor;

    public double PocketAttractCoeff { get; set; } = PhysicsConstants.PocketAttractCoeff;
    public double PocketFallPullCoeff { get; set; } = PhysicsConstants.PocketFallPullCoeff;

    // ---- ESTIMATED ----
    /// <summary>Simulation's assumed initial cue speed at power fraction 1.0.
    /// This does NOT change the game's actual speed.</summary>
    public double MaxCueSpeed { get; set; } = PhysicsConstants.MaxCueSpeedDefault;
    public double MaxCueSpin { get; set; } = PhysicsConstants.MaxCueSpinDefault;

    public double BallRestitution { get; set; } = PhysicsConstants.BallRestitutionDefault;
    public bool UseCustomCushionReflect { get; set; } = false;
    public double CustomCushionReflect { get; set; } = PhysicsConstants.CushionNormalReflect;

    public int SubstepsPerTick { get; set; } = 1;
    public double MaxSimulationSeconds { get; set; } = 60.0;
    public double RestSpeedThreshold { get; set; } = 0.05;
    public double RestSpinThreshold { get; set; } = 0.05;
    public bool EnableSpin { get; set; } = true;

    public double EffectiveCushionReflect =>
        UseCustomCushionReflect ? CustomCushionReflect : CushionNormalReflect;

    public PhysicsParams Clone() => (PhysicsParams)MemberwiseClone();

    /// <summary>Parameters that are ESTIMATED rather than confirmed by the source.</summary>
    public IReadOnlyDictionary<string, object> EstimatedFields => new Dictionary<string, object>
    {
        ["max_cue_speed"] = MaxCueSpeed,
        ["max_cue_spin"] = MaxCueSpin,
        ["use_custom_cushion_reflect"] = UseCustomCushionReflect,
        ["custom_cushion_reflect"] = CustomCushionReflect,
        ["substeps_per_tick"] = SubstepsPerTick,
        ["rest_speed_threshold"] = RestSpeedThreshold,
    };
}

public static class PhysicsPresets
{
    public const string Low = "Low";
    public const string Medium = "Medium";
    public const string High = "High";
    public const string Balanced = "Balanced";
    public const string HighAccuracy = "High Accuracy";
    public const string MaximumDetail = "Maximum Detail";

    public static readonly IReadOnlyList<string> SpeedPresets = new[] { Low, Medium, High };
    public static readonly IReadOnlyList<string> QualityPresets = new[] { Balanced, HighAccuracy, MaximumDetail };

    /// <summary>Applies a named preset. Speed presets change the SIMULATION's
    /// assumed initial velocity only - never the game's real speed.</summary>
    public static void Apply(PhysicsParams p, string preset)
    {
        switch (preset)
        {
            case Low: p.MaxCueSpeed = 200.0; break;
            case Medium: p.MaxCueSpeed = 320.0; break;
            case High: p.MaxCueSpeed = 460.0; break;
            case Balanced: p.SubstepsPerTick = 1; break;
            case HighAccuracy: p.SubstepsPerTick = 4; break;
            case MaximumDetail: p.SubstepsPerTick = 8; break;
        }
    }
}
