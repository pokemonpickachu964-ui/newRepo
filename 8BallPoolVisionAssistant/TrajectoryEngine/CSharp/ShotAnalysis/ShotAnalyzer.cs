using PoolVision.Physics.BallPhysics;
using PoolVision.Physics.Geometry;
using PoolVision.Physics.Pocket;

namespace PoolVision.Trajectory.ShotAnalysis;

public static class ShotTypes
{
    public const string Direct = "direct";
    public const string Bank = "bank";
    public const string Combination = "combination";
    public const string Trick = "trick";
    public const string Automatic = "automatic";
}

/// <summary>A candidate shot: cue launch direction plus classification.</summary>
public sealed class AimCandidate
{
    public string ShotType { get; set; } = ShotTypes.Direct;
    public Vec2 CueDirection { get; set; } = Vec2.UnitX;
    public int? TargetId { get; set; }
    public int? PocketIndex { get; set; }
    public int? ViaBallId { get; set; }
    public int? BankRail { get; set; }
    public double Score { get; set; }
    public string Description { get; set; } = "";
}

/// <summary>
/// Aim-direction solvers for direct, bank, combination and trick shots.
/// Geometry is derived from first principles plus the extracted physics
/// constants; nothing here reads game memory.
/// </summary>
public static class ShotAnalyzer
{
    private static Vec2 Unit(Vec2 v) { double n = v.Length; return n < 1e-12 ? Vec2.Zero : v / n; }

    /// <summary>Ghost-ball aim for a direct pot of the target into the pocket.</summary>
    public static AimCandidate? Direct(Ball cue, Ball target, PocketMarker pocket)
    {
        Vec2 toPocket = Unit(pocket.Center - target.Position);
        Vec2 ghost = target.Position - toPocket * (2.0 * target.Radius);
        Vec2 aimVec = ghost - cue.Position;
        if (aimVec.Length < 1e-6) return null;
        return new AimCandidate
        {
            ShotType = ShotTypes.Direct,
            CueDirection = Unit(aimVec),
            TargetId = target.Id,
            PocketIndex = pocket.Index,
            Score = 1.0 / (1.0 + aimVec.Length * 0.01),
            Description = $"Direct: pocket {pocket.Index + 1} with ball {target.Id}",
        };
    }

    /// <summary>Single-rail bank candidates: reflect the pocket over each rail.</summary>
    public static List<AimCandidate> Bank(Ball cue, Ball target, PocketMarker pocket, PhysicsParams p)
    {
        double hw = p.TableWidth / 2.0 - p.BallRadius;
        double hh = p.TableHeight / 2.0 - p.BallRadius;
        var outp = new List<AimCandidate>();
        foreach (int rail in new[] { 0, 1, 2, 3 })
        {
            Vec2 mirrored;
            if (rail == 0) mirrored = new Vec2(2 * (-hw) - pocket.Center.X, pocket.Center.Y);
            else if (rail == 1) mirrored = new Vec2(2 * hw - pocket.Center.X, pocket.Center.Y);
            else if (rail == 2) mirrored = new Vec2(pocket.Center.X, 2 * (-hh) - pocket.Center.Y);
            else mirrored = new Vec2(pocket.Center.X, 2 * hh - pocket.Center.Y);

            Vec2 toMirrored = Unit(mirrored - target.Position);
            Vec2 ghost = target.Position - toMirrored * (2.0 * target.Radius);
            Vec2 aimVec = ghost - cue.Position;
            if (aimVec.Length < 1e-6) continue;
            outp.Add(new AimCandidate
            {
                ShotType = ShotTypes.Bank,
                CueDirection = Unit(aimVec),
                TargetId = target.Id,
                PocketIndex = pocket.Index,
                BankRail = rail,
                Score = 0.5 / (1.0 + aimVec.Length * 0.01),
                Description = $"Bank off rail {rail + 1}: pocket {pocket.Index + 1} with ball {target.Id}",
            });
        }
        return outp;
    }

    /// <summary>Cue hits ball A, ball A drives ball B into the pocket.</summary>
    public static List<AimCandidate> Combination(Ball cue, Ball ballA, Ball ballB, PocketMarker pocket)
    {
        var outp = new List<AimCandidate>();
        Vec2 toPocket = Unit(pocket.Center - ballB.Position);
        Vec2 ghostB = ballB.Position - toPocket * (2.0 * ballB.Radius);
        Vec2 aToGhostB = Unit(ghostB - ballA.Position);
        if (aToGhostB.LengthSq < 1e-18) return outp;
        Vec2 ghostA = ballA.Position - aToGhostB * (2.0 * ballA.Radius);
        Vec2 aimVec = ghostA - cue.Position;
        if (aimVec.Length < 1e-6) return outp;
        outp.Add(new AimCandidate
        {
            ShotType = ShotTypes.Combination,
            CueDirection = Unit(aimVec),
            TargetId = ballB.Id,
            PocketIndex = pocket.Index,
            ViaBallId = ballA.Id,
            Score = 0.4 / (1.0 + aimVec.Length * 0.01),
            Description = $"Combination: cue->{ballA.Id}->{ballB.Id}->pocket {pocket.Index + 1}",
        });
        return outp;
    }

    /// <summary>Cue ball is played off one rail first, then into the target.</summary>
    public static List<AimCandidate> Trick(Ball cue, Ball target, PocketMarker pocket, PhysicsParams p)
    {
        double hw = p.TableWidth / 2.0 - p.BallRadius;
        double hh = p.TableHeight / 2.0 - p.BallRadius;
        var outp = new List<AimCandidate>();
        Vec2 toPocket = Unit(pocket.Center - target.Position);
        Vec2 ghost = target.Position - toPocket * (2.0 * target.Radius);
        foreach (int rail in new[] { 0, 1, 2, 3 })
        {
            Vec2 refl;
            if (rail == 0) refl = new Vec2(2 * (-hw) - ghost.X, ghost.Y);
            else if (rail == 1) refl = new Vec2(2 * hw - ghost.X, ghost.Y);
            else if (rail == 2) refl = new Vec2(ghost.X, 2 * (-hh) - ghost.Y);
            else refl = new Vec2(ghost.X, 2 * hh - ghost.Y);
            Vec2 aimVec = refl - cue.Position;
            if (aimVec.Length < 1e-6) continue;
            outp.Add(new AimCandidate
            {
                ShotType = ShotTypes.Trick,
                CueDirection = Unit(aimVec),
                TargetId = target.Id,
                PocketIndex = pocket.Index,
                BankRail = rail,
                Score = 0.3 / (1.0 + aimVec.Length * 0.01),
                Description = $"Trick (kick off rail {rail + 1}): pocket {pocket.Index + 1} with ball {target.Id}",
            });
        }
        return outp;
    }

    public static List<AimCandidate> Automatic(Ball cue, IReadOnlyList<Ball> balls, Ball target,
                                               PocketMarker pocket, PhysicsParams p)
    {
        var outp = new List<AimCandidate>();
        var d = Direct(cue, target, pocket);
        if (d != null) outp.Add(d);
        outp.AddRange(Bank(cue, target, pocket, p));
        foreach (var b in balls)
        {
            if (b.Id == cue.Id || b.Id == target.Id || !b.Active) continue;
            outp.AddRange(Combination(cue, b, target, pocket));
        }
        outp.Sort((x, y) => y.Score.CompareTo(x.Score));
        return outp;
    }

    public static List<AimCandidate> BuildCandidates(string shotType, Ball cue,
        IReadOnlyList<Ball> balls, Ball? target, PocketMarker? pocket, PhysicsParams p)
    {
        if (cue == null) return new List<AimCandidate>();
        switch (shotType)
        {
            case ShotTypes.Automatic:
                if (target != null && pocket != null) return Automatic(cue, balls, target, pocket, p);
                return new List<AimCandidate>();
            case ShotTypes.Direct:
                if (target == null || pocket == null) return new List<AimCandidate>();
                var d = Direct(cue, target, pocket);
                return d == null ? new List<AimCandidate>() : new List<AimCandidate> { d };
            case ShotTypes.Bank:
                if (target == null || pocket == null) return new List<AimCandidate>();
                return Bank(cue, target, pocket, p);
            case ShotTypes.Combination:
                if (target == null || pocket == null) return new List<AimCandidate>();
                var res = new List<AimCandidate>();
                foreach (var b in balls)
                {
                    if (b.Id == cue.Id || b.Id == target.Id || !b.Active) continue;
                    res.AddRange(Combination(cue, b, target, pocket));
                }
                return res;
            case ShotTypes.Trick:
                if (target == null || pocket == null) return new List<AimCandidate>();
                return Trick(cue, target, pocket, p);
            default:
                return new List<AimCandidate>();
        }
    }

    /// <summary>
    /// Cue ball with initial velocity/spin for a shot. Follows the reference
    /// initialisation (Prediction.cpp:649-656). CONFIRMED formula shape, but the
    /// power -> world-speed magnitude is ESTIMATED because the reference's
    /// scalePower()/getSpinAmount() bodies are not in the supplied source.
    /// </summary>
    public static Ball MakeCueBall(Ball cue, Vec2 direction, double powerFraction,
                                   PhysicsParams p, Vec2? spin = null)
    {
        Ball c = cue.Clone();
        Vec2 d = Unit(direction);
        double power = Math.Clamp(powerFraction, 0.0, 1.0) * p.MaxCueSpeed;
        double r = p.BallRadius;
        c.Velocity = new Vec2(d.X * power, d.Y * power);

        double saX = 0.0, saY = 0.0;
        if (spin.HasValue && p.EnableSpin) { saX = spin.Value.X * p.MaxCueSpin; saY = spin.Value.Y * p.MaxCueSpin; }
        double v29 = -(saY * power) / r;
        c.Spin = new Vec2(-(d.Y * v29), d.X * v29);
        c.SpinZ = saX * power / r;
        return c;
    }
}
