using PoolVision.Physics.BallPhysics;
using PoolVision.Physics.Geometry;

namespace PoolVision.Physics.Cushion;

public enum Rail { Left = 0, Right = 1, Bottom = 2, Top = 3 }

/// <summary>
/// One rectangular rail: an axis-aligned wall with an inward normal.
///
/// The reference detects cushion collisions against a table SHAPE POLYGON read
/// from game memory (TableInfo::getTableShape()), which a screen-capture-only
/// application must never do. This rectangle is the screen-capture-only
/// substitute: CONFIRMED dimensions, RECONSTRUCTED shape. Real pocket positions
/// come from the user's screen calibration (markers P1-P6).
/// </summary>
public sealed class CushionSegment
{
    public Rail Rail { get; }
    /// <summary>Signed coordinate of the wall on its own axis.</summary>
    public double Line { get; }
    public double ExtentMin { get; }
    public double ExtentMax { get; }
    /// <summary>Inward normal (unit), pointing into the playing area.</summary>
    public Vec2 Normal { get; }
    /// <summary>Pocket mouths: parallel-axis ranges where the cushion is open.</summary>
    public List<(double Lo, double Hi)> Gaps { get; } = new();

    public CushionSegment(Rail rail, double line, double extentMin, double extentMax, Vec2 normal)
    {
        Rail = rail; Line = line; ExtentMin = extentMin; ExtentMax = extentMax; Normal = normal;
    }

    public bool InGap(double parallel)
    {
        foreach (var (lo, hi) in Gaps)
            if (parallel >= lo && parallel <= hi) return true;
        return false;
    }

    /// <summary>
    /// Collision angle exactly as the reference derives it
    /// (findFirstCollision:506-510 with calcAngle:878-881):
    ///     angle = -calcAngle(nextPoint - point), calcAngle(d) = atan2(d.y,d.x)+PI.
    /// </summary>
    public double ReferenceAngle()
    {
        double dx, dy;
        if (Math.Abs(Normal.X) > 0.5) { dx = 0.0; dy = 1.0; }   // vertical rail
        else { dx = 1.0; dy = 0.0; }                            // horizontal rail
        return -(Math.Atan2(dy, dx) + Math.PI);
    }
}

public static class CushionFactory
{
    /// <summary>Builds four rails for a rectangle centred on the origin.</summary>
    public static List<CushionSegment> Rectangular(
        double halfWidth, double halfHeight, double ballRadius,
        IEnumerable<(Rail Rail, double Lo, double Hi)>? pocketGaps = null)
    {
        double bw = Math.Max(0.0, halfWidth - ballRadius);
        double bh = Math.Max(0.0, halfHeight - ballRadius);
        var segs = new List<CushionSegment>
        {
            new(Rail.Left,   -bw, -bh, bh, new Vec2(1.0, 0.0)),
            new(Rail.Right,   bw, -bh, bh, new Vec2(-1.0, 0.0)),
            new(Rail.Bottom, -bh, -bw, bw, new Vec2(0.0, 1.0)),
            new(Rail.Top,     bh, -bw, bw, new Vec2(0.0, -1.0)),
        };
        if (pocketGaps != null)
            foreach (var (rail, lo, hi) in pocketGaps)
                segs[(int)rail].Gaps.Add((lo, hi));
        return segs;
    }

    /// <summary>
    /// Rectangle cushion with six pocket mouths (four corners plus two long-rail
    /// middles). RECONSTRUCTED standard 8-ball geometry, consistent with the
    /// pocket layout in PocketFactory.Standard.
    /// </summary>
    public static List<CushionSegment> Default(
        double tableWidth = PhysicsConstants.TableWidth,
        double tableHeight = PhysicsConstants.TableHeight,
        double ballRadius = PhysicsConstants.BallRadius,
        double pocketRadius = PhysicsConstants.PocketRadius)
    {
        double hw = tableWidth / 2.0, hh = tableHeight / 2.0;
        double bw = Math.Max(0.0, hw - ballRadius);
        double bh = Math.Max(0.0, hh - ballRadius);
        double cornerHalf = Math.Max(ballRadius, pocketRadius * 0.75);
        double midHalf = Math.Max(ballRadius, pocketRadius * 0.9);

        var gaps = new List<(Rail, double, double)>
        {
            (Rail.Left,  -bh, -bh + cornerHalf),
            (Rail.Left,   bh - cornerHalf, bh),
            (Rail.Right, -bh, -bh + cornerHalf),
            (Rail.Right,  bh - cornerHalf, bh),
            (Rail.Bottom, -bw, -bw + cornerHalf),
            (Rail.Bottom,  bw - cornerHalf, bw),
            (Rail.Bottom, -midHalf, midHalf),
            (Rail.Top, -bw, -bw + cornerHalf),
            (Rail.Top,  bw - cornerHalf, bw),
            (Rail.Top, -midHalf, midHalf),
        };
        return Rectangular(hw, hh, ballRadius, gaps);
    }
}
