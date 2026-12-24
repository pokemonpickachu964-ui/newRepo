using PoolVision.Physics.BallPhysics;
using PoolVision.Physics.Geometry;

namespace PoolVision.Physics.Pocket;

/// <summary>A pocket: centre and radius in table world units.</summary>
public sealed class PocketMarker
{
    public int Index { get; }
    public Vec2 Center { get; set; }
    public double Radius { get; set; }

    public PocketMarker(int index, Vec2 center, double radius = PhysicsConstants.PocketRadius)
    { Index = index; Center = center; Radius = radius; }
}

public static class PocketFactory
{
    /// <summary>
    /// Default six-pocket layout: four corners plus two middle pockets on the
    /// long rails. RECONSTRUCTED geometry - the reference reads the real pocket
    /// positions from game memory, which this application never does. In the
    /// running application the positions come from the user's screen
    /// calibration (markers P1-P6).
    /// </summary>
    public static List<PocketMarker> Standard(
        double tableWidth = PhysicsConstants.TableWidth,
        double tableHeight = PhysicsConstants.TableHeight,
        double radius = PhysicsConstants.PocketRadius,
        double ballRadius = PhysicsConstants.BallRadius)
    {
        double hw = tableWidth / 2.0 - ballRadius;
        double hh = tableHeight / 2.0 - ballRadius;
        double inset = radius * 0.25;
        return new List<PocketMarker>
        {
            new(0, new Vec2(-(hw - inset), -(hh - inset)), radius),  // bottom-left
            new(1, new Vec2(hw - inset, -(hh - inset)), radius),     // bottom-right
            new(2, new Vec2(-(hw - inset), hh - inset), radius),     // top-left
            new(3, new Vec2(hw - inset, hh - inset), radius),        // top-right
            new(4, new Vec2(0.0, -(hh - inset)), radius),            // bottom-middle
            new(5, new Vec2(0.0, hh - inset), radius),               // top-middle
        };
    }
}
