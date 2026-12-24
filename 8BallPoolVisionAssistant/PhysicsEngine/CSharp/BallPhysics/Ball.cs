using PoolVision.Physics.Geometry;

namespace PoolVision.Physics.BallPhysics;

public static class BallClasses
{
    public const string Cue = "cue";
    public const string Solid = "solid";
    public const string Stripe = "stripe";
    public const string Eight = "eight";
    public const string Unknown = "unknown";
}

/// <summary>
/// A physical ball: position, velocity and spin. Spin is (x, y) in the table
/// plane plus a vertical-axis component (z), as in the reference.
/// Derived from src/Ball.h fields only - no memory offsets are used.
/// </summary>
public sealed class Ball
{
    public int Id { get; set; }
    public Vec2 Position { get; set; }
    public Vec2 Velocity { get; set; } = Vec2.Zero;
    public Vec2 Spin { get; set; } = Vec2.Zero;
    public double SpinZ { get; set; } = 0.0;
    public double Radius { get; set; } = PhysicsConstants.BallRadius;
    public int PocketState { get; set; } = PhysicsConstants.PocketStateOnTable;
    public string BallClass { get; set; } = BallClasses.Unknown;
    public bool Active { get; set; } = true;

    public Ball(int id, Vec2 position) { Id = id; Position = position; }

    public Ball(int id, Vec2 position, Vec2 velocity, string ballClass = BallClasses.Unknown)
    {
        Id = id; Position = position; Velocity = velocity; BallClass = ballClass;
    }

    public bool IsMoving(double restSpeed, double restSpin) =>
        Velocity.Length > restSpeed || Spin.Length > restSpin || Math.Abs(SpinZ) > restSpin;

    public double Speed => Velocity.Length;

    public Ball Clone() => new(Id, Position, Velocity, BallClass)
    {
        Spin = Spin, SpinZ = SpinZ, Radius = Radius,
        PocketState = PocketState, Active = Active,
    };
}
