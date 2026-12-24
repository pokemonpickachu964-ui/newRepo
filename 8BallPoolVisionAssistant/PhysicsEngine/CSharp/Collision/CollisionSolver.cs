using PoolVision.Physics.BallPhysics;
using PoolVision.Physics.Cushion;
using PoolVision.Physics.Geometry;

namespace PoolVision.Physics.Collision;

public enum CollisionKind { Ball, Cushion, Pocket }

/// <summary>A scheduled collision within the current simulation step.</summary>
public sealed class CollisionEvent
{
    public CollisionKind Kind { get; set; }
    public double T { get; set; }
    public int BallI { get; set; }
    public int? BallJ { get; set; }
    public CushionSegment? Cushion { get; set; }
    public Vec2 Normal { get; set; } = Vec2.Zero;
    public Vec2 Point { get; set; } = Vec2.Zero;
}

/// <summary>
/// Collision detection and resolution. Each method transcribes a specific
/// routine from the supplied reference source (src/Prediction.cpp); see
/// Documentation/PHYSICS_AUDIT.md for the per-item justification.
/// </summary>
public static class CollisionSolver
{
    /// <summary>
    /// Earliest t in [0, dt] at which two balls touch. CONFIRMED
    /// (sub_1BC1FEC, Prediction.cpp:235-263).
    /// </summary>
    public static double? BallBallToi(Ball a, Ball b, double dt)
    {
        double r = a.Radius + b.Radius;
        double dx = b.Position.X - a.Position.X;
        double dy = b.Position.Y - a.Position.Y;
        double dvx = b.Velocity.X - a.Velocity.X;
        double dvy = b.Velocity.Y - a.Velocity.Y;

        double v10 = 2.0 * (dx * dvx + dy * dvy);
        if (v10 >= 0.0) return null;                 // separating or stationary
        double v12 = dvx * dvx + dvy * dvy;
        if (v12 <= 0.0) return null;
        double c = dx * dx + dy * dy - r * r;
        double v13 = c * (v12 * 4.0);
        if (v10 * v10 < v13) return null;
        double disc = v10 * v10 - v13;
        if (disc < 0.0) return null;
        double t = (-v10 - Math.Sqrt(disc)) / (v12 * 2.0);
        if (t < 0.0 || (t - 1e-11 > dt)) return null;
        return t;
    }

    /// <summary>
    /// Earliest t in [0, dt] at which a ball hits a cushion. CONFIRMED structure
    /// (sub_1BC216C, Prediction.cpp:294-350).
    /// </summary>
    public static double? BallCushionToi(Ball ball, CushionSegment seg, double dt)
    {
        Vec2 n = seg.Normal;
        double vn = ball.Velocity.Dot(n);
        if (vn >= 0.0) return null;                  // not moving into the cushion
        if (ball.Velocity.LengthSq <= 0.0) return null;

        double clearance = Math.Abs(n.X) > 0.5
            ? (ball.Position.X - seg.Line) * (n.X > 0 ? 1.0 : -1.0)
            : (ball.Position.Y - seg.Line) * (n.Y > 0 ? 1.0 : -1.0);
        if (clearance < 0.0) return null;            // already beyond the wall

        double t = clearance / (-vn);
        if (t <= 0.0 || (t - 1e-11 > dt)) return null;

        double parallel = Math.Abs(n.X) > 0.5
            ? ball.Position.Y + ball.Velocity.Y * t
            : ball.Position.X + ball.Velocity.X * t;
        if (parallel < seg.ExtentMin || parallel > seg.ExtentMax) return null;
        if (seg.InGap(parallel)) return null;
        return t;
    }

    /// <summary>
    /// Equal-mass elastic ball-ball collision. CONFIRMED
    /// (handleBallBallCollision, Prediction.cpp:188-233): the normal components
    /// are exchanged and the tangential components preserved exactly.
    /// </summary>
    public static Vec2 ResolveBallBall(Ball a, Ball b, double restitution = PhysicsConstants.BallRestitutionDefault)
    {
        Vec2 d = a.Position - b.Position;
        double dist = d.Length;
        Vec2 n = dist < 1e-12 ? new Vec2(1.0, 0.0) : (d / dist).Normalized();

        double v15 = -(n.X * a.Velocity.X) - a.Velocity.Y * n.Y;   // -(vA . n)
        double v16 = b.Velocity.X * n.X + b.Velocity.Y * n.Y;     //  (vB . n)
        double v17 = -(n.X * v15);                                //  n.x * (vA . n)
        double v18 = -(n.Y * v15);
        double v19 = n.X * v16;                                   //  n.x * (vB . n)
        double v20 = n.Y * v16;

        Vec2 newA = new(v19 - (v17 - a.Velocity.X), v20 - (v18 - a.Velocity.Y));
        Vec2 newB = new(v17 - (v19 - b.Velocity.X), v18 - (v20 - b.Velocity.Y));

        if (Math.Abs(restitution - 1.0) > 1e-12)
        {
            // Non-reference calibration: scale the exchanged normal impulse.
            Vec2 com = (a.Velocity + b.Velocity) * 0.5;
            newA = com + (newA - com) * restitution;
            newB = com + (newB - com) * restitution;
        }
        a.Velocity = newA;
        b.Velocity = newB;

        // positional de-overlap keeps the fixed-step solver free of overlaps
        Vec2 rel = b.Position - a.Position;
        dist = rel.Length;
        double mind = a.Radius + b.Radius;
        if (dist < mind && dist > 1e-9)
        {
            double push = (mind - dist) / 2.0;
            Vec2 n2 = rel / dist;
            a.Position -= n2 * push;
            b.Position += n2 * push;
        }
        return n;
    }

    /// <summary>
    /// Cushion response. CONFIRMED literals, RECONSTRUCTED frame semantics
    /// (calcVelocityPostCollision, Prediction.cpp:55-105, with the angle from
    /// findFirstCollision:506-510 / calcAngle:878-881).
    /// </summary>
    public static void ResolveCushion(Ball ball, CushionSegment seg,
                                      double normalReflect = PhysicsConstants.CushionNormalReflect,
                                      double? angle = null)
    {
        double r = ball.Radius;
        double a = angle ?? seg.ReferenceAngle();

        double v4 = -Math.Cos(a);
        double v5 = -Math.Sin(a);
        double vx = ball.Velocity.X, vy = ball.Velocity.Y;

        double v10 = v4 * vx - v5 * vy;                 // tangential component
        double v12 = v5 * vx + v4 * vy;                 // normal component
        double v11 = v10 - ball.SpinZ * r;

        double v13 = Math.Abs(v11);
        double v14 = v13 / 2.5;
        double v15 = Math.Abs(v12);
        double v16 = PhysicsConstants.CushionNormalSpeedFactor * v15;   // 2.0*0.2*|vn|
        double v17 = v11 > 0.0 ? 1.0 : -1.0;
        if (v14 < v16) v16 = v14;
        double v22 = v17 * v16;

        double spx = ball.Spin.X, spy = ball.Spin.Y;
        double v25 = v5 * spy + v4 * spx;
        double v26 = v4 * spx - v5 * spy - v12 * PhysicsConstants.CushionSpinCouple1 / r;

        double v28 = v10 - v22 / 2.5;
        double v29 = -(v12 * normalReflect);            // 0.804 in the reference

        ball.Velocity = new Vec2(v5 * v29 + v4 * v28, v4 * v29 - v5 * v28);
        if (ball.Spin.LengthSq > 0.0 || Math.Abs(ball.SpinZ) > 0.0)
        {
            ball.Spin = new Vec2(v5 * v25 + v4 * v26, v4 * v25 - v5 * v26);
            ball.SpinZ = ball.SpinZ + PhysicsConstants.CushionSpinCouple2 * v22 / r;
        }
    }

    /// <summary>
    /// Friction and spin. CONFIRMED literals, RECONSTRUCTED semantics
    /// (calcVelocity, Prediction.cpp:124-185). Two phases: a sliding phase that
    /// uses the exact 196 / 0.00145772594752187 terms, then a rolling phase with
    /// deceleration 10.878, plus vertical-spin decay of 9.8*dt clamped at zero.
    /// </summary>
    public static void ApplyFriction(Ball ball, double dt, PhysicsParams p)
    {
        if (!ball.Active || ball.PocketState != PhysicsConstants.PocketStateOnTable) return;
        double r = ball.Radius;
        if (r <= 0.0) return;

        Vec2 spin = p.EnableSpin ? ball.Spin : Vec2.Zero;
        Vec2 tempV = ball.Velocity;
        Vec2 tempSpin = spin;
        double tempSpinZ = p.EnableSpin ? ball.SpinZ : 0.0;

        double v11 = tempSpin.X * r - tempV.Y;
        double v12 = -tempV.X - tempSpin.Y * r;
        double v14 = Math.Sqrt(v12 * v12 + v11 * v11);
        double v15 = v14 * p.SlipFrictionLinear;

        if (v15 > p.SlipTimeEpsilon && v14 > 0.0)
        {
            double v17 = v15 < dt ? v15 : dt;
            double v18 = p.SlipFrictionCoeff * v17 / v14;
            double v19 = v12 * v18;
            double v20 = v11 * v18;
            tempV = new Vec2(tempV.X + v19, tempV.Y + v20);
            if (p.EnableSpin)
                tempSpin = new Vec2(
                    tempSpin.X - PhysicsConstants.SpinVelCouple * v20 / r,
                    tempSpin.Y + PhysicsConstants.SpinVelCouple * v19 / r);
        }

        if (v15 < dt)
        {
            double v21 = (dt - v15) * p.RollingDeceleration;
            double speed = tempV.Length;
            if (speed > 1e-12)
            {
                double v23 = 1.0 - v21 / speed;
                if (v23 < 0.0) v23 = 0.0;
                double vxBefore = tempV.X;
                tempV = new Vec2(tempV.X * v23, tempV.Y * v23);
                if (p.EnableSpin)
                    tempSpin = new Vec2(tempV.Y / r, -(vxBefore * v23) / r);
            }
            else
            {
                tempV = Vec2.Zero;
                if (p.EnableSpin) tempSpin = Vec2.Zero;
            }
        }

        // vertical spin decays toward zero at 9.8*dt, never crossing zero
        double vz = p.VerticalSpinDecayRate * dt;
        if (tempSpinZ <= 0.0)
        {
            tempSpinZ += vz;
            if (tempSpinZ > 0.0) tempSpinZ = 0.0;
        }
        else
        {
            tempSpinZ -= vz;
            if (tempSpinZ < 0.0) tempSpinZ = 0.0;
        }

        ball.Velocity = tempV;
        if (p.EnableSpin) { ball.Spin = tempSpin; ball.SpinZ = tempSpinZ; }
    }
}
