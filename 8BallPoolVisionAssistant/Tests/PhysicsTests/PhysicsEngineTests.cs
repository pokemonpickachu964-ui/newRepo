using PoolVision.Physics.BallPhysics;
using PoolVision.Physics.Collision;
using PoolVision.Physics.Cushion;
using PoolVision.Physics.Geometry;
using PoolVision.Physics.Pocket;
using PoolVision.Physics.Simulation;
using Xunit;

namespace PoolVision.Tests.PhysicsTests;

/// <summary>
/// Unit tests for the independent C# physics engine. These mirror the executed
/// Python reference tests in Tests/PhysicsTests/test_physics.py so both stacks
/// are held to the same numbers.
/// </summary>
public class PhysicsEngineTests
{
    private const double Tol = 1e-9;

    // ---- constants ----
    [Fact]
    public void ReferenceConstantsMatchSource()
    {
        Assert.Equal(3.800475, PhysicsConstants.BallRadius);
        Assert.Equal(254.0, PhysicsConstants.TableWidth);
        Assert.Equal(127.0, PhysicsConstants.TableHeight);
        Assert.Equal(8.0, PhysicsConstants.PocketRadius);
        Assert.Equal(0.005, PhysicsConstants.Tick);
        Assert.Equal(0.804, PhysicsConstants.CushionNormalReflect);
        Assert.Equal(0.00145772594752187, PhysicsConstants.SlipFrictionLinear);
        Assert.Equal(196.0, PhysicsConstants.SlipFrictionCoeff);
        Assert.Equal(10.878, PhysicsConstants.RollingDeceleration);
        Assert.Equal(9.8, PhysicsConstants.VerticalSpinDecayRate);
    }

    // ---- vectors ----
    [Fact]
    public void VectorOperations()
    {
        var a = new Vec2(3, 4);
        Assert.Equal(5.0, a.Length, 12);
        Assert.Equal(0.0, a.Normalized().Cross(new Vec2(1, 1).Normalized()), 12);
        Assert.Equal(new Vec2(0, 1), new Vec2(1, 0).Perpendicular());
        Assert.Equal(6.0, new Vec2(2, 0).Cross(new Vec2(0, 3)), 12);
    }

    // ---- ball-ball collision ----
    [Fact]
    public void BallBallHeadOnExchange()
    {
        var a = new Ball(0, new Vec2(-5, 0), new Vec2(10, 0));
        var b = new Ball(1, new Vec2(5, 0), Vec2.Zero);
        CollisionSolver.ResolveBallBall(a, b);
        Assert.Equal(0.0, a.Velocity.X, 9);
        Assert.Equal(10.0, b.Velocity.X, 9);
    }

    [Fact]
    public void BallBallMatchesReferenceFormula()
    {
        var pa = new Vec2(2, 1); var pb = new Vec2(5, 4);
        var va = new Vec2(3, -2); var vb = new Vec2(-1, 4);
        var a = new Ball(0, pa, va); var b = new Ball(1, pb, vb);
        CollisionSolver.ResolveBallBall(a, b);

        double v4 = pa.X - pb.X, v5 = pa.Y - pb.Y;
        double v10 = Math.Sqrt(v4 * v4 + v5 * v5);
        double v12 = 1.0 / v10;
        double v13 = v5 * v12, v14 = v4 * v12;
        double v15 = -(v14 * va.X) - va.Y * v13;
        double v16 = vb.X * v14 + vb.Y * v13;
        double v17 = -(v14 * v15), v18 = -(v13 * v15);
        double v19 = v14 * v16, v20 = v13 * v16;
        Assert.Equal(v19 - (v17 - va.X), a.Velocity.X, 12);
        Assert.Equal(v20 - (v18 - va.Y), a.Velocity.Y, 12);
        Assert.Equal(v17 - (v19 - vb.X), b.Velocity.X, 12);
        Assert.Equal(v18 - (v20 - vb.Y), b.Velocity.Y, 12);
    }

    [Fact]
    public void BallBallToiDetectedAndRejected()
    {
        var a = new Ball(0, new Vec2(0, 0), new Vec2(10, 0));
        var b = new Ball(1, new Vec2(20, 0), Vec2.Zero);
        double? t = CollisionSolver.BallBallToi(a, b, 100.0);
        Assert.NotNull(t);
        Assert.Equal((20 - 2 * PhysicsConstants.BallRadius) / 10.0, t!.Value, 9);

        var sep = new Ball(0, new Vec2(0, 0), new Vec2(-10, 0));
        Assert.Null(CollisionSolver.BallBallToi(sep, b, 1.0));
    }

    [Fact]
    public void BallBallDeOverlap()
    {
        var a = new Ball(0, Vec2.Zero, Vec2.Zero);
        var b = new Ball(1, new Vec2(PhysicsConstants.BallRadius * 0.5, 0), Vec2.Zero);
        CollisionSolver.ResolveBallBall(a, b);
        Assert.Equal(2 * PhysicsConstants.BallRadius, b.Position.DistanceTo(a.Position), 9);
    }

    // ---- cushion ----
    [Fact]
    public void CushionToi()
    {
        var segs = CushionFactory.Default();
        var right = segs[1];
        var ball = new Ball(0, Vec2.Zero, new Vec2(100, 0));
        double? t = CollisionSolver.BallCushionToi(ball, right, 100.0);
        Assert.NotNull(t);
        double bw = PhysicsConstants.TableWidth / 2 - PhysicsConstants.BallRadius;
        Assert.Equal(bw / 100.0, t!.Value, 9);

        var away = new Ball(0, Vec2.Zero, new Vec2(-100, 0));
        Assert.Null(CollisionSolver.BallCushionToi(away, right, 100.0));
    }

    [Fact]
    public void CushionNormalReflectUses0804()
    {
        var segs = CushionFactory.Default();
        var right = segs[1];
        var ball = new Ball(0, Vec2.Zero, new Vec2(10, 0));
        CollisionSolver.ResolveCushion(ball, right);
        Assert.Equal(-10 * 0.804, ball.Velocity.X, 9);
    }

    [Fact]
    public void CushionObliqueImpactMatchesReference()
    {
        var segs = CushionFactory.Default();
        var right = segs[1];
        var ball = new Ball(0, Vec2.Zero, new Vec2(10, 3));
        CollisionSolver.ResolveCushion(ball, right);
        Assert.Equal(-10 * 0.804, ball.Velocity.X, 9);   // normal component
        Assert.Equal(3 * 0.84, ball.Velocity.Y, 9);      // tangential x 0.84
    }

    [Fact]
    public void CushionCustomReflectOverride()
    {
        var segs = CushionFactory.Default();
        var ball = new Ball(0, Vec2.Zero, new Vec2(10, 0));
        CollisionSolver.ResolveCushion(ball, segs[1], 0.5);
        Assert.Equal(-5.0, ball.Velocity.X, 9);
    }

    // ---- friction ----
    [Fact]
    public void FrictionMatchesReferenceSlipPhase()
    {
        var p = new PhysicsParams();
        var ball = new Ball(0, Vec2.Zero, new Vec2(100, 0));
        double r = ball.Radius, dt = p.Tick;
        double vx = 100, vy = 0, spx = 0, spy = 0;
        double v11 = spx * r - vy, v12 = -vx - spy * r;
        double v14 = Math.Sqrt(v12 * v12 + v11 * v11);
        double v15 = v14 * 0.00145772594752187;
        if (v15 > 1e-11)
        {
            double v17 = Math.Min(dt, v15);
            double v18 = 196.0 * v17 / v14;
            double v19 = v12 * v18, v20 = v11 * v18;
            vx += v19; vy += v20;
            spy += 2.5 * v19 / r; spx -= 2.5 * v20 / r;
        }
        if (v15 < dt)
        {
            double v21 = (dt - v15) * 10.878;
            double sp = Math.Sqrt(vx * vx + vy * vy);
            double v23 = Math.Max(0.0, 1.0 - v21 / sp);
            double vxb = vx;
            vx *= v23; vy *= v23;
            spy = -(vxb * v23) / r; spx = vy / r;
        }
        CollisionSolver.ApplyFriction(ball, dt, p);
        Assert.Equal(vx, ball.Velocity.X, 9);
        Assert.Equal(vy, ball.Velocity.Y, 9);
        Assert.Equal(spx, ball.Spin.X, 9);
        Assert.Equal(spy, ball.Spin.Y, 9);
    }

    [Fact]
    public void VerticalSpinClampsAtZero()
    {
        var p = new PhysicsParams();
        var up = new Ball(0, Vec2.Zero, Vec2.Zero) { SpinZ = 0.01 };
        CollisionSolver.ApplyFriction(up, p.Tick, p);
        Assert.Equal(0.0, up.SpinZ, 12);
        var down = new Ball(0, Vec2.Zero, Vec2.Zero) { SpinZ = -0.01 };
        CollisionSolver.ApplyFriction(down, p.Tick, p);
        Assert.Equal(0.0, down.SpinZ, 12);
    }

    [Fact]
    public void FrictionStopsBallAndStoppingDistance()
    {
        var p = new PhysicsParams();
        var ball = new Ball(0, Vec2.Zero, new Vec2(20, 0));
        int steps = 0;
        while (ball.Velocity.Length > p.RestSpeedThreshold && steps < 200000)
        { CollisionSolver.ApplyFriction(ball, p.Tick, p); steps++; }
        Assert.True(ball.Velocity.Length <= p.RestSpeedThreshold);

        // pure rolling: distance = v0^2 / (2 * 10.878)
        double v0 = 60.0, r = PhysicsConstants.BallRadius;
        var roll = new Ball(0, Vec2.Zero, new Vec2(v0, 0)) { Spin = new Vec2(0, -v0 / r) };
        double x0 = roll.Position.X, t = 0.0;
        while (roll.Velocity.Length > p.RestSpeedThreshold && t < 60.0)
        {
            roll.Position += roll.Velocity * p.Tick;
            CollisionSolver.ApplyFriction(roll, p.Tick, p);
            t += p.Tick;
        }
        double analytic = v0 * v0 / (2.0 * PhysicsConstants.RollingDeceleration);
        Assert.Equal(analytic, roll.Position.X - x0, 1);
    }

    // ---- pocket ----
    [Fact]
    public void PocketCapture()
    {
        var p = new PhysicsParams();
        var pocket = new PocketMarker(0, new Vec2(0, 40), 9.0);
        var ball = new Ball(0, new Vec2(0, 36), Vec2.Zero);
        var res = SimulationEngine.Simulate(new[] { ball }, p, pockets: new List<PocketMarker> { pocket }, maxTime: 2.0);
        Assert.Equal(PhysicsConstants.PocketStatePocketed, res.FinalBalls[0].PocketState);
        Assert.Contains(res.Events, e => e.Kind == "pocket_enter");
        Assert.Contains(res.Events, e => e.Kind == "pocketed");
    }

    [Fact]
    public void BallFarFromPocketsNotPocketed()
    {
        var p = new PhysicsParams();
        var ball = new Ball(0, Vec2.Zero, Vec2.Zero);
        var res = SimulationEngine.Simulate(new[] { ball }, p);
        Assert.Equal(PhysicsConstants.PocketStateOnTable, res.FinalBalls[0].PocketState);
    }

    // ---- simulation ----
    [Fact]
    public void DirectShotTransfersMomentum()
    {
        var p = new PhysicsParams();
        var cue = new Ball(0, new Vec2(-30, 0), new Vec2(40, 0), BallClasses.Cue);
        var target = new Ball(1, new Vec2(0, 0), Vec2.Zero, BallClasses.Solid);
        var res = SimulationEngine.Simulate(new[] { cue, target }, p);
        Assert.True(res.Paths[1][^1].Position.X > 1.0);
        Assert.True(res.Paths[0][^1].Velocity.Length < 40.0);
        Assert.Equal(1, res.FirstHitBall);
    }

    [Fact]
    public void SequentialMultiBallChain()
    {
        var p = new PhysicsParams();
        var balls = new[]
        {
            new Ball(0, new Vec2(-90, 0), new Vec2(120, 0), BallClasses.Cue),
            new Ball(1, new Vec2(-50, 0), Vec2.Zero),
            new Ball(2, new Vec2(-10, 0), Vec2.Zero),
            new Ball(3, new Vec2(30, 0), Vec2.Zero),
        };
        var res = SimulationEngine.Simulate(balls, p);
        Assert.Equal(4, res.Paths.Count);
        var pairs = res.Events.Where(e => e.Kind == "ball")
                              .Select(e => (e.BallId, e.OtherId)).ToHashSet();
        Assert.True(pairs.Contains((1, 2)) || pairs.Contains((2, 1)));
        Assert.True(pairs.Contains((2, 3)) || pairs.Contains((3, 2)));
        Assert.True(res.Paths[3][^1].Position.X > 30.0);
    }

    [Fact]
    public void CushionBounceReversesNormalDirection()
    {
        var p = new PhysicsParams { MaxSimulationSeconds = 30.0 };
        var cue = new Ball(0, new Vec2(40, 30), new Vec2(200, 0), BallClasses.Cue);
        var res = SimulationEngine.Simulate(new[] { cue }, p);
        var bounces = res.Events.Where(e => e.Kind == "cushion").ToList();
        Assert.NotEmpty(bounces);
        double t0 = bounces[0].T;
        var at = res.Paths[0].Where(pt => Math.Abs(pt.T - t0) < 1e-9).ToList();
        Assert.True(at.Count >= 2);
        Assert.True(at[^1].Velocity.X < 0, "ball must reflect back into the table");
    }

    [Fact]
    public void SimulationTerminatesWithinBudget()
    {
        var p = new PhysicsParams { MaxSimulationSeconds = 1.0 };
        var res = SimulationEngine.Simulate(
            new[] { new Ball(0, new Vec2(-100, 0), new Vec2(50, 0)),
                    new Ball(1, new Vec2(50, 0), Vec2.Zero) }, p);
        Assert.True(res.TotalTime <= 1.0 + p.Tick);
    }

    [Fact]
    public void BallNeverEscapesTable()
    {
        var p = new PhysicsParams { MaxSimulationSeconds = 20.0 };
        double bw = PhysicsConstants.TableWidth / 2 - PhysicsConstants.BallRadius;
        double bh = PhysicsConstants.TableHeight / 2 - PhysicsConstants.BallRadius;
        foreach (var v in new[] { new Vec2(2000, 0), new Vec2(150, 70), new Vec2(-300, 260), new Vec2(90, -400) })
        {
            var cue = new Ball(0, new Vec2(-60, -25), v, BallClasses.Cue);
            var res = SimulationEngine.Simulate(new[] { cue }, p);
            foreach (var pt in res.Paths[0])
            {
                Assert.True(Math.Abs(pt.Position.X) <= bw + 1e-6, $"escaped x for {v}");
                Assert.True(Math.Abs(pt.Position.Y) <= bh + 1e-6, $"escaped y for {v}");
            }
        }
    }

    [Fact]
    public void NoOverlapAfterSimulation()
    {
        var p = new PhysicsParams();
        var res = SimulationEngine.Simulate(
            new[] { new Ball(0, new Vec2(-10, 0), new Vec2(30, 0)),
                    new Ball(1, new Vec2(10, 0), Vec2.Zero) }, p);
        var fb = res.FinalBalls.ToDictionary(b => b.Id);
        Assert.True(fb[0].Position.DistanceTo(fb[1].Position) >= 2 * PhysicsConstants.BallRadius - 1e-3);
    }
}
