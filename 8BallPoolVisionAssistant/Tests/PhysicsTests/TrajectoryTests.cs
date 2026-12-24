using PoolVision.Physics.BallPhysics;
using PoolVision.Physics.Geometry;
using PoolVision.Physics.Pocket;
using PoolVision.Trajectory.Prediction;
using PoolVision.Trajectory.ShotAnalysis;
using Xunit;

namespace PoolVision.Tests.PhysicsTests;

/// <summary>Shot analysis and complete trajectory prediction tests (C#).</summary>
public class TrajectoryTests
{
    private static readonly PhysicsParams P = new();

    private static List<Ball> Simple() => new()
    {
        new Ball(0, new Vec2(-60, 0), Vec2.Zero, BallClasses.Cue),
        new Ball(1, new Vec2(0, 0), Vec2.Zero, BallClasses.Solid),
    };

    [Fact]
    public void DirectAimPointsAtGhostBall()
    {
        var cue = new Ball(0, new Vec2(-60, 0), Vec2.Zero, BallClasses.Cue);
        var target = new Ball(1, new Vec2(0, 0), Vec2.Zero);
        var pocket = new PocketMarker(0, new Vec2(60, 0), 8.0);
        var c = ShotAnalyzer.Direct(cue, target, pocket);
        Assert.NotNull(c);
        Assert.Equal(1.0, c!.CueDirection.X, 9);
        Assert.Equal(0.0, c.CueDirection.Y, 9);
    }

    [Fact]
    public void BankAimsCoverFourRails()
    {
        var cue = new Ball(0, new Vec2(-60, 0), Vec2.Zero, BallClasses.Cue);
        var target = new Ball(1, new Vec2(0, 0), Vec2.Zero);
        var pocket = new PocketMarker(1, new Vec2(120, -55), 8.0);
        var aims = ShotAnalyzer.Bank(cue, target, pocket, P);
        Assert.Equal(4, aims.Count);
        Assert.Equal(new[] { 0, 1, 2, 3 }, aims.Select(a => a.BankRail!.Value).OrderBy(x => x).ToArray());
    }

    [Fact]
    public void CombinationConnectsThreeBalls()
    {
        var cue = new Ball(0, new Vec2(-70, 0), Vec2.Zero, BallClasses.Cue);
        var a = new Ball(1, new Vec2(-30, 0), Vec2.Zero);
        var b = new Ball(2, new Vec2(20, 0), Vec2.Zero);
        var pocket = new PocketMarker(0, new Vec2(70, 0), 9.0);
        var aims = ShotAnalyzer.Combination(cue, a, b, pocket);
        Assert.Single(aims);
        Assert.Equal(1, aims[0].ViaBallId);
        Assert.Equal(2, aims[0].TargetId);
    }

    [Fact]
    public void TrickAimsCoverAllRails()
    {
        var cue = new Ball(0, new Vec2(-60, 0), Vec2.Zero, BallClasses.Cue);
        var target = new Ball(1, new Vec2(0, 0), Vec2.Zero);
        var pocket = new PocketMarker(2, new Vec2(-120, 55), 8.0);
        Assert.Equal(4, ShotAnalyzer.Trick(cue, target, pocket, P).Count);
    }

    [Fact]
    public void CueBallFollowsReferenceInitialisation()
    {
        var cue = new Ball(0, new Vec2(-60, 0), Vec2.Zero, BallClasses.Cue);
        var c = ShotAnalyzer.MakeCueBall(cue, new Vec2(1, 0), 1.0, P, new Vec2(0.5, 0.25));
        double r = P.BallRadius, power = P.MaxCueSpeed;
        double saX = 0.5 * P.MaxCueSpin, saY = 0.25 * P.MaxCueSpin;
        double v29 = -(saY * power) / r;
        Assert.Equal(power, c.Velocity.Length, 9);
        Assert.Equal(0.0, c.Spin.X, 9);                 // -(d.y * v29) with d=(1,0)
        Assert.Equal(v29, c.Spin.Y, 9);                 //   d.x * v29
        Assert.Equal(saX * power / r, c.SpinZ, 9);
    }

    [Fact]
    public void PredictionGivesEveryBallATrajectory()
    {
        var pred = TrajectoryPredictor.PredictShot(Simple(), 0, new Vec2(1, 0), 0.6, P, targetId: 1);
        Assert.Equal(new[] { 0, 1 }, pred.Trajectories.Keys.OrderBy(x => x).ToArray());
        Assert.True(pred.Trajectories[0].IsCue);
        Assert.True(pred.Trajectories[1].IsTarget);
        Assert.True(pred.Completed);
    }

    [Fact]
    public void PredictionContinuesPastFirstCollision()
    {
        var pred = TrajectoryPredictor.PredictShot(Simple(), 0, new Vec2(1, 0), 0.8, P, targetId: 1);
        Assert.Contains(pred.Markers, m => m.Kind == "collision");
        Assert.True(pred.Trajectories[0].Points.Count > 5);
        Assert.True(pred.Trajectories[1].Points.Count > 5);
        Assert.Contains(pred.Markers, m => m.Kind == "stop" || m.Kind == "pocketed");
    }

    [Fact]
    public void PredictionChainGivesFourTrajectories()
    {
        var balls = new List<Ball>
        {
            new(0, new Vec2(-100, 0), Vec2.Zero, BallClasses.Cue),
            new(1, new Vec2(-60, 0), Vec2.Zero),
            new(2, new Vec2(-20, 0), Vec2.Zero),
            new(3, new Vec2(20, 0), Vec2.Zero),
        };
        var pred = TrajectoryPredictor.PredictShot(balls, 0, new Vec2(1, 0), 0.9, P, targetId: 3);
        Assert.Equal(4, pred.Trajectories.Count);
        Assert.True(pred.Markers.Count(m => m.Kind == "collision") >= 2);
    }

    [Fact]
    public void PredictionReportsPocketEntryAndStoppingPositions()
    {
        var balls = new List<Ball>
        {
            new(0, new Vec2(-60, 0), Vec2.Zero, BallClasses.Cue),
            new(1, new Vec2(40, 0), Vec2.Zero),
        };
        var pocket = new PocketMarker(3, new Vec2(60, 0), 9.0);
        var aim = ShotAnalyzer.Direct(balls[0], balls[1], pocket)!;
        var pred = TrajectoryPredictor.PredictShot(balls, 0, aim.CueDirection, 0.7, P,
                                                   targetId: 1, pocketIndex: 3,
                                                   pockets: new List<PocketMarker> { pocket });
        Assert.True(pred.Trajectories[1].Pocketed);
        Assert.Equal(3, pred.Trajectories[1].PocketIndex);
        Assert.Contains(pred.Markers, m => m.Kind == "pocket_enter" || m.Kind == "pocketed");
        foreach (var t in pred.Trajectories.Values) Assert.NotNull(t.End);
    }

    [Fact]
    public void PredictionWarnsWithoutCueBall()
    {
        var pred = TrajectoryPredictor.PredictShot(
            new List<Ball> { new(1, Vec2.Zero, Vec2.Zero) }, 99, new Vec2(1, 0), 0.5, P);
        Assert.Empty(pred.Trajectories);
        Assert.NotEmpty(pred.Warnings);
    }

    [Fact]
    public void EstimatedParametersAreFlagged()
    {
        var pred = TrajectoryPredictor.PredictShot(Simple(), 0, new Vec2(1, 0), 0.6, P, targetId: 1);
        Assert.True(pred.EstimatedParametersUsed);
    }
}
