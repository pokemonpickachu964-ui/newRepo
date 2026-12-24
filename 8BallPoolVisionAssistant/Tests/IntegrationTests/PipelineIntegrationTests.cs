using PoolVision.Physics.BallPhysics;
using PoolVision.Physics.Cushion;
using PoolVision.Physics.Geometry;
using PoolVision.Physics.Pocket;
using PoolVision.Physics.Simulation;
using PoolVision.Trajectory.Prediction;
using PoolVision.Trajectory.ShotAnalysis;
using Xunit;

namespace PoolVision.IntegrationTests;

/// <summary>
/// End-to-end checks of the C# prediction pipeline: shot analysis -> simulation ->
/// trajectories for every affected ball. These mirror the Python integration tests
/// (Tests/IntegrationTests/test_integration.py) so both implementations behave the same.
/// </summary>
public class PipelineIntegrationTests
{
    private static PhysicsParams P() => new();

    private static List<Ball> FourBallLayout() => new()
    {
        new Ball(0, new Vec2(-70, 0), Vec2.Zero, BallClasses.Cue),
        new Ball(1, new Vec2(-20, 0), Vec2.Zero, BallClasses.Solid),
        new Ball(2, new Vec2(20, 10), Vec2.Zero, BallClasses.Stripe),
        new Ball(3, new Vec2(40, -20), Vec2.Zero, BallClasses.Eight),
    };

    [Fact]
    public void DirectAimThenPredictProducesATrajectoryForEveryBall()
    {
        var p = P();
        var balls = FourBallLayout();
        var pockets = PocketFactory.Standard();
        var cue = balls[0];
        var target = balls[1];
        var aim = ShotAnalyzer.Direct(cue, target, pockets[1]);
        Assert.NotNull(aim);

        var pred = TrajectoryPredictor.PredictShot(
            balls, cue.Id, aim!.CueDirection, 0.8, p, targetId: target.Id, pocketIndex: 1);

        Assert.Equal(4, pred.Trajectories.Count);
        Assert.All(pred.Trajectories.Values, t => Assert.True(t.Points.Count >= 2));
        Assert.True(pred.TotalTime > 0);
    }

    [Fact]
    public void PredictionContinuesPastTheFirstCollision()
    {
        var p = P();
        var balls = FourBallLayout();
        var pred = TrajectoryPredictor.PredictShot(
            balls, 0, new Vec2(1, 0), 0.9, p, targetId: 1);

        Assert.True(pred.Trajectories.ContainsKey(1));
        var target = pred.Trajectories[1];
        Assert.True(target.Distance > p.BallRadius,
            "the struck ball must keep travelling after the collision");
        Assert.Contains(pred.Markers, m => m.Kind == "collision");
    }

    [Fact]
    public void FourBallChainLosesEnergyAndFinishesWithinTheBudget()
    {
        var p = P();
        var balls = new List<Ball>
        {
            new(0, new Vec2(-90, 0), new Vec2(p.MaxCueSpeed, 0.0), BallClasses.Cue),
            new(1, new Vec2(-20, 0), Vec2.Zero, BallClasses.Solid),
            new(2, new Vec2(20, 0), Vec2.Zero, BallClasses.Stripe),
            new(3, new Vec2(60, 0), Vec2.Zero, BallClasses.Eight),
        };
        var sim = SimulationEngine.Simulate(balls, p);
        Assert.True(sim.TotalTime > 0);
        foreach (var b in sim.FinalBalls)
            Assert.True(b.Velocity.Length < p.MaxCueSpeed,
                $"ball {b.Id} cannot be faster than the initial cue speed");
    }

    [Fact]
    public void PocketEntryAndStoppingPositionsAreReported()
    {
        var p = P();
        var pocket = PocketFactory.Standard()[3];      // top-right
        var start = new Vec2(pocket.Center.X - 12.0, pocket.Center.Y - 6.0);
        var v = (pocket.Center - start).Normalized() * 40.0;
        var ball = new Ball(5, start, v, BallClasses.Solid);
        var sim = SimulationEngine.Simulate(new[] { ball }, p, maxTime: 12.0);

        Assert.True(sim.Stopped);
        Assert.Contains(sim.Events, e => e.Kind == "pocket_enter" || e.Kind == "pocketed");
        var final = sim.FinalBalls.Single();
        Assert.True(final.PocketState == PhysicsConstants.PocketStatePocketed ||
                    final.Velocity.Length <= p.RestSpeedThreshold + 1e-6);
    }

    [Fact]
    public void MissingCueBallProducesAWarningInsteadOfAnException()
    {
        var p = P();
        var balls = new List<Ball>
        {
            new(1, new Vec2(0, 0), Vec2.Zero, BallClasses.Solid),
            new(2, new Vec2(30, 0), Vec2.Zero, BallClasses.Stripe),
        };
        var pred = TrajectoryPredictor.PredictShot(balls, 0, new Vec2(1, 0), 0.5, p);
        Assert.NotEmpty(pred.Warnings);
        Assert.Empty(pred.Trajectories);
    }

    [Fact]
    public void EveryPredictionIsFlaggedAsUsingEstimatedParameters()
    {
        var p = P();
        var balls = FourBallLayout();
        var pred = TrajectoryPredictor.PredictShot(balls, 0, new Vec2(1, 0), 0.5, p);
        Assert.True(pred.EstimatedParametersUsed,
            "the power mapping is estimated, so every prediction must say so");
    }

    [Fact]
    public void BankCandidatesCoverAllFourRailsAndPredictWithoutError()
    {
        var p = P();
        var balls = FourBallLayout();
        var pockets = PocketFactory.Standard();
        var banks = ShotAnalyzer.Bank(balls[0], balls[1], pockets[1], p);
        Assert.Equal(4, banks.Count);

        var best = banks.OrderByDescending(b => b.Score).First();
        var pred = TrajectoryPredictor.PredictShot(
            balls, 0, best.CueDirection, 0.8, p, targetId: 1, pocketIndex: 1, shotType: ShotTypes.Bank);
        Assert.True(pred.TotalTime > 0);
        Assert.Equal(4, pred.Trajectories.Count);
    }

    [Fact]
    public void AutomaticAnalysisReturnsScoredCandidates()
    {
        var p = P();
        var balls = FourBallLayout();
        var pockets = PocketFactory.Standard();
        var candidates = ShotAnalyzer.Automatic(balls[0], balls, balls[1], pockets[1], p);
        Assert.NotEmpty(candidates);
        Assert.All(candidates, c => Assert.True(c.Score > 0));
        for (int i = 1; i < candidates.Count; i++)
            Assert.True(candidates[i - 1].Score >= candidates[i].Score, "candidates must be sorted by score");
    }

    [Fact]
    public void CushionAndPocketGeometryAgreeWithTheTableDimensions()
    {
        var p = P();
        var cushions = CushionFactory.Default();
        Assert.Equal(4, cushions.Count);
        double hw = p.TableWidth / 2.0, hh = p.TableHeight / 2.0;
        foreach (var c in cushions)
            Assert.True(Math.Abs(c.Line) <= Math.Max(hw, hh));
        Assert.Equal(6, PocketFactory.Standard().Count);
    }
}
