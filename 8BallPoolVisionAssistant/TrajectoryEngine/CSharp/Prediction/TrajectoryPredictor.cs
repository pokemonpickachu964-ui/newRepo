using PoolVision.Physics.BallPhysics;
using PoolVision.Physics.Cushion;
using PoolVision.Physics.Geometry;
using PoolVision.Physics.Pocket;
using PoolVision.Physics.Simulation;
using PoolVision.Trajectory.ShotAnalysis;

namespace PoolVision.Trajectory.Prediction;

public sealed class Marker
{
    public double T { get; set; }
    public Vec2 Position { get; set; }
    public string Kind { get; set; } = "";
    public int BallId { get; set; }
    public int? OtherId { get; set; }
    public int? PocketIndex { get; set; }
    public Vec2? Direction { get; set; }
    public string Label { get; set; } = "";
}

public sealed class BallTrajectory
{
    public int BallId { get; set; }
    public string BallClass { get; set; } = BallClasses.Unknown;
    public List<(double T, Vec2 Position)> Points { get; } = new();
    public Vec2 Start { get; set; }
    public Vec2 End { get; set; }
    public List<Marker> Markers { get; } = new();
    public bool Pocketed { get; set; }
    public int? PocketIndex { get; set; }
    public bool IsCue { get; set; }
    public bool IsTarget { get; set; }
    public double Distance { get; set; }
}

public sealed class TrajectoryPrediction
{
    public Dictionary<int, BallTrajectory> Trajectories { get; } = new();
    public List<Marker> Markers { get; } = new();
    public double TotalTime { get; set; }
    public bool Completed { get; set; }
    public int? CueId { get; set; }
    public int? TargetId { get; set; }
    public int? PocketIndex { get; set; }
    public string ShotType { get; set; } = "custom";
    public List<string> Warnings { get; } = new();
    public bool EstimatedParametersUsed { get; set; } = true;
}

/// <summary>
/// Complete trajectory prediction for a selected shot. The simulation runs until
/// every affected ball has stopped or been pocketed (or the time budget is hit),
/// and every affected ball receives its own trajectory with collision, bounce,
/// pocket-entry and stopping markers.
/// </summary>
public static class TrajectoryPredictor
{
    public static TrajectoryPrediction PredictShot(
        IReadOnlyList<Ball> balls, int cueId, Vec2 direction, double powerFraction,
        PhysicsParams p, Vec2? spin = null, int? targetId = null, int? pocketIndex = null,
        List<PocketMarker>? pockets = null, string shotType = "custom", double? maxTime = null)
    {
        var result = new TrajectoryPrediction
        {
            CueId = cueId, TargetId = targetId, PocketIndex = pocketIndex, ShotType = shotType,
        };
        pockets ??= PocketFactory.Standard(p.TableWidth, p.TableHeight, p.PocketRadius, p.BallRadius);

        Ball? cueSrc = balls.FirstOrDefault(b => b.Id == cueId);
        if (cueSrc == null)
        {
            result.Warnings.Add("No cue ball available for prediction.");
            return result;
        }

        var working = balls.Select(b => b.Clone()).ToList();
        var shotCue = ShotAnalyzer.MakeCueBall(cueSrc, direction, powerFraction, p, spin);
        for (int i = 0; i < working.Count; i++) if (working[i].Id == cueId) working[i] = shotCue;

        var cushions = CushionFactory.Default(p.TableWidth, p.TableHeight, p.BallRadius, p.PocketRadius);
        SimulationResult sim = SimulationEngine.Simulate(working, p, cushions, pockets, maxTime);

        if (!sim.Stopped)
            result.Warnings.Add("Simulation reached its time limit before every ball stopped; " +
                                "the remaining path is not shown.");
        if (p.MaxCueSpeed <= 0)
            result.Warnings.Add("Initial speed multiplier is zero; the cue ball will not move.");

        BuildTrajectories(sim, working, cueId, targetId, result);
        result.TotalTime = sim.TotalTime;
        result.Completed = sim.Stopped;
        return result;
    }

    private static void BuildTrajectories(SimulationResult sim, List<Ball> balls,
                                          int cueId, int? targetId, TrajectoryPrediction output)
    {
        var byId = balls.ToDictionary(b => b.Id);
        var pocketOf = new Dictionary<int, int>();
        foreach (var e in sim.Events)
            if ((e.Kind == "pocketed" || e.Kind == "pocket_enter") && e.PocketIndex.HasValue)
                pocketOf[e.BallId] = e.PocketIndex.Value;

        foreach (var kv in sim.Paths)
        {
            int bid = kv.Key;
            var pts = kv.Value;
            if (pts.Count == 0) continue;
            byId.TryGetValue(bid, out Ball? src);
            var traj = new BallTrajectory
            {
                BallId = bid,
                BallClass = src?.BallClass ?? BallClasses.Unknown,
                Start = pts[0].Position,
                End = pts[^1].Position,
                IsCue = bid == cueId,
                IsTarget = targetId.HasValue && bid == targetId.Value,
            };
            foreach (var pt in pts) traj.Points.Add((pt.T, pt.Position));
            for (int i = 1; i < pts.Count; i++)
                traj.Distance += pts[i].Position.DistanceTo(pts[i - 1].Position);
            Ball? fin = sim.FinalBalls.FirstOrDefault(b => b.Id == bid);
            traj.Pocketed = fin != null && fin.PocketState == PhysicsConstants.PocketStatePocketed;
            traj.PocketIndex = traj.Pocketed && pocketOf.TryGetValue(bid, out int pi) ? pi : null;
            output.Trajectories[bid] = traj;
        }

        foreach (var e in sim.Events)
        {
            Marker? m = null;
            switch (e.Kind)
            {
                case "ball":
                    Vec2? d = e.Normal.LengthSq > 0 ? e.Normal.Normalized() : null;
                    string lbl = $"collision {e.BallId}\u2194{e.OtherId}";
                    m = new Marker { T = e.T, Position = e.Point, Kind = "collision", BallId = e.BallId, OtherId = e.OtherId, Direction = d, Label = lbl };
                    output.Markers.Add(m);
                    if (output.Trajectories.TryGetValue(e.BallId, out var ta)) ta.Markers.Add(m);
                    if (e.OtherId.HasValue && output.Trajectories.TryGetValue(e.OtherId.Value, out var tb))
                        tb.Markers.Add(new Marker { T = e.T, Position = e.Point, Kind = "collision", BallId = e.OtherId.Value, OtherId = e.BallId, Direction = d, Label = lbl });
                    break;
                case "cushion":
                    Vec2? dn = e.Normal.LengthSq > 0 ? (-e.Normal).Normalized() : null;
                    m = new Marker { T = e.T, Position = e.Point, Kind = "bounce", BallId = e.BallId, Direction = dn, Label = $"cushion bounce ball {e.BallId}" };
                    output.Markers.Add(m);
                    if (output.Trajectories.TryGetValue(e.BallId, out var tc)) tc.Markers.Add(m);
                    break;
                case "pocket_enter":
                    m = new Marker { T = e.T, Position = e.Point, Kind = "pocket_enter", BallId = e.BallId, PocketIndex = e.PocketIndex, Label = $"ball {e.BallId} enters pocket {(e.PocketIndex ?? 0) + 1}" };
                    output.Markers.Add(m);
                    if (output.Trajectories.TryGetValue(e.BallId, out var td)) td.Markers.Add(m);
                    break;
                case "pocketed":
                    m = new Marker { T = e.T, Position = e.Point, Kind = "pocketed", BallId = e.BallId, PocketIndex = e.PocketIndex, Label = $"ball {e.BallId} pocketed" };
                    output.Markers.Add(m);
                    if (output.Trajectories.TryGetValue(e.BallId, out var te)) te.Markers.Add(m);
                    break;
                case "stop":
                    m = new Marker { T = e.T, Position = e.Point, Kind = "stop", BallId = e.BallId, Label = $"ball {e.BallId} stops" };
                    output.Markers.Add(m);
                    if (output.Trajectories.TryGetValue(e.BallId, out var tf)) tf.Markers.Add(m);
                    break;
            }
        }

        // direction arrows sampled along each trajectory
        foreach (var traj in output.Trajectories.Values)
        {
            int n = traj.Points.Count;
            if (n >= 2)
            {
                int step = Math.Max(1, n / 4);
                for (int i = step; i < n; i += step)
                {
                    Vec2 dv = traj.Points[i].Position - traj.Points[i - 1].Position;
                    if (dv.Length > 1e-6)
                        traj.Markers.Add(new Marker { T = traj.Points[i].T, Position = traj.Points[i].Position, Kind = "direction", BallId = traj.BallId, Direction = dv.Normalized() });
                }
            }
            traj.Markers.Sort((x, y) => x.T.CompareTo(y.T));
        }
        output.Markers.Sort((x, y) => x.T.CompareTo(y.T));
    }
}
