using PoolVision.Physics.BallPhysics;
using PoolVision.Physics.Collision;
using PoolVision.Physics.Cushion;
using PoolVision.Physics.Geometry;
using PoolVision.Physics.Pocket;

namespace PoolVision.Physics.Simulation;

public sealed class TrajectoryPoint
{
    public double T { get; set; }
    public Vec2 Position { get; set; }
    public Vec2 Velocity { get; set; }
    public TrajectoryPoint(double t, Vec2 p, Vec2 v) { T = t; Position = p; Velocity = v; }
}

public sealed class SimEvent
{
    public double T { get; set; }
    public string Kind { get; set; } = "";     // ball|cushion|pocket_enter|pocketed|stop
    public int BallId { get; set; }
    public int? OtherId { get; set; }
    public int? PocketIndex { get; set; }
    public Vec2 Normal { get; set; } = Vec2.Zero;
    public Vec2 Point { get; set; } = Vec2.Zero;
}

public sealed class SimulationResult
{
    public Dictionary<int, List<TrajectoryPoint>> Paths { get; } = new();
    public List<SimEvent> Events { get; } = new();
    public List<Ball> FinalBalls { get; } = new();
    public double TotalTime { get; set; }
    public bool Stopped { get; set; }
    public int? FirstHitBall { get; set; }
}

/// <summary>
/// Fixed-timestep, event-driven multi-ball simulation. Independently implemented
/// from the reference simulation loop (Prediction.cpp:657-690):
/// collision search inside a tick, move to the earliest impact, resolve, then
/// apply friction/spin once per full tick until nothing moves or spins.
///
/// This does not reproduce the game exactly: cue-power mapping, table shape and
/// pocket positions are estimated or supplied by user calibration.
/// </summary>
public static class SimulationEngine
{
    private static bool IsMoving(Ball b, PhysicsParams p) =>
        b.IsMoving(p.RestSpeedThreshold, p.RestSpinThreshold);

    public static SimulationResult Simulate(
        IReadOnlyList<Ball> balls,
        PhysicsParams p,
        List<CushionSegment>? cushions = null,
        List<PocketMarker>? pockets = null,
        double? maxTime = null)
    {
        cushions ??= CushionFactory.Default(p.TableWidth, p.TableHeight, p.BallRadius, p.PocketRadius);
        pockets ??= PocketFactory.Standard(p.TableWidth, p.TableHeight, p.PocketRadius, p.BallRadius);
        double budget = maxTime ?? p.MaxSimulationSeconds;

        var work = new Dictionary<int, Ball>();
        var activeIds = new List<int>();
        foreach (var b in balls)
        {
            work[b.Id] = b.Clone();
            if (b.Active && b.PocketState == PhysicsConstants.PocketStateOnTable) activeIds.Add(b.Id);
        }

        var tick = p.Tick;
        int sub = Math.Max(1, p.SubstepsPerTick);
        double dtTick = tick / sub;

        var paths = new Dictionary<int, List<TrajectoryPoint>>();
        foreach (int i in activeIds)
            paths[i] = new List<TrajectoryPoint> { new(0.0, work[i].Position, work[i].Velocity) };

        var events = new List<SimEvent>();
        int? firstHit = null;
        double elapsed = 0.0;

        while (true)
        {
            if (elapsed >= budget) break;

            // Pocket logic is evaluated first, because the reference tests the
            // table bounds inside findFirstCollision on every step: a ball at
            // rest sitting over a pocket must still fall in.
            ApplyPockets(work, activeIds, pockets, p, events, elapsed);

            bool anyMoving = false;
            foreach (int i in activeIds)
            {
                Ball b = work[i];
                if (b.PocketState == PhysicsConstants.PocketStateFalling || IsMoving(b, p))
                { anyMoving = true; break; }
            }
            if (!anyMoving) break;

            double stepDt = Math.Min(dtTick, budget - elapsed);
            if (stepDt <= 0.0) break;
            double timeLeft = stepDt;
            int guard = 0;

            while (timeLeft > PhysicsConstants.LoopTimeEpsilon && guard < 64)
            {
                guard++;
                CollisionEvent? best = null;
                double bestT = timeLeft;

                for (int ii = 0; ii < activeIds.Count; ii++)
                {
                    Ball a = work[activeIds[ii]];
                    if (a.PocketState != PhysicsConstants.PocketStateOnTable) continue;
                    for (int jj = ii + 1; jj < activeIds.Count; jj++)
                    {
                        Ball c = work[activeIds[jj]];
                        if (c.PocketState != PhysicsConstants.PocketStateOnTable) continue;
                        double? t = CollisionSolver.BallBallToi(a, c, timeLeft);
                        if (t.HasValue && t.Value < bestT)
                        {
                            bestT = t.Value;
                            best = new CollisionEvent { Kind = CollisionKind.Ball, T = t.Value, BallI = a.Id, BallJ = c.Id };
                        }
                    }
                }
                foreach (int i in activeIds)
                {
                    Ball b = work[i];
                    if (b.PocketState != PhysicsConstants.PocketStateOnTable) continue;
                    foreach (var seg in cushions)
                    {
                        double? t = CollisionSolver.BallCushionToi(b, seg, timeLeft);
                        if (t.HasValue && t.Value < bestT)
                        {
                            bestT = t.Value;
                            best = new CollisionEvent { Kind = CollisionKind.Cushion, T = t.Value, BallI = b.Id, Cushion = seg };
                        }
                    }
                }

                if (bestT > 0.0)
                {
                    foreach (int i in activeIds)
                    {
                        Ball b = work[i];
                        if (b.PocketState != PhysicsConstants.PocketStateOnTable) continue;
                        if (!IsMoving(b, p)) continue;
                        b.Position += b.Velocity * bestT;
                        paths[i].Add(new TrajectoryPoint(elapsed + bestT, b.Position, b.Velocity));
                    }
                    ApplyPockets(work, activeIds, pockets, p, events, elapsed + bestT);
                }
                elapsed += bestT;
                timeLeft -= bestT;

                if (best == null) break;

                if (best.Kind == CollisionKind.Ball)
                {
                    Ball a = work[best.BallI], c = work[best.BallJ!.Value];
                    Vec2 n = CollisionSolver.ResolveBallBall(a, c, p.BallRestitution);
                    events.Add(new SimEvent
                    {
                        T = elapsed, Kind = "ball", BallId = a.Id, OtherId = c.Id,
                        Normal = n, Point = (a.Position + c.Position) * 0.5,
                    });
                    // record post-collision velocities so the rendered path shows
                    // the true deflection rather than the pre-impact velocity
                    paths[a.Id].Add(new TrajectoryPoint(elapsed, a.Position, a.Velocity));
                    paths[c.Id].Add(new TrajectoryPoint(elapsed, c.Position, c.Velocity));
                    if (firstHit == null && activeIds.Count > 0 && a.Id == activeIds[0]) firstHit = c.Id;
                }
                else
                {
                    Ball b = work[best.BallI];
                    CushionSegment seg = best.Cushion!;
                    Vec2 n = seg.Normal;
                    CollisionSolver.ResolveCushion(b, seg, p.EffectiveCushionReflect);
                    // inward normal points INTO the table, so the contact point on
                    // the rail is position - normal * radius
                    events.Add(new SimEvent
                    {
                        T = elapsed, Kind = "cushion", BallId = b.Id, Normal = n,
                        Point = b.Position - n * b.Radius,
                    });
                    paths[b.Id].Add(new TrajectoryPoint(elapsed, b.Position, b.Velocity));
                }
            }

            foreach (int i in activeIds)
            {
                Ball b = work[i];
                if (b.PocketState != PhysicsConstants.PocketStateOnTable) continue;
                CollisionSolver.ApplyFriction(b, dtTick, p);
            }
            elapsed += dtTick;
        }

        // final markers
        var alreadyPocketed = new HashSet<int>();
        foreach (var e in events) if (e.Kind == "pocketed") alreadyPocketed.Add(e.BallId);
        foreach (int i in activeIds)
        {
            Ball b = work[i];
            if (b.PocketState == PhysicsConstants.PocketStatePocketed)
            {
                if (!alreadyPocketed.Contains(i))
                    events.Add(new SimEvent { T = elapsed, Kind = "pocketed", BallId = i, Point = b.Position });
            }
            else if (!IsMoving(b, p))
                events.Add(new SimEvent { T = elapsed, Kind = "stop", BallId = i, Point = b.Position });
        }

        var result = new SimulationResult { TotalTime = elapsed, FirstHitBall = firstHit };
        foreach (int i in activeIds) { result.Paths[i] = paths[i]; result.FinalBalls.Add(work[i]); }
        result.Events.AddRange(events);
        result.Stopped = !activeIds.Any(i =>
            work[i].PocketState == PhysicsConstants.PocketStateFalling || IsMoving(work[i], p));
        return result;
    }

    /// <summary>
    /// Pocket logic. CONFIRMED literals and state machine
    /// (Prediction.cpp findFirstCollision:465-497, LABEL_61 ~line 532).
    /// Pocket POSITIONS are memory-read in the original; here they come from the
    /// caller's calibration.
    /// </summary>
    private static void ApplyPockets(
        Dictionary<int, Ball> work, List<int> activeIds, List<PocketMarker> pockets,
        PhysicsParams p, List<SimEvent> events, double elapsed)
    {
        Vec2 centre = Vec2.Zero;   // table centre (world origin, CONFIRMED)
        foreach (int i in activeIds)
        {
            Ball b = work[i];
            if (b.PocketState == PhysicsConstants.PocketStatePocketed) continue;

            if (b.PocketState == PhysicsConstants.PocketStateFalling)
            {
                double v72 = p.PocketFallPullCoeff * p.Tick;
                b.Velocity += (centre - b.Position) * v72;
                b.PocketState = PhysicsConstants.PocketStatePocketed;
                b.Active = false;
                b.Velocity = Vec2.Zero; b.Spin = Vec2.Zero; b.SpinZ = 0.0;
                events.Add(new SimEvent { T = elapsed, Kind = "pocketed", BallId = i, Point = b.Position });
                continue;
            }

            foreach (var pk in pockets)
            {
                double dx = pk.Center.X - b.Position.X;
                double dy = pk.Center.Y - b.Position.Y;
                double d2 = dx * dx + dy * dy;
                if (d2 < pk.Radius * pk.Radius)
                {
                    double v49 = p.PocketAttractCoeff * p.Tick;
                    b.Velocity += new Vec2(dx * v49, dy * v49);
                    if (d2 < b.Radius * b.Radius)
                    {
                        b.PocketState = PhysicsConstants.PocketStateFalling;
                        events.Add(new SimEvent
                        {
                            T = elapsed, Kind = "pocket_enter", BallId = i,
                            PocketIndex = pk.Index, Point = pk.Center,
                        });
                        break;
                    }
                }
            }
        }
    }
}
