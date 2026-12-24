using System.Diagnostics;
using System.Windows;
using System.Windows.Threading;
using PoolVision.Desktop.Overlay;
using PoolVision.Desktop.Settings;
using PoolVision.VisionBridge;

namespace PoolVision.Desktop.Services;

public enum StatusLevel { Ok, Warning, Error, Idle }

public sealed class StatusItem
{
    public string Name { get; set; } = "";
    public StatusLevel Level { get; set; } = StatusLevel.Idle;
    public string Detail { get; set; } = "";
}

/// <summary>Snapshot of live state shown on the dashboard and other pages.</summary>
public sealed class LiveState
{
    public StatusItem Overlay { get; set; } = new() { Name = "Overlay" };
    public StatusItem Capture { get; set; } = new() { Name = "Screen capture" };
    public StatusItem Table { get; set; } = new() { Name = "Table detection" };
    public StatusItem CueBall { get; set; } = new() { Name = "Cue-ball tracking" };
    public StatusItem Pockets { get; set; } = new() { Name = "Pocket detection" };
    public StatusItem Physics { get; set; } = new() { Name = "Physics engine" };
    public StatusItem VisionService { get; set; } = new() { Name = "Vision service" };
    public int DetectedBallCount { get; set; }
    public double DetectionFps { get; set; }
    public double LastCaptureMs { get; set; }
    public double LastDetectionMs { get; set; }
    public string SimulationSettingsSummary { get; set; } = "";
    public List<string> Warnings { get; set; } = new();
    public DateTime Updated { get; set; } = DateTime.Now;
}

public sealed class MonitorEntry
{
    public int Index { get; set; }
    public int Left { get; set; }
    public int Top { get; set; }
    public int Width { get; set; }
    public int Height { get; set; }
    public bool IsPrimary { get; set; }
    public override string ToString() =>
        $"Monitor {Index + 1}: {Width} x {Height} at ({Left}, {Top})" + (IsPrimary ? " (primary)" : "");
}

public sealed class WindowEntry
{
    public long Hwnd { get; set; }
    public string Title { get; set; } = "";
    public override string ToString() => Title;
}

public sealed class DetectedBallInfo
{
    public int Id { get; set; }
    public string BallClass { get; set; } = "unknown";
    public Point Center { get; set; }
    public Point WorldPosition { get; set; }
    public double Radius { get; set; }
    public double Confidence { get; set; }
    public double ClassConfidence { get; set; }
    public Vector Velocity { get; set; }
    public bool IsCue { get; set; }
    public bool IsTarget { get; set; }
    public bool OutlineVisible { get; set; } = true;
    public string State { get; set; } = "tracking";
}

/// <summary>
/// Drives the capture -> detect -> track -> predict loop on a background timer so
/// the UI never freezes. Detection and rendering are separate: detection runs on
/// this loop at the configured FPS and the overlay redraws on the dispatcher.
/// </summary>
public sealed class AnalysisService : IDisposable
{
    private readonly DispatcherTimer _timer;
    private readonly VisionServiceClient _client;
    private readonly AppSettings _settings;
    private readonly CalibrationStore _store;
    private readonly List<string> _log = new();
    private bool _busy;
    private int _frame;
    private DateTime _fpsWindow = DateTime.UtcNow;
    private int _fpsCount;

    public OverlayWindow? Overlay { get; set; }
    public CalibrationModel Calibration { get; } = new();
    public LiveState State { get; } = new();
    public List<DetectedBallInfo> Balls { get; } = new();
    public List<Point> ObservedCuePath { get; } = new();
    public string? LastPredictionJson { get; private set; }
    public event Action? StateChanged;
    public event Action<string>? Logged;

    public VisionServiceClient Client => _client;
    public AppSettings Settings => _settings;
    public CalibrationStore Store => _store;
    public IReadOnlyList<string> Log => _log;
    public ServiceInfo? ServiceInfo { get; set; }
    public bool CaptureRunning { get; private set; }

    public AnalysisService(AppSettings settings, VisionServiceClient client)
    {
        _settings = settings;
        _client = client;
        _store = new CalibrationStore();
        _client.Log += s => AppendLog(s);
        _timer = new DispatcherTimer(DispatcherPriority.Background)
        {
            Interval = TimeSpan.FromMilliseconds(1000.0 / Math.Max(1.0, settings.DetectionFps)),
        };
        _timer.Tick += async (_, _) => await TickAsync();
        RefreshStaticStatus();
    }

    /// <summary>Raised after every tracked frame with the current ball list (used for validation recording).</summary>
    public event Action? FrameTracked;

    /// <summary>Raised after every tracked frame with the cue-ball speed in pixels per second.</summary>
    public event Action<double>? CueSpeedSampled;

    public void ClearLog() => _log.Clear();

    /// <summary>Stores the most recent prediction JSON (used by the validation page).</summary>
    public void SetPrediction(string json) => LastPredictionJson = json;

    public void AppendLog(string message)
    {
        _log.Add($"{DateTime.Now:HH:mm:ss.fff}  {message}");
        if (_log.Count > 2000) _log.RemoveRange(0, _log.Count - 2000);
        Logged?.Invoke(message);
    }

    // ------------------------------------------------------------------
    public bool StartVisionService(string appRoot)
    {
        _client.PythonPath = _settings.PythonPath;
        bool ok = _client.Start(appRoot);
        State.VisionService = ok
            ? new StatusItem { Name = "Vision service", Level = StatusLevel.Ok, Detail = "running" }
            : new StatusItem
            {
                Name = "Vision service", Level = StatusLevel.Error,
                Detail = _client.LastError + " " + _client.LastHint,
            };
        AppendLog(ok ? "Vision service started." : "Vision service failed: " + _client.LastError);
        StateChanged?.Invoke();
        return ok;
    }

    public void StartCapture()
    {
        if (!_client.IsRunning)
        {
            State.Capture = new StatusItem
            {
                Name = "Screen capture", Level = StatusLevel.Error,
                Detail = "Cannot start: the vision service is not running. " + _client.LastHint,
            };
            StateChanged?.Invoke();
            return;
        }
        // Start the Python side's own screen capture first: it grabs pixels only and
        // never touches the game process. Failures are reported instead of silently ignored.
        var resp = _client.CallAsync("start_capture", BuildCaptureRequest()).GetAwaiter().GetResult();
        if (resp is not { Ok: true })
        {
            State.Capture = new StatusItem
            {
                Name = "Screen capture", Level = StatusLevel.Error,
                Detail = _client.LastError + " " + _client.LastHint,
            };
            AppendLog("Screen capture could not start: " + _client.LastError + " " + _client.LastHint);
            StateChanged?.Invoke();
            return;
        }
        CaptureRunning = true;
        _timer.Interval = TimeSpan.FromMilliseconds(1000.0 / Math.Max(1.0, _settings.DetectionFps));
        _timer.Start();
        State.Capture = new StatusItem { Name = "Screen capture", Level = StatusLevel.Ok, Detail = "running" };
        AppendLog("Screen capture started (" + _settings.CaptureSource + ") and detection loop running.");
        StateChanged?.Invoke();
    }

    /// <summary>Builds the capture request from the user's capture-source settings.</summary>
    private object BuildCaptureRequest()
    {
        if (_settings.CaptureSource == "window" && !string.IsNullOrWhiteSpace(_settings.CaptureWindowTitle))
            return new { source = "window", window_title = _settings.CaptureWindowTitle };
        if (_settings.CaptureSource == "monitor")
            return new { source = "monitor", monitor_index = _settings.CaptureMonitorIndex };
        if (_settings.CaptureSource == "region" && _settings.CaptureRegionWidth > 0)
            return new
            {
                source = "screen",
                region = new
                {
                    left = _settings.CaptureRegionLeft, top = _settings.CaptureRegionTop,
                    width = _settings.CaptureRegionWidth, height = _settings.CaptureRegionHeight,
                },
            };
        return new { source = "screen" };
    }

    /// <summary>Applies a new capture source while the loop is running.</summary>
    public async Task<bool> ApplyCaptureSourceAsync()
    {
        var req = BuildCaptureRequest();
        var resp = await _client.CallAsync("capture_region", req);
        bool ok = resp is { Ok: true };
        AppendLog(ok ? "Capture source updated to " + _settings.CaptureSource + "."
                      : "Could not change the capture source: " + _client.LastError + " " + _client.LastHint);
        StateChanged?.Invoke();
        return ok;
    }

    /// <summary>Lists the monitors reported by the operating system (pixels only).</summary>
    public async Task<List<MonitorEntry>> ListMonitorsAsync()
    {
        var outp = new List<MonitorEntry>();
        var resp = await _client.CallAsync("list_monitors");
        if (resp is not { Ok: true }) return outp;
        try
        {
            foreach (var m in resp.Result.GetProperty("monitors").EnumerateArray())
                outp.Add(new MonitorEntry
                {
                    Index = m.GetProperty("index").GetInt32(),
                    Left = m.GetProperty("left").GetInt32(),
                    Top = m.GetProperty("top").GetInt32(),
                    Width = m.GetProperty("width").GetInt32(),
                    Height = m.GetProperty("height").GetInt32(),
                    IsPrimary = m.GetProperty("is_primary").GetBoolean(),
                });
        }
        catch (Exception ex) { AppendLog("Could not read the monitor list: " + ex.Message); }
        return outp;
    }

    /// <summary>Lists window titles so the user can capture a specific window.</summary>
    public async Task<List<WindowEntry>> ListWindowsAsync(string filter = "")
    {
        var outp = new List<WindowEntry>();
        var resp = await _client.CallAsync("list_windows", new { title_filter = filter, visible_only = true });
        if (resp is not { Ok: true }) return outp;
        try
        {
            foreach (var w in resp.Result.GetProperty("windows").EnumerateArray())
                outp.Add(new WindowEntry
                {
                    Hwnd = w.GetProperty("hwnd").GetInt64(),
                    Title = w.GetProperty("title").GetString() ?? "",
                });
        }
        catch (Exception ex) { AppendLog("Could not read the window list: " + ex.Message); }
        return outp;
    }

    public void StopCapture()
    {
        CaptureRunning = false;
        _timer.Stop();
        if (_client.IsRunning)
        {
            try { _client.CallAsync("stop_capture").GetAwaiter().GetResult(); }
            catch (Exception ex) { AppendLog("Stopping capture reported: " + ex.Message); }
        }
        State.Capture = new StatusItem { Name = "Screen capture", Level = StatusLevel.Idle, Detail = "stopped" };
        AppendLog("Screen capture stopped.");
        StateChanged?.Invoke();
    }

    public void SetDetectionFps(double fps)
    {
        _settings.DetectionFps = Math.Clamp(fps, 1.0, 60.0);
        _timer.Interval = TimeSpan.FromMilliseconds(1000.0 / _settings.DetectionFps);
    }

    // ------------------------------------------------------------------
    private async Task TickAsync()
    {
        if (_busy || !CaptureRunning) return;
        _busy = true;
        var sw = Stopwatch.StartNew();
        try
        {
            _frame++;
            // 1) capture + detect + track in the Python service
            var resp = await _client.CallAsync("track_step", new { t = _frame / Math.Max(1.0, _settings.DetectionFps) });
            if (resp is { Ok: true })
            {
                ApplyTrackResult(resp.Result);
                State.Capture = new StatusItem
                {
                    Name = "Screen capture", Level = StatusLevel.Ok,
                    Detail = $"frame {_frame}, {sw.ElapsedMilliseconds} ms",
                };
                State.LastDetectionMs = sw.Elapsed.TotalMilliseconds;
            }
            else
            {
                State.Capture = new StatusItem
                {
                    Name = "Screen capture", Level = StatusLevel.Error,
                    Detail = _client.LastError + " " + _client.LastHint,
                };
            }

            // 2) predict trajectories locally when we have a cue ball and calibration
            FrameTracked?.Invoke();
            var cueBall = Balls.FirstOrDefault(b => b.IsCue);
            if (cueBall != null) CueSpeedSampled?.Invoke(cueBall.Velocity.Length);
            await UpdatePredictionAsync();

            // 3) redraw the overlay
            RenderOverlay();

            _fpsCount++;
            var now = DateTime.UtcNow;
            if ((now - _fpsWindow).TotalSeconds >= 1.0)
            {
                State.DetectionFps = _fpsCount / (now - _fpsWindow).TotalSeconds;
                _fpsWindow = now; _fpsCount = 0;
            }
        }
        catch (Exception ex)
        {
            AppendLog("Detection loop error: " + ex.Message);
            State.Capture = new StatusItem
            {
                Name = "Screen capture", Level = StatusLevel.Error,
                Detail = ex.Message + " - check that the capture region is valid.",
            };
        }
        finally
        {
            _busy = false;
            State.Updated = DateTime.Now;
            RefreshStaticStatus();
            StateChanged?.Invoke();
        }
    }

    private void ApplyTrackResult(System.Text.Json.JsonElement result)
    {
        Balls.Clear();
        State.Warnings.Clear();
        try
        {
            if (result.TryGetProperty("tracks", out var tracks) &&
                tracks.ValueKind == System.Text.Json.JsonValueKind.Array)
            {
                foreach (var t in tracks.EnumerateArray())
                {
                    var info = new DetectedBallInfo
                    {
                        Id = t.GetProperty("id").GetInt32(),
                        BallClass = t.GetProperty("ball_class").GetString() ?? "unknown",
                        Radius = t.GetProperty("radius").GetDouble(),
                        Confidence = t.GetProperty("confidence").GetDouble(),
                        ClassConfidence = t.GetProperty("class_confidence").GetDouble(),
                        IsCue = t.GetProperty("is_cue").GetBoolean(),
                        IsTarget = t.GetProperty("is_target").GetBoolean(),
                        OutlineVisible = t.GetProperty("outline_visible").GetBoolean(),
                        State = t.GetProperty("state").GetString() ?? "tracking",
                    };
                    var c = t.GetProperty("center");
                    info.Center = new Point(c[0].GetDouble(), c[1].GetDouble());
                    var w = t.GetProperty("world_position");
                    info.WorldPosition = new Point(w[0].GetDouble(), w[1].GetDouble());
                    var v = t.GetProperty("velocity");
                    info.Velocity = new Vector(v[0].GetDouble(), v[1].GetDouble());
                    Balls.Add(info);
                }
            }
            State.DetectedBallCount = Balls.Count;

            if (result.TryGetProperty("cue_ball_id", out var cueId) &&
                cueId.ValueKind == System.Text.Json.JsonValueKind.Number)
            {
                State.CueBall = new StatusItem
                {
                    Name = "Cue-ball tracking", Level = StatusLevel.Ok,
                    Detail = $"tracking ball #{cueId.GetInt32()}",
                };
                var cue = Balls.FirstOrDefault(b => b.IsCue);
                if (cue != null)
                {
                    ObservedCuePath.Add(cue.Center);
                    if (ObservedCuePath.Count > 400) ObservedCuePath.RemoveAt(0);
                }
            }
            else
            {
                State.CueBall = new StatusItem
                {
                    Name = "Cue-ball tracking", Level = StatusLevel.Warning,
                    Detail = "No cue ball detected. Click the cue ball on the table to identify it.",
                };
            }

            if (result.TryGetProperty("warnings", out var warns) &&
                warns.ValueKind == System.Text.Json.JsonValueKind.Array)
                foreach (var w in warns.EnumerateArray())
                    State.Warnings.Add(w.GetString() ?? "");
        }
        catch (Exception ex)
        {
            AppendLog("Could not read tracking result: " + ex.Message);
        }
    }

    private async Task UpdatePredictionAsync()
    {
        var cue = Balls.FirstOrDefault(b => b.IsCue);
        if (cue == null || !Calibration.IsComplete)
        {
            State.Physics = new StatusItem
            {
                Name = "Physics engine", Level = cue == null ? StatusLevel.Warning : StatusLevel.Warning,
                Detail = cue == null
                    ? "Waiting for the cue ball before predicting."
                    : "Waiting for table calibration before predicting.",
            };
            return;
        }
        var target = Balls.FirstOrDefault(b => b.IsTarget)
                     ?? Balls.FirstOrDefault(b => !b.IsCue && b.BallClass is "solid" or "stripe" or "eight");
        var pocketIndex = _settings.PocketIndex ?? 0;
        var direction = target != null
            ? new Vector(target.WorldPosition.X - cue.WorldPosition.X,
                         target.WorldPosition.Y - cue.WorldPosition.Y)
            : new Vector(1, 0);
        if (direction.Length < 1e-6) direction = new Vector(1, 0);
        direction.Normalize();

        try
        {
            var payload = new
            {
                balls = Balls.Select(b => new
                {
                    id = b.Id,
                    position = new[] { b.WorldPosition.X, b.WorldPosition.Y },
                    ball_class = b.BallClass,
                }).ToArray(),
                cue_id = cue.Id,
                target_id = target?.Id,
                pocket_index = pocketIndex,
                direction = new[] { direction.X, direction.Y },
                power = _settings.PowerFraction * _settings.InitialSpeedMultiplier,
                spin = new[] { _settings.SpinX, _settings.SpinY },
                shot_type = _settings.ShotType,
            };
            var resp = await _client.CallAsync("predict_shot", payload);
            if (resp is { Ok: true })
            {
                LastPredictionJson = resp.Result.GetRawText();
                State.Physics = new StatusItem
                {
                    Name = "Physics engine", Level = StatusLevel.Ok,
                    Detail = $"simulating ({_settings.ShotType}), speed x{_settings.InitialSpeedMultiplier:F2}",
                };
            }
            else
            {
                State.Physics = new StatusItem
                {
                    Name = "Physics engine", Level = StatusLevel.Error,
                    Detail = _client.LastError + " " + _client.LastHint,
                };
            }
        }
        catch (Exception ex)
        {
            State.Physics = new StatusItem
            {
                Name = "Physics engine", Level = StatusLevel.Error,
                Detail = "Physics simulation failed: " + ex.Message,
            };
            AppendLog("Physics simulation failed: " + ex.Message);
        }
    }

    public void RenderOverlay()
    {
        if (Overlay == null) return;
        var scene = BuildScene();
        OverlayRenderer.Render(Overlay.DrawLayer, scene, Overlay.State);
    }

    private OverlayScene BuildScene()
    {
        var scene = new OverlayScene();
        if (Calibration.Corners is { Count: 4 }) scene.TableCorners = Calibration.Corners.ToList();
        else if (Calibration.RectWidth > 1)
            scene.TableRect = new Rect(Calibration.RectLeft, Calibration.RectTop,
                                       Calibration.RectWidth, Calibration.RectHeight);

        foreach (var p in Calibration.Pockets)
            scene.Pockets.Add(new PocketVisual
            {
                Index = p.Index, Label = p.Label, Center = p.Center, Radius = p.Radius,
                Selected = _settings.PocketIndex == p.Index,
                Calibrating = Overlay?.State.CalibrationInteraction ?? false,
            });

        foreach (var b in Balls)
            scene.Balls.Add(new BallVisual
            {
                Id = b.Id, Center = b.Center, Radius = b.Radius, BallClass = b.BallClass,
                IsCue = b.IsCue, IsTarget = b.IsTarget, OutlineVisible = b.OutlineVisible,
                Confidence = b.Confidence,
            });

        if (ObservedCuePath.Count > 1) scene.ObservedPath = ObservedCuePath.ToList();
        AppendPredictionVisuals(scene);

        // requirement 17: never silently draw a trajectory from unreliable input
        if (Calibration.RectWidth <= 1)
        {
            scene.Banner = "No table calibration. Use Table Calibration (automatic detection or manual corners).";
            scene.BannerIsError = true;
        }
        else if (Balls.All(b => !b.IsCue))
        {
            scene.Banner = "No cue ball detected. Click the cue ball on the table to identify it.";
            scene.BannerIsError = true;
        }
        else if (State.Warnings.Count > 0)
        {
            scene.Banner = string.Join("  ", State.Warnings.Take(2));
            scene.BannerIsError = false;
        }
        return scene;
    }

    private void AppendPredictionVisuals(OverlayScene scene)
    {
        if (string.IsNullOrEmpty(LastPredictionJson) || !Calibration.IsComplete) return;
        try
        {
            using var doc = System.Text.Json.JsonDocument.Parse(LastPredictionJson);
            if (!doc.RootElement.TryGetProperty("prediction", out var pred)) return;
            if (!pred.TryGetProperty("trajectories", out var trajs)) return;

            foreach (var tp in trajs.EnumerateObject())
            {
                var t = tp.Value;
                int ballId = t.GetProperty("ball_id").GetInt32();
                bool isCue = t.GetProperty("is_cue").GetBoolean();
                bool isTarget = t.GetProperty("is_target").GetBoolean();
                var vis = new TrajectoryVisual
                {
                    BallId = ballId, IsCue = isCue, IsTarget = isTarget,
                    Color = OverlayRenderer.TrajectoryColorFor(ballId, isCue, isTarget),
                    Pocketed = t.GetProperty("pocketed").GetBoolean(),
                };
                foreach (var pt in t.GetProperty("points").EnumerateArray())
                {
                    var p = pt[1];
                    vis.Points.Add(WorldToScreen(new Point(p[0].GetDouble(), p[1].GetDouble())));
                }
                if (vis.Points.Count > 1) scene.Trajectories.Add(vis);

                foreach (var m in t.GetProperty("markers").EnumerateArray())
                {
                    string kind = m.GetProperty("kind").GetString() ?? "";
                    var mp = m.GetProperty("position");
                    var mv = new MarkerVisual
                    {
                        Position = WorldToScreen(new Point(mp[0].GetDouble(), mp[1].GetDouble())),
                        Kind = kind,
                        Color = vis.Color,
                    };
                    if (m.TryGetProperty("direction", out var d) &&
                        d.ValueKind == System.Text.Json.JsonValueKind.Array)
                    {
                        // direction is in world units; convert to a screen vector
                        var start = mv.Position;
                        var endWorld = new Point(mp[0].GetDouble() + d[0].GetDouble(),
                                                 mp[1].GetDouble() + d[1].GetDouble());
                        mv.Direction = WorldToScreen(endWorld) - start;
                    }
                    string label = "";
                    if (m.TryGetProperty("label", out var l)) label = l.GetString() ?? "";
                    mv.Label = kind is "pocket_enter" or "pocketed" or "stop" ? label : "";
                    scene.Markers.Add(mv);
                }
            }
        }
        catch (Exception ex)
        {
            AppendLog("Could not render prediction: " + ex.Message);
        }
    }

    /// <summary>Table world units -> screen DIPs, using the current calibration.</summary>
    public Point WorldToScreen(Point world)
    {
        double cx = Calibration.RectLeft + Calibration.RectWidth / 2.0;
        double cy = Calibration.RectTop + Calibration.RectHeight / 2.0;
        double sx = Calibration.RectWidth / Math.Max(1e-6, Calibration.TableWidth);
        double sy = Calibration.RectHeight / Math.Max(1e-6, Calibration.TableHeight);
        return new Point(cx + world.X * sx, cy - world.Y * sy);
    }

    public Point ScreenToWorld(Point screen)
    {
        double cx = Calibration.RectLeft + Calibration.RectWidth / 2.0;
        double cy = Calibration.RectTop + Calibration.RectHeight / 2.0;
        double sx = Calibration.RectWidth / Math.Max(1e-6, Calibration.TableWidth);
        double sy = Calibration.RectHeight / Math.Max(1e-6, Calibration.TableHeight);
        return new Point((screen.X - cx) / Math.Max(1e-6, sx),
                         -(screen.Y - cy) / Math.Max(1e-6, sy));
    }

    public void RefreshStaticStatus()
    {
        State.Overlay = Overlay == null
            ? new StatusItem { Name = "Overlay", Level = StatusLevel.Idle, Detail = "not created" }
            : new StatusItem
            {
                Name = "Overlay",
                Level = Overlay.Visibility == Visibility.Visible ? StatusLevel.Ok : StatusLevel.Idle,
                Detail = Overlay.Visibility == Visibility.Visible
                    ? $"visible, opacity {Overlay.State.OverlayOpacity:F2}, " +
                      (Overlay.State.ClickThrough ? "click-through" : "interactive") +
                      (Overlay.State.Locked ? ", locked" : "")
                    : "hidden",
            };
        State.Table = Calibration.IsComplete
            ? new StatusItem
            {
                Name = "Table detection", Level = StatusLevel.Ok,
                Detail = Calibration.Source == "manual"
                    ? $"manual calibration, {Calibration.Pockets.Count}/6 pockets"
                    : $"automatic, {Calibration.Pockets.Count}/6 pockets",
            }
            : new StatusItem
            {
                Name = "Table detection", Level = StatusLevel.Warning,
                Detail = "Not calibrated. Use Table Calibration.",
            };
        State.Pockets = Calibration.Pockets.Count == 6
            ? new StatusItem { Name = "Pocket detection", Level = StatusLevel.Ok, Detail = "6/6 pockets marked" }
            : new StatusItem
            {
                Name = "Pocket detection", Level = StatusLevel.Warning,
                Detail = $"{Calibration.Pockets.Count}/6 pockets marked - place all six markers P1-P6.",
            };
        State.SimulationSettingsSummary =
            $"power {_settings.PowerFraction:F2} | speed x{_settings.InitialSpeedMultiplier:F2} | " +
            $"friction {_settings.Physics.RollingDeceleration:F3} | " +
            $"cushion {_settings.Physics.EffectiveCushionReflect:F3} | " +
            $"ball-ball {_settings.Physics.BallRestitution:F3} | {_settings.QualityPreset}";
    }

    public void Dispose()
    {
        _timer.Stop();
        _client.Dispose();
    }
}
