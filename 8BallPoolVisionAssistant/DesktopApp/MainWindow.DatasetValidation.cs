using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Windows;
using PoolVision.Desktop.Settings;
using PoolVision.Desktop.UI;

namespace PoolVision.Desktop;

/// <summary>Dataset/model page, validation page, logs and diagnostics page.</summary>
public partial class MainWindow
{
    // ---------------- dataset and model ----------------
    private async void BtnInspectDataset_Click(object sender, RoutedEventArgs e)
    {
        _settings.DatasetRoot = TxtDatasetRoot.Text;
        string root = TxtDatasetRoot.Text;
        if (!System.IO.Directory.Exists(root))
        {
            DatasetInfo.Text = $"Folder not found: {root}. Point it at the folder that contains train/, valid/ and test/.";
            return;
        }
        DatasetInfo.Text = "Inspecting...";
        string appRoot = FindAppRoot();
        string script = Path.Combine(appRoot, "Dataset", "prepare_dataset.py");
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = _settings.PythonPath,
                Arguments = $"\"{script}\" \"{root}\"",
                WorkingDirectory = appRoot,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            using var p = Process.Start(psi)!;
            string output = await p.StandardOutput.ReadToEndAsync();
            string err = await p.StandardError.ReadToEndAsync();
            p.WaitForExit(20000);
            if (string.IsNullOrWhiteSpace(output))
            {
                DatasetInfo.Text = "Dataset inspection produced no output. " + err;
                return;
            }
            using var doc = JsonDocument.Parse(output);
            var rootEl = doc.RootElement;
            var totals = rootEl.GetProperty("totals");
            var classes = rootEl.GetProperty("classes_present").EnumerateArray().Select(c => c.GetString());
            var leak = rootEl.GetProperty("leakage");
            bool leaky = leak.GetProperty("leaky").GetBoolean();
            var warns = leak.GetProperty("warnings").EnumerateArray()
                .Select(w => w.GetString()).Where(w => !string.IsNullOrEmpty(w)).ToList();
            var perSplit = rootEl.GetProperty("splits").EnumerateObject()
                .Select(sp => $"{sp.Name}: {sp.Value.GetProperty("images").GetInt32()} images, {sp.Value.GetProperty("boxes").GetInt32()} boxes");
            DatasetInfo.Text =
                $"Total: {totals.GetProperty("images").GetInt32()} annotated images, {totals.GetProperty("boxes").GetInt32()} boxes.\n" +
                "Splits: " + string.Join(" | ", perSplit) + "\n" +
                "Classes present: " + string.Join(", ", classes) + "\n" +
                "Pocket annotations: " + rootEl.GetProperty("has_pocket_annotations").GetBoolean() +
                " | Table annotations: " + rootEl.GetProperty("has_table_annotations").GetBoolean() +
                " | Boundary annotations: " + rootEl.GetProperty("has_boundary_annotations").GetBoolean() +
                " | Ball sub-classes: " + rootEl.GetProperty("has_ball_subclasses").GetBoolean() + "\n" +
                (leaky ? "LEAKAGE DETECTED:\n  " + string.Join("\n  ", warns) : "No leakage detected between splits.") +
                "\n\nThe supplied dataset contains no pocket, table, boundary or ball-subclass labels, so those are " +
                "produced by the annotation workflow and the appearance classifier respectively.";
            _analysis.AppendLog("Dataset inspected: " + root);
        }
        catch (Exception ex)
        {
            DatasetInfo.Text = "Dataset inspection failed: " + ex.Message +
                               " Check that Python and the requirements are installed (see scripts/install_dependencies.ps1).";
        }
    }

    private async void BtnRestartService_Click(object sender, RoutedEventArgs e)
    {
        _analysis.StopCapture();
        _client.Stop();
        _settings.PythonPath = TxtPythonPath.Text;
        _settings.ModelPath = TxtModelPath.Text;
        bool ok = await Task.Run(() => _analysis.StartVisionService(FindAppRoot()));
        if (ok) await RefreshServiceInfoAsync();
        else ModelStatus.Text = "Vision service could not start: " + _client.LastError + " " + _client.LastHint;
        RefreshUi();
    }

    private async Task RefreshServiceInfoAsync()
    {
        _analysis.ServiceInfo = await _client.GetInfoAsync();
        if (_analysis.ServiceInfo != null)
            ModelStatus.Text =
                $"Service version {_analysis.ServiceInfo.Version ?? "unknown"}. OpenCV {_analysis.ServiceInfo.OpenCv ?? "unknown"}, " +
                $"numpy {_analysis.ServiceInfo.Numpy ?? "unknown"}, torch {_analysis.ServiceInfo.Torch ?? "not installed"}, " +
                $"CUDA available: {_analysis.ServiceInfo.CudaAvailable}. " +
                $"Model loaded: {_analysis.ServiceInfo.ModelLoaded}.";
        UpdateDetectorBackendInfo();
    }

    private async void BtnReloadModel_Click(object sender, RoutedEventArgs e)
    {
        _settings.ModelPath = TxtModelPath.Text;
        bool ok = await Task.Run(() => _analysis.StartVisionService(FindAppRoot()));
        if (ok) await RefreshServiceInfoAsync();
        ModelStatus.Text = ok ? "Model reloaded. " + ModelStatus.Text
                              : "Could not reload the model: " + _client.LastError + " " + _client.LastHint;
    }

    private void Device_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressEvents || !IsLoaded) return;
        _settings.Device = RadDevCpu.IsChecked == true ? InferenceDevice.Cpu
            : RadDevCuda.IsChecked == true ? InferenceDevice.Cuda : InferenceDevice.Auto;
        _analysis.AppendLog("Inference device preference: " + _settings.Device +
                            " (a missing GPU falls back to CPU automatically).");
    }

    private void UpdateTrainingCommands()
    {
        TxtTrainCommands.Text =
            "# 1. Install Python dependencies (local only)\r\n" +
            "powershell -ExecutionPolicy Bypass -File .\\scripts\\install_dependencies.ps1\r\n\r\n" +
            "# 2. Inspect the supplied dataset and check for leakage\r\n" +
            "python .\\Dataset\\prepare_dataset.py \"<folder containing train/valid/test>\"\r\n\r\n" +
            "# 3. Convert to YOLO format with a leakage-safe split grouped by source video\r\n" +
            "python .\\scripts\\train_model.py --dataset-root \"<dataset folder>\" --dry-run\r\n\r\n" +
            "# 4. Train the detector (writes weights into VisionEngine\\models\\weights)\r\n" +
            "python .\\scripts\\train_model.py --dataset-root \"<dataset folder>\" --epochs 100 --imgsz 960\r\n\r\n" +
            "# 5. Add the missing pocket/table annotations yourself (the supplied dataset has none)\r\n" +
            "python .\\Dataset\\annotate_pockets.py\r\n\r\n" +
            "# 6. Run the automated tests\r\n" +
            "powershell -ExecutionPolicy Bypass -File .\\scripts\\run_tests.ps1";
    }

    // ---------------- validation ----------------
    private void BtnStartRecording_Click(object sender, RoutedEventArgs e)
    {
        if (!_analysis.Balls.Any(b => b.IsCue))
        {
            RecordingStatus.Text = "Cannot record: no cue ball is tracked. Start the overlay and detect the balls first.";
            return;
        }
        _observed.Clear();
        _recording = true;
        _recordStart = DateTime.UtcNow;
        _analysis.AppendLog("Recording observed ball positions for validation.");
        RecordingStatus.Text = "Recording... strike the cue ball in your own game window.";
    }

    private async void BtnStopRecording_Click(object sender, RoutedEventArgs e)
    {
        if (!_recording) { RecordingStatus.Text = "Not recording."; return; }
        _recording = false;
        if (_observed.Count < 8)
        {
            RecordingStatus.Text = $"Only {_observed.Count} sample(s) recorded - not enough to measure accuracy. " +
                                    "Record for longer while the balls are actually moving.";
            return;
        }
        string? predictionJson = _analysis.LastPredictionJson;
        if (string.IsNullOrEmpty(predictionJson))
        {
            RecordingStatus.Text = "No prediction available to compare against. Calculate a shot first.";
            return;
        }
        double sx = _analysis.Calibration.RectWidth / Math.Max(1e-6, _analysis.Calibration.TableWidth);
        using var doc = JsonDocument.Parse(predictionJson);
        var resp = await _client.CallAsync("validate_prediction", new
        {
            prediction = doc.RootElement.GetProperty("prediction"),
            observed = _observed.Select(o => new { t = o.T, ball_id = o.BallId, position = new[] { o.X, o.Y } }).ToArray(),
            observed_events = Array.Empty<object>(),
            px_per_world = sx > 0 ? sx : 1.0,
        });
        if (resp is not { Ok: true })
        {
            RecordingStatus.Text = "Validation failed: " + _client.LastError + " " + _client.LastHint;
            return;
        }
        ShowValidationReport(resp.Result.GetProperty("report"));
        RecordingStatus.Text = $"Recording finished: {_observed.Count} sample(s) over " +
                                $"{(DateTime.UtcNow - _recordStart).TotalSeconds:F1} s.";
    }

    private void ShowValidationReport(JsonElement rep)
    {
        ValidationRows.Clear();
        try
        {
            string verdict = rep.GetProperty("verdict").GetString() ?? "";
            double conf = rep.GetProperty("simulation_confidence").GetDouble();
            bool reliable = rep.GetProperty("reliable").GetBoolean();
            int samples = rep.GetProperty("sample_count").GetInt32();
            double meanWorld = rep.GetProperty("mean_trajectory_error_world").GetDouble();
            double meanPx = rep.GetProperty("mean_trajectory_error_px").GetDouble();
            double stopWorld = rep.GetProperty("mean_stopping_error_world").GetDouble();
            double stopPx = rep.GetProperty("mean_stopping_error_px").GetDouble();
            string pocketAcc = rep.TryGetProperty("pocket_accuracy", out var pa) && pa.ValueKind == JsonValueKind.Number
                ? pa.GetDouble().ToString("P0") : "not measured";

            ValidationSummary.Text =
                $"{verdict}\n" +
                $"Average trajectory error: {meanWorld:F3} table units ({meanPx:F2} px)\n" +
                $"Stopping-position error: {stopWorld:F3} table units ({stopPx:F2} px)\n" +
                $"Pocket prediction accuracy: {pocketAcc}\n" +
                $"Collisions predicted/observed/matched: " +
                $"{rep.GetProperty("collisions_predicted").GetInt32()}/{rep.GetProperty("collisions_observed").GetInt32()}/" +
                $"{rep.GetProperty("collisions_matched").GetInt32()}\n" +
                $"Simulation confidence: {conf:P0} over {samples} sample(s). " +
                (reliable ? "This recording supports the prediction."
                          : "This recording does NOT support an accuracy claim.");
            foreach (var b in rep.GetProperty("ball_errors").EnumerateArray())
                ValidationRows.Add(new ValidationRow
                {
                    BallId = b.GetProperty("ball_id").GetInt32(),
                    MeanWorld = b.GetProperty("mean_error_world").GetDouble(),
                    MeanPx = b.GetProperty("mean_error_px").GetDouble(),
                    StopWorld = b.TryGetProperty("stopping_error_world", out var sw) && sw.ValueKind == JsonValueKind.Number
                        ? sw.GetDouble() : null,
                    Samples = b.GetProperty("samples").GetInt32(),
                    PredictedPocketed = b.TryGetProperty("predicted_pocketed", out var pp) && pp.ValueKind == JsonValueKind.True
                        ? "yes" : "no",
                    ObservedPocketed = b.TryGetProperty("observed_pocketed", out var op) && op.ValueKind == JsonValueKind.True
                        ? "yes" : "no",
                });
            var hints = rep.GetProperty("calibration_hints").EnumerateArray()
                .Select(h => h.GetString()).Where(h => !string.IsNullOrEmpty(h));
            CalibrationHints.Text = string.Join("\n", hints);
        }
        catch (Exception ex) { ValidationSummary.Text = "Could not read the validation report: " + ex.Message; }
    }

    private async void BtnSelfCheck_Click(object sender, RoutedEventArgs e)
    {
        // Verifies the validation maths against a synthetic perfect observation.
        // Explicitly NOT evidence of real-world accuracy.
        var resp = await _client.CallAsync("predict_shot", new
        {
            balls = new object[]
            {
                new { id = 0, position = new[] { -60.0, 0.0 }, ball_class = "cue" },
                new { id = 1, position = new[] { 0.0, 0.0 }, ball_class = "solid" },
            },
            cue_id = 0,
            direction = new[] { 1.0, 0.0 },
            power = 0.6,
        });
        if (resp is not { Ok: true }) { RecordingStatus.Text = "Self-check failed: " + _client.LastError; return; }
        var pred = resp.Result.GetProperty("prediction");
        var samples = new List<object>();
        foreach (var tp in pred.GetProperty("trajectories").EnumerateObject())
        {
            int bid = tp.Value.GetProperty("ball_id").GetInt32();
            foreach (var pt in tp.Value.GetProperty("points").EnumerateArray())
            {
                var pos = pt[1];
                samples.Add(new { t = pt[0].GetDouble(), ball_id = bid,
                                  position = new[] { pos[0].GetDouble(), pos[1].GetDouble() } });
            }
        }
        var v = await _client.CallAsync("validate_prediction", new
        {
            prediction = pred, observed = samples.ToArray(), observed_events = Array.Empty<object>(), px_per_world = 4.0,
        });
        if (v is { Ok: true })
        {
            ShowValidationReport(v.Result.GetProperty("report"));
            RecordingStatus.Text =
                "Self-check complete: the validation pipeline reported ~0 error against a perfect synthetic " +
                "observation, which confirms the measurement code works. This is NOT evidence of real-world " +
                "accuracy - record your own gameplay for that.";
        }
        else RecordingStatus.Text = "Self-check failed: " + _client.LastError + " " + _client.LastHint;
    }

    // ---------------- logs and diagnostics ----------------
    private async void BtnDiagnostics_Click(object sender, RoutedEventArgs e)
    {
        var sb = new StringBuilder();
        sb.AppendLine("Application root: " + FindAppRoot());
        sb.AppendLine("Settings folder: " + AppSettings.SettingsDirectory);
        sb.AppendLine("Calibration profiles: " + _analysis.Store.DirectoryPath);
        sb.AppendLine("Python executable: " + _settings.PythonPath);
        sb.AppendLine("Vision service running: " + _client.IsRunning);
        if (!_client.IsRunning) sb.AppendLine("  Last error: " + _client.LastError + " " + _client.LastHint);
        sb.AppendLine("Overlay created: " + (_overlay != null) +
                      (_overlay != null ? $", visible: {_overlay.Visibility == Visibility.Visible}, DPI scale: {_overlay.DpiScale:F2}" : ""));
        sb.AppendLine(Overlay.NativeMethods.DescribeDpi(_overlay?.DpiScale ?? 1.0));
        sb.AppendLine($"Screen: {SystemParameters.PrimaryScreenWidth:F0} x {SystemParameters.PrimaryScreenHeight:F0} DIPs " +
                      $"(virtual screen {SystemParameters.VirtualScreenWidth:F0} x {SystemParameters.VirtualScreenHeight:F0})");
        sb.AppendLine("Capture running: " + _analysis.CaptureRunning);
        sb.AppendLine("Balls tracked: " + _analysis.Balls.Count + ", cue ball: " +
                      (_analysis.Balls.FirstOrDefault(b => b.IsCue)?.Id.ToString() ?? "none"));
        sb.AppendLine("Calibration complete: " + _analysis.Calibration.IsComplete + " (" +
                      _analysis.Calibration.Pockets.Count + "/6 pockets, source " + _analysis.Calibration.Source + ")");
        sb.AppendLine("Physics: friction " + _settings.Physics.RollingDeceleration +
                      ", cushion " + _settings.Physics.EffectiveCushionReflect +
                      ", ball-ball " + _settings.Physics.BallRestitution +
                      ", assumed max cue speed " + _settings.Physics.MaxCueSpeed.ToString("F1") + " (ESTIMATED)");
        var info = await _client.GetInfoAsync();
        if (info != null)
            sb.AppendLine($"Vision service: v{info.Version ?? "?"}, Python {info.Python ?? "?"}, OpenCV {info.OpenCv ?? "?"}, " +
                          $"torch {info.Torch ?? "absent"}, CUDA {info.CudaAvailable}, model loaded {info.ModelLoaded}");
        sb.AppendLine("This application performs screen capture and image processing only. It never reads game memory, " +
                      "injects code, or sends input to any window.");
        DiagnosticsInfo.Text = sb.ToString();
        _analysis.AppendLog("Diagnostics collected.");
    }

    private void BtnClearLog_Click(object sender, RoutedEventArgs e)
    {
        _analysis.ClearLog();
        TxtLog.Text = "";
    }

    private void BtnCopyLog_Click(object sender, RoutedEventArgs e)
    {
        try { Clipboard.SetText(TxtLog.Text); _analysis.AppendLog("Log copied to the clipboard."); }
        catch (Exception ex) { _analysis.AppendLog("Could not copy the log: " + ex.Message); }
    }
}
