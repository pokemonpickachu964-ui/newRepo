using System.Collections.ObjectModel;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;
using PoolVision.Desktop.Overlay;
using PoolVision.Desktop.Services;
using PoolVision.Desktop.Settings;
using PoolVision.Desktop.UI;
using PoolVision.Physics.BallPhysics;
using PoolVision.VisionBridge;

namespace PoolVision.Desktop;

public partial class MainWindow : Window
{
    private readonly AppSettings _settings;
    private readonly VisionServiceClient _client;
    private readonly AnalysisService _analysis;
    private readonly DispatcherTimer _uiTimer;
    private OverlayWindow? _overlay;
    private int _wizardStep = 1;
    private bool _suppressEvents;
    private bool _recording;
    private readonly List<ObservedSampleRow> _observed = new();
    private DateTime _recordStart;
    private readonly List<double> _observedSpeedSamples = new();
    private bool _measuringObservedSpeed;
    private string? _lastDetectionJson;
    private int? _selectedBallId;
    private bool _pickingCorners;
    private bool _placingPockets;
    private bool _selectingBall;
    private bool _addingManualBall;

    private sealed class ObservedSampleRow
    {
        public double T { get; set; }
        public int BallId { get; set; }
        public double X { get; set; }
        public double Y { get; set; }
    }

    public ObservableCollection<StatusRow> StatusRows { get; } = new();
    public ObservableCollection<BallRow> BallRows { get; } = new();
    public ObservableCollection<PocketRow> PocketRows { get; } = new();
    public ObservableCollection<ValidationRow> ValidationRows { get; } = new();

    public MainWindow()
    {
        InitializeComponent();
        _settings = AppSettings.Load();
        Width = Math.Max(900, _settings.WindowWidth);
        Height = Math.Max(620, _settings.WindowHeight);
        _client = new VisionServiceClient();
        _analysis = new AnalysisService(_settings, _client);
        _analysis.StateChanged += OnStateChanged;
        _analysis.Logged += OnLogged;
        _analysis.FrameTracked += RecordObservedPositions;
        _analysis.CueSpeedSampled += RecordObservedSpeed;

        StatusList.ItemsSource = StatusRows;
        BallGrid.ItemsSource = BallRows;
        PocketGrid.ItemsSource = PocketRows;
        ValidationGrid.ItemsSource = ValidationRows;
        TxtDatasetRoot.Text = _settings.DatasetRoot;
        TxtPythonPath.Text = _settings.PythonPath;
        TxtModelPath.Text = _settings.ModelPath;
        TxtProfileName.Text = _settings.CalibrationProfile;
        SliderFps.Value = _settings.DetectionFps;
        SliderOpacity.Value = _settings.OverlayOpacity;
        SliderPower.Value = _settings.PowerFraction;
        SliderSpeedMult.Value = _settings.InitialSpeedMultiplier;
        SliderFriction.Value = _settings.Physics.RollingDeceleration;
        SliderCushion.Value = _settings.Physics.CushionNormalReflect;
        SliderBallRest.Value = _settings.Physics.BallRestitution;
        ChkCustomCushion.IsChecked = _settings.Physics.UseCustomCushionReflect;
        ChkEnableSpin.IsChecked = _settings.Physics.EnableSpin;
        SliderSpinScale.Value = _settings.Physics.MaxCueSpin;
        ChkTopmost.IsChecked = _settings.OverlayTopmost;
        ChkClickThrough.IsChecked = _settings.ClickThrough;
        ChkLocked.IsChecked = _settings.OverlayLocked;
        ChkShowCueOutline.IsChecked = _settings.ShowCueOutline;
        ChkShowTable.IsChecked = _settings.ShowTable;
        ChkShowPockets.IsChecked = _settings.ShowPockets;
        ChkShowBalls.IsChecked = _settings.ShowBalls;
        ChkShowTrajectories.IsChecked = _settings.ShowTrajectories;
        ChkShowMarkers.IsChecked = _settings.ShowMarkers;

        _suppressEvents = true;
        RadAutoMode.IsChecked = _settings.Mode == DetectionMode.Automatic;
        RadManualMode.IsChecked = _settings.Mode == DetectionMode.Manual;
        RadSpeedLow.IsChecked = _settings.SpeedPreset == PhysicsPresets.Low;
        RadSpeedMedium.IsChecked = _settings.SpeedPreset == PhysicsPresets.Medium;
        RadSpeedHigh.IsChecked = _settings.SpeedPreset == PhysicsPresets.High;
        RadQualityBalanced.IsChecked = _settings.QualityPreset == PhysicsPresets.Balanced;
        RadQualityHigh.IsChecked = _settings.QualityPreset == PhysicsPresets.HighAccuracy;
        RadQualityMax.IsChecked = _settings.QualityPreset == PhysicsPresets.MaximumDetail;
        RadShotDirect.IsChecked = _settings.ShotType == "direct";
        RadShotBank.IsChecked = _settings.ShotType == "bank";
        RadShotCombination.IsChecked = _settings.ShotType == "combination";
        RadShotTrick.IsChecked = _settings.ShotType == "trick";
        RadShotAuto.IsChecked = _settings.ShotType == "automatic";
        RadDevCpu.IsChecked = _settings.Device == InferenceDevice.Cpu;
        RadDevCuda.IsChecked = _settings.Device == InferenceDevice.Cuda;
        RadDevAuto.IsChecked = _settings.Device == InferenceDevice.Auto;
        _suppressEvents = false;

        UpdateProvenance();
        UpdateTrainingCommands();
        UpdateQualityInfo();
        UpdateSpeedPresetInfo();
        RefreshProfileList();
        RefreshPocketGrid();
        UpdateWizardUi();

        _uiTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(400) };
        _uiTimer.Tick += (_, _) => RefreshUi();
        _uiTimer.Start();

        Loaded += OnWindowLoaded;
        Closing += OnWindowClosing;
    }

    private async void OnWindowLoaded(object sender, RoutedEventArgs e)
    {
        string appRoot = FindAppRoot();
        _analysis.AppendLog("Application root: " + appRoot);
        bool ok = await Task.Run(() => _analysis.StartVisionService(appRoot));
        _analysis.AppendLog(ok ? "Ready. Start the overlay to begin." : "Vision service unavailable.");
        if (ok) _analysis.ServiceInfo = await _client.GetInfoAsync();
        RefreshUi();
    }

    private static string FindAppRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int i = 0; i < 8 && dir != null; i++)
        {
            if (Directory.Exists(Path.Combine(dir.FullName, "VisionEngine")) &&
                Directory.Exists(Path.Combine(dir.FullName, "PhysicsEngine")))
                return dir.FullName;
            dir = dir.Parent;
        }
        return AppContext.BaseDirectory;
    }

    private void OnWindowClosing(object? sender, System.ComponentModel.CancelEventArgs e)
    {
        _uiTimer.Stop();
        _settings.WindowWidth = (int)Width;
        _settings.WindowHeight = (int)Height;
        _settings.OverlayOpacity = SliderOpacity.Value;
        _settings.DetectionFps = SliderFps.Value;
        _settings.PythonPath = TxtPythonPath.Text;
        _settings.ModelPath = TxtModelPath.Text;
        _settings.DatasetRoot = TxtDatasetRoot.Text;
        _settings.CalibrationProfile = TxtProfileName.Text;
        _settings.Save(out _);
        _analysis.Dispose();
        _overlay?.Close();
    }

    // ---------------- navigation and refresh ----------------
    private void NavList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsLoaded) return;
        var tag = (NavList.SelectedItem as ListBoxItem)?.Tag as string ?? "dashboard";
        foreach (var p in new[] { PageDashboard, PageOverlay, PageCalibration, PageBallDetection,
                                 PageShot, PagePhysics, PageDataset, PageValidation, PageLogs })
            p.Visibility = Visibility.Collapsed;
        switch (tag)
        {
            case "dashboard": PageDashboard.Visibility = Visibility.Visible; break;
            case "overlay": PageOverlay.Visibility = Visibility.Visible; break;
            case "calibration": PageCalibration.Visibility = Visibility.Visible; break;
            case "balldetection": PageBallDetection.Visibility = Visibility.Visible; break;
            case "shot": PageShot.Visibility = Visibility.Visible; RefreshTargetBallList(); break;
            case "physics": PagePhysics.Visibility = Visibility.Visible; break;
            case "dataset": PageDataset.Visibility = Visibility.Visible; break;
            case "validation": PageValidation.Visibility = Visibility.Visible; break;
            case "logs": PageLogs.Visibility = Visibility.Visible; UpdateLogBox(); break;
        }
    }

    private void OnStateChanged() => Dispatcher.BeginInvoke(RefreshUi);
    private void OnLogged(string msg) => Dispatcher.BeginInvoke(UpdateLogBox);

    private void RefreshUi()
    {
        var s = _analysis.State;
        StatusRows.Clear();
        foreach (var item in new[] { s.Overlay, s.Capture, s.VisionService, s.Table, s.CueBall, s.Pockets, s.Physics })
            StatusRows.Add(new StatusRow { Name = item.Name, Detail = item.Detail, Brush = StatusRow.BrushFor(item.Level) });

        DashBallCount.Text = $"Detected balls: {s.DetectedBallCount}";
        DashFps.Text = $"Detection FPS: {s.DetectionFps:F1} (target {_settings.DetectionFps:F0})";
        DashSimSettings.Text = "Simulation settings: " + s.SimulationSettingsSummary;
        DashTiming.Text = $"Last detection: {s.LastDetectionMs:F0} ms";
        DashWarnings.Text = s.Warnings.Count > 0 ? string.Join("\n", s.Warnings) : "";

        RefreshBallGrid();
        UpdateCalibrationStatus();
        UpdateDetectorBackendInfo();
    }

    private void RefreshBallGrid()
    {
        BallRows.Clear();
        foreach (var b in _analysis.Balls)
            BallRows.Add(new BallRow
            {
                Id = b.Id, BallClass = b.BallClass, CenterX = b.Center.X, CenterY = b.Center.Y,
                WorldX = b.WorldPosition.X, WorldY = b.WorldPosition.Y, Radius = b.Radius,
                Confidence = b.Confidence, Speed = b.Velocity.Length, State = b.State,
                Role = b.IsCue ? "CUE" : (b.IsTarget ? "TARGET" : "-"),
            });
        var cue = _analysis.Balls.FirstOrDefault(x => x.IsCue);
        BallDetectionStatus.Text = _analysis.Balls.Count == 0
            ? "No balls detected yet. Start the overlay and make sure the table is calibrated."
            : $"{_analysis.Balls.Count} ball(s) tracked. Cue ball: " + (cue != null ? $"#{cue.Id}" : "not detected") + ".";
    }

    private void UpdateCalibrationStatus()
    {
        var c = _analysis.Calibration;
        CalibrationStatus.Text = c.IsComplete
            ? $"Calibration: {c.Source}. Area {c.RectWidth:F0} x {c.RectHeight:F0} px at ({c.RectLeft:F0}, {c.RectTop:F0}). " +
              $"Pockets marked: {c.Pockets.Count}/6. Table size {c.TableWidth:F1} x {c.TableHeight:F1} world units."
            : $"Calibration: incomplete ({c.Pockets.Count}/6 pockets). Use automatic detection or manual calibration. {c.Notes}";
    }

    private void UpdateDetectorBackendInfo()
    {
        var info = _analysis.ServiceInfo;
        DetectorBackendInfo.Text = info == null
            ? "Vision service information unavailable."
            : $"Detection backend: {(info.ModelLoaded ? "YOLO model (trained)" : "classical OpenCV (no trained model loaded)")}\n" +
              $"Python {info.Python}, OpenCV {info.OpenCv}, numpy {info.Numpy}, torch {info.Torch ?? "not installed"}, " +
              $"CUDA available: {info.CudaAvailable}\nBalls currently tracked: {info.TrackedBalls}.";
    }

    private void UpdateLogBox()
    {
        TxtLog.Text = string.Join("\n", _analysis.Log);
        TxtLog.ScrollToEnd();
    }

    private void BtnResetAll_Click(object sender, RoutedEventArgs e)
    {
        _analysis.Calibration.Reset();
        _analysis.ObservedCuePath.Clear();
        _observed.Clear();
        _analysis.AppendLog("Calibration and observed paths reset.");
        RefreshPocketGrid();
        RefreshUi();
    }
}
