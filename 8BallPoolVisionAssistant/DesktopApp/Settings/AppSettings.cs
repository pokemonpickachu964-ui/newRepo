using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using PoolVision.Physics.BallPhysics;

namespace PoolVision.Desktop.Settings;

public enum DetectionMode { Automatic, Manual }
public enum InferenceDevice { Auto, Cpu, Cuda }

/// <summary>
/// Persisted application settings. Stored as JSON under the local application
/// data folder; no cloud services are involved.
/// </summary>
public sealed class AppSettings
{
    // ---- overlay ----
    public bool OverlayEnabled { get; set; } = false;
    public bool OverlayVisible { get; set; } = true;
    public bool OverlayTopmost { get; set; } = true;
    public bool OverlayLocked { get; set; } = false;
    public bool ClickThrough { get; set; } = true;
    public double OverlayOpacity { get; set; } = 1.0;
    public bool ShowCueOutline { get; set; } = true;
    public bool ShowTable { get; set; } = true;
    public bool ShowPockets { get; set; } = true;
    public bool ShowBalls { get; set; } = true;
    public bool ShowTrajectories { get; set; } = true;
    public bool ShowMarkers { get; set; } = true;

    // ---- capture / detection ----
    public double DetectionFps { get; set; } = 12.0;
    public DetectionMode Mode { get; set; } = DetectionMode.Automatic;
    public InferenceDevice Device { get; set; } = InferenceDevice.Auto;
    public double MinDetectionConfidence { get; set; } = 0.35;
    public bool UseTrainedModel { get; set; } = true;
    public string ModelPath { get; set; } = "";

    // ---- physics ----
    /// <summary>
    /// SIMULATION's assumed initial cue-ball speed multiplier. This does NOT
    /// change the actual game speed.
    /// </summary>
    public double InitialSpeedMultiplier { get; set; } = 1.0;
    public double PowerFraction { get; set; } = 0.6;
    public double SpinX { get; set; } = 0.0;
    public double SpinY { get; set; } = 0.0;
    public string SpeedPreset { get; set; } = PhysicsPresets.Medium;
    public string QualityPreset { get; set; } = PhysicsPresets.Balanced;
    public PhysicsParams Physics { get; set; } = new();

    // ---- shot ----
    public string ShotType { get; set; } = "automatic";
    public int? TargetBallId { get; set; }
    public int? PocketIndex { get; set; }

    // ---- misc ----
    public string PythonPath { get; set; } = "python";
    // capture source: screen | monitor | window | region
    public string CaptureSource { get; set; } = "screen";
    public int CaptureMonitorIndex { get; set; } = 0;
    public string CaptureWindowTitle { get; set; } = "";
    public int CaptureRegionLeft { get; set; }
    public int CaptureRegionTop { get; set; }
    public int CaptureRegionWidth { get; set; }
    public int CaptureRegionHeight { get; set; }
    public string CalibrationProfile { get; set; } = "default";
    public string DatasetRoot { get; set; } = "";
    public int WindowWidth { get; set; } = 1180;
    public int WindowHeight { get; set; } = 780;

    public static string SettingsDirectory =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                     "8BallPoolVisionAssistant");

    private static string SettingsPath => Path.Combine(SettingsDirectory, "settings.json");

    public static AppSettings Load()
    {
        try
        {
            if (File.Exists(SettingsPath))
            {
                var s = JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(SettingsPath), Opts);
                if (s != null) return s;
            }
        }
        catch (Exception) { /* fall through to defaults */ }
        return new AppSettings();
    }

    public bool Save(out string error)
    {
        error = "";
        try
        {
            Directory.CreateDirectory(SettingsDirectory);
            File.WriteAllText(SettingsPath, JsonSerializer.Serialize(this, Opts));
            return true;
        }
        catch (Exception ex) { error = ex.Message; return false; }
    }

    public static readonly JsonSerializerOptions Opts = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
        Converters = { new JsonStringEnumConverter() },
    };
}
