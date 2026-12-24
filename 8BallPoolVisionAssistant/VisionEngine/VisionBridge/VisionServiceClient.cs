using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace PoolVision.VisionBridge;

public sealed class ServiceResponse
{
    [JsonPropertyName("id")] public int? Id { get; set; }
    [JsonPropertyName("ok")] public bool Ok { get; set; }
    [JsonPropertyName("result")] public JsonElement Result { get; set; }
    [JsonPropertyName("error")] public string? Error { get; set; }
    [JsonPropertyName("hint")] public string? Hint { get; set; }
    [JsonPropertyName("trace")] public string? Trace { get; set; }
}

public sealed class ServiceInfo
{
    [JsonPropertyName("service")] public string? Service { get; set; }
    [JsonPropertyName("version")] public string? Version { get; set; }
    [JsonPropertyName("python")] public string? Python { get; set; }
    [JsonPropertyName("opencv")] public string? OpenCv { get; set; }
    [JsonPropertyName("numpy")] public string? Numpy { get; set; }
    [JsonPropertyName("torch")] public string? Torch { get; set; }
    [JsonPropertyName("cuda_available")] public bool CudaAvailable { get; set; }
    [JsonPropertyName("model_loaded")] public bool ModelLoaded { get; set; }
    [JsonPropertyName("calibration_complete")] public bool CalibrationComplete { get; set; }
    [JsonPropertyName("tracked_balls")] public int TrackedBalls { get; set; }
    [JsonPropertyName("cue_ball_id")] public int? CueBallId { get; set; }
    [JsonPropertyName("manual_calibration_active")] public bool ManualCalibrationActive { get; set; }
}

/// <summary>
/// Managed client for the local Python vision service. The service runs as a
/// child process and speaks newline-delimited JSON over stdin/stdout - there is no
/// network port, no external server and no cloud dependency.
/// </summary>
public sealed class VisionServiceClient : IDisposable
{
    private Process? _process;
    private readonly SemaphoreSlim _lock = new(1, 1);
    private int _nextId = 1;
    private bool _ready;

    public string PythonPath { get; set; } = "python";
    public string WorkingDirectory { get; set; } = "";
    public string ProfileDirectory { get; set; } = "";
    public string LastError { get; private set; } = "";
    public string LastHint { get; private set; } = "";
    public bool IsRunning => _process is { HasExited: false } && _ready;
    public event Action<string>? Log;

    /// <summary>Start the service and wait for its ready banner.</summary>
    public bool Start(string? appRoot = null)
    {
        try
        {
            if (appRoot != null) WorkingDirectory = appRoot;
            var psi = new ProcessStartInfo
            {
                FileName = PythonPath,
                Arguments = "-u -m VisionEngine.service.vision_service" +
                            (string.IsNullOrEmpty(ProfileDirectory) ? "" : $" --profile-dir \"{ProfileDirectory}\""),
                WorkingDirectory = WorkingDirectory,
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardInputEncoding = Encoding.UTF8,
            };
            psi.Environment["PYTHONPATH"] = WorkingDirectory;
            psi.Environment["PYTHONIOENCODING"] = "utf-8";

            _process = Process.Start(psi);
            if (_process == null)
            {
                LastError = "The Python vision service could not be started.";
                LastHint = "Check the Python path in Dataset and Model settings.";
                return false;
            }
            _process.ErrorDataReceived += (_, e) => { if (!string.IsNullOrEmpty(e.Data)) Log?.Invoke("[python] " + e.Data); };
            _process.BeginErrorReadLine();

            // wait for the ready banner
            var line = _process.StandardOutput.ReadLine();
            if (line == null)
            {
                LastError = "The vision service exited before becoming ready.";
                LastHint = "Install the Python dependencies: pip install -r requirements.txt";
                return false;
            }
            using var doc = JsonDocument.Parse(line);
            if (!doc.RootElement.TryGetProperty("event", out var ev) || ev.GetString() != "ready")
            {
                LastError = "Unexpected first message from the vision service: " + line;
                return false;
            }
            _ready = true;
            Log?.Invoke("Vision service ready.");
            return true;
        }
        catch (Exception ex)
        {
            LastError = "Failed to start the vision service: " + ex.Message;
            LastHint = "Verify Python is installed and on PATH, and that requirements.txt " +
                       "dependencies are installed (scripts/install_dependencies.ps1).";
            return false;
        }
    }

    public async Task<ServiceResponse?> CallAsync(string command, object? payload = null,
                                                  CancellationToken ct = default)
    {
        if (!IsRunning)
        {
            LastError = "The vision service is not running.";
            LastHint = "Start the overlay or press Restart service in Logs and Diagnostics.";
            return null;
        }
        await _lock.WaitAsync(ct);
        try
        {
            int id = _nextId++;
            var request = new Dictionary<string, object?> { ["id"] = id, ["command"] = command };
            if (payload != null)
                foreach (var prop in payload.GetType().GetProperties())
                    request[prop.Name] = prop.GetValue(payload);

            string json = JsonSerializer.Serialize(request, JsonOptions.Default);
            await _process!.StandardInput.WriteLineAsync(json.AsMemory(), ct);
            await _process.StandardInput.FlushAsync();

            string? line = await _process.StandardOutput.ReadLineAsync(ct);
            if (line == null)
            {
                LastError = "The vision service stopped responding.";
                LastHint = "Restart the service from Logs and Diagnostics.";
                _ready = false;
                return null;
            }
            var resp = JsonSerializer.Deserialize<ServiceResponse>(line, JsonOptions.Default);
            if (resp != null && !resp.Ok)
            {
                LastError = resp.Error ?? "Unknown service error.";
                LastHint = resp.Hint ?? "";
            }
            return resp;
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception ex)
        {
            LastError = "Vision service call failed: " + ex.Message;
            LastHint = "Restart the vision service from Logs and Diagnostics.";
            return null;
        }
        finally { _lock.Release(); }
    }

    public async Task<ServiceInfo?> GetInfoAsync(CancellationToken ct = default)
    {
        var r = await CallAsync("info", null, ct);
        if (r is not { Ok: true }) return null;
        return r.Result.Deserialize<ServiceInfo>(JsonOptions.Default);
    }

    public void Stop()
    {
        try
        {
            if (IsRunning)
            {
                var t = CallAsync("shutdown");
                t.Wait(1500);
            }
            if (_process is { HasExited: false })
            {
                _process.StandardInput.Close();
                if (!_process.WaitForExit(1500)) _process.Kill(entireProcessTree: true);
            }
        }
        catch (Exception) { /* shutting down */ }
        finally
        {
            _ready = false;
            _process?.Dispose();
            _process = null;
        }
    }

    public void Dispose() => Stop();
}

public static class JsonOptions
{
    public static readonly JsonSerializerOptions Default = new()
    {
        PropertyNameCaseInsensitive = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        NumberHandling = JsonNumberHandling.AllowReadingFromString,
    };
}
