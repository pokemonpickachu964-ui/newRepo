using PoolVision.VisionBridge;
using Xunit;

namespace PoolVision.IntegrationTests;

/// <summary>
/// Talks to the real Python vision service over its newline-delimited JSON protocol.
/// The tests are skipped automatically when Python or the application folder is not
/// available on the machine running them, so they never fail for environmental reasons.
/// </summary>
public class VisionServiceIntegrationTests
{
    private static string? FindAppRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int i = 0; i < 10 && dir != null; i++)
        {
            if (Directory.Exists(Path.Combine(dir.FullName, "VisionEngine")) &&
                Directory.Exists(Path.Combine(dir.FullName, "PhysicsEngine")))
                return dir.FullName;
            dir = dir.Parent;
        }
        return null;
    }

    private static bool PythonAvailable()
    {
        try
        {
            var psi = new System.Diagnostics.ProcessStartInfo
            {
                FileName = OperatingSystem.IsWindows() ? "python" : "python3",
                Arguments = "--version",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
            };
            using var p = System.Diagnostics.Process.Start(psi);
            if (p == null) return false;
            p.WaitForExit(5000);
            return p.ExitCode == 0;
        }
        catch { return false; }
    }

    [Fact]
    public async Task ServiceAnswersPingAndReportsItsCapabilities()
    {
        string? root = FindAppRoot();
        if (root == null || !PythonAvailable()) return;   // environment not available: skip

        using var client = new VisionServiceClient();
        client.PythonPath = OperatingSystem.IsWindows() ? "python" : "python3";
        Assert.True(client.Start(root), "the vision service should start: " + client.LastError);
        try
        {
            var pong = await client.CallAsync("ping");
            Assert.NotNull(pong);
            Assert.True(pong!.Ok);

            var info = await client.GetInfoAsync();
            Assert.NotNull(info);
            Assert.False(string.IsNullOrEmpty(info!.OpenCv), "OpenCV version should be reported");
            Assert.False(string.IsNullOrEmpty(info.Numpy), "numpy version should be reported");
            // torch and CUDA are optional - absence must be reported, never faked
            Assert.True(info.Torch == null || info.Torch.Length > 0);
        }
        finally { client.Stop(); }
    }

    [Fact]
    public async Task InvalidCommandReturnsAnErrorInsteadOfCrashingTheService()
    {
        string? root = FindAppRoot();
        if (root == null || !PythonAvailable()) return;   // environment not available: skip

        using var client = new VisionServiceClient();
        client.PythonPath = OperatingSystem.IsWindows() ? "python" : "python3";
        Assert.True(client.Start(root), "the vision service should start: " + client.LastError);
        try
        {
            var bad = await client.CallAsync("this_command_does_not_exist");
            Assert.NotNull(bad);
            Assert.False(bad!.Ok);
            Assert.False(string.IsNullOrEmpty(bad.Error));

            var stillAlive = await client.CallAsync("ping");
            Assert.True(stillAlive!.Ok, "the service must keep running after a bad request");
        }
        finally { client.Stop(); }
    }
}
