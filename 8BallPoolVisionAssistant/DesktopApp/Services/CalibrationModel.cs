using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Windows;

namespace PoolVision.Desktop.Services;

/// <summary>One draggable pocket marker in screen DIPs. Index 0..5 maps to P1..P6.</summary>
public sealed class PocketMarkerModel
{
    public int Index { get; set; }
    public double X { get; set; }
    public double Y { get; set; }
    public double Radius { get; set; } = 14.0;
    [JsonIgnore] public string Label => $"P{Index + 1}";
    public Point Center { get => new(X, Y); set { X = value.X; Y = value.Y; } }
}

/// <summary>
/// Table calibration: corners, cushion lines, table size and exactly six pocket
/// markers (P1..P6). Manual calibration always takes priority over automatic
/// detection results.
/// </summary>
public sealed class CalibrationModel
{
    public string Name { get; set; } = "default";
    /// <summary>"manual" or "automatic" - manual wins when complete.</summary>
    public string Source { get; set; } = "manual";
    public List<Point>? Corners { get; set; }               // TL, TR, BR, BL
    public double RectLeft { get; set; }
    public double RectTop { get; set; }
    public double RectWidth { get; set; }
    public double RectHeight { get; set; }
    public double CushionTop { get; set; }
    public double CushionBottom { get; set; }
    public double CushionLeft { get; set; }
    public double CushionRight { get; set; }
    public double CushionInset { get; set; }
    public double TableWidth { get; set; } = 254.0;         // CONFIRMED world units
    public double TableHeight { get; set; } = 127.0;        // CONFIRMED world units
    public double DpiScale { get; set; } = 1.0;
    public List<PocketMarkerModel> Pockets { get; set; } = new();
    public string Notes { get; set; } = "";
    public DateTime Modified { get; set; } = DateTime.UtcNow;

    [JsonIgnore]
    public bool IsComplete =>
        RectWidth > 1 && RectHeight > 1 && Pockets.Count == 6 &&
        TableWidth > 0 && TableHeight > 0;

    [JsonIgnore] public bool HasManualOverride => Source == "manual";

    // ---- editing ----
    public void SetCorners(IReadOnlyList<Point> corners)
    {
        if (corners.Count != 4) throw new ArgumentException("Exactly four corners are required.");
        Corners = corners.ToList();
        RectLeft = corners.Min(c => c.X);
        RectTop = corners.Min(c => c.Y);
        RectWidth = corners.Max(c => c.X) - RectLeft;
        RectHeight = corners.Max(c => c.Y) - RectTop;
        CushionLeft = RectLeft; CushionRight = RectLeft + RectWidth;
        CushionTop = RectTop; CushionBottom = RectTop + RectHeight;
        Source = "manual";
        Modified = DateTime.UtcNow;
    }

    public void SetRect(double left, double top, double width, double height)
    {
        RectLeft = left; RectTop = top; RectWidth = width; RectHeight = height;
        Corners = null;
        CushionLeft = left; CushionRight = left + width;
        CushionTop = top; CushionBottom = top + height;
        Source = "manual";
        Modified = DateTime.UtcNow;
    }

    public void MoveCorner(int index, Point p)
    {
        if (Corners == null || Corners.Count != 4) return;
        Corners[index] = p;
        RectLeft = Corners.Min(c => c.X);
        RectTop = Corners.Min(c => c.Y);
        RectWidth = Corners.Max(c => c.X) - RectLeft;
        RectHeight = Corners.Max(c => c.Y) - RectTop;
        Source = "manual";
        Modified = DateTime.UtcNow;
    }

    /// <summary>Places the six canonical pocket markers on the current rectangle:
    /// P1 bottom-left, P2 bottom-right, P3 top-left, P4 top-right,
    /// P5 bottom-middle, P6 top-middle.</summary>
    public void AutoPlacePockets()
    {
        double l = RectLeft, t = RectTop, r = RectLeft + RectWidth, b = RectTop + RectHeight;
        double cx = (l + r) / 2.0;
        double rad = Math.Max(6.0, Math.Min(RectWidth, RectHeight) * 0.035);
        var positions = new[]
        {
            new Point(l, b), new Point(r, b), new Point(l, t),
            new Point(r, t), new Point(cx, b), new Point(cx, t),
        };
        Pockets.Clear();
        for (int i = 0; i < 6; i++)
            Pockets.Add(new PocketMarkerModel { Index = i, X = positions[i].X, Y = positions[i].Y, Radius = rad });
        Source = "manual";
        Modified = DateTime.UtcNow;
    }

    public void PlacePocket(int index, Point center, double? radius = null)
    {
        if (index < 0 || index > 5) throw new ArgumentOutOfRangeException(nameof(index), "Pocket index must be 0..5 (P1..P6).");
        var existing = Pockets.FirstOrDefault(p => p.Index == index);
        if (existing == null)
        {
            Pockets.Add(new PocketMarkerModel
            {
                Index = index, X = center.X, Y = center.Y,
                Radius = radius ?? Math.Max(6.0, Math.Min(RectWidth, RectHeight) * 0.035),
            });
            Pockets = Pockets.OrderBy(p => p.Index).ToList();
        }
        else
        {
            existing.X = center.X; existing.Y = center.Y;
            if (radius.HasValue) existing.Radius = radius.Value;
        }
        Source = "manual";
        Modified = DateTime.UtcNow;
    }

    public bool MovePocket(int index, Point center)
    {
        var p = Pockets.FirstOrDefault(q => q.Index == index);
        if (p == null) return false;
        p.X = center.X; p.Y = center.Y;
        Source = "manual"; Modified = DateTime.UtcNow;
        return true;
    }

    public bool ResizePocket(int index, double radius)
    {
        var p = Pockets.FirstOrDefault(q => q.Index == index);
        if (p == null || radius <= 0) return false;
        p.Radius = radius;
        Source = "manual"; Modified = DateTime.UtcNow;
        return true;
    }

    public bool RemovePocket(int index)
    {
        int n = Pockets.Count;
        Pockets.RemoveAll(p => p.Index == index);
        if (Pockets.Count == n) return false;
        Source = "manual"; Modified = DateTime.UtcNow;
        return true;
    }

    public void Reset()
    {
        Corners = null;
        RectLeft = RectTop = RectWidth = RectHeight = 0;
        CushionTop = CushionBottom = CushionLeft = CushionRight = CushionInset = 0;
        Pockets.Clear();
        Source = "manual";
        Notes = "reset";
        Modified = DateTime.UtcNow;
    }

    /// <summary>Applies an automatic detection result only when there is no
    /// complete manual calibration (requirement 5).</summary>
    public bool ApplyAutomatic(double left, double top, double width, double height,
                               IReadOnlyList<Point>? corners, double confidence,
                               IReadOnlyList<(Point Center, double Radius)>? pockets)
    {
        if (HasManualOverride && IsComplete)
        {
            Notes = "automatic detection ignored: manual calibration is active";
            return false;
        }
        if (confidence < 0.35)
        {
            Notes = $"automatic detection ignored: confidence {confidence:F2} below threshold";
            return false;
        }
        RectLeft = left; RectTop = top; RectWidth = width; RectHeight = height;
        Corners = corners?.ToList();
        CushionLeft = left; CushionRight = left + width;
        CushionTop = top; CushionBottom = top + height;
        if (pockets is { Count: > 0 })
        {
            Pockets.Clear();
            for (int i = 0; i < Math.Min(6, pockets.Count); i++)
                Pockets.Add(new PocketMarkerModel
                {
                    Index = i, X = pockets[i].Center.X, Y = pockets[i].Center.Y, Radius = pockets[i].Radius,
                });
        }
        Source = "automatic";
        Notes = $"automatic detection applied (confidence {confidence:F2})";
        Modified = DateTime.UtcNow;
        return true;
    }
}

/// <summary>Loads and saves calibration profiles as local JSON files.</summary>
public sealed class CalibrationStore
{
    public string DirectoryPath { get; }

    public CalibrationStore(string? directory = null)
    {
        DirectoryPath = directory ?? Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "8BallPoolVisionAssistant", "calibration");
        System.IO.Directory.CreateDirectory(DirectoryPath);
    }

    private string PathFor(string name)
    {
        var safe = new string(name.Where(c => char.IsLetterOrDigit(c) || c is '-' or '_' or ' ').ToArray()).Trim();
        if (string.IsNullOrEmpty(safe)) safe = "default";
        return Path.Combine(DirectoryPath, safe + ".json");
    }

    public string Save(CalibrationModel model, string? name = null)
    {
        if (!string.IsNullOrWhiteSpace(name)) model.Name = name!;
        model.Modified = DateTime.UtcNow;
        string path = PathFor(model.Name);
        File.WriteAllText(path, JsonSerializer.Serialize(model, AppSettings.Opts));
        return path;
    }

    public CalibrationModel? Load(string name)
    {
        string path = PathFor(name);
        if (!File.Exists(path)) return null;
        try { return JsonSerializer.Deserialize<CalibrationModel>(File.ReadAllText(path), AppSettings.Opts); }
        catch (Exception) { return null; }
    }

    public bool Delete(string name)
    {
        string path = PathFor(name);
        if (!File.Exists(path)) return false;
        File.Delete(path);
        return true;
    }

    public IReadOnlyList<string> ListProfiles()
    {
        if (!System.IO.Directory.Exists(DirectoryPath)) return Array.Empty<string>();
        return System.IO.Directory.GetFiles(DirectoryPath, "*.json")
            .Select(Path.GetFileNameWithoutExtension)
            .Where(n => n != null).Select(n => n!).OrderBy(n => n).ToList();
    }
}
