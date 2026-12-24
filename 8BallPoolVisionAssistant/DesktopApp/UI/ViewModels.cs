using System.Windows;
using System.Windows.Media;
using PoolVision.Desktop.Services;

namespace PoolVision.Desktop.UI;

public sealed class StatusRow
{
    public string Name { get; set; } = "";
    public string Detail { get; set; } = "";
    public Brush Brush { get; set; } = Brushes.Gray;
    public static Brush BrushFor(StatusLevel level) => level switch
    {
        StatusLevel.Ok => new SolidColorBrush(Color.FromRgb(0x2E, 0x9E, 0x5B)),
        StatusLevel.Warning => new SolidColorBrush(Color.FromRgb(0xD9, 0xA4, 0x41)),
        StatusLevel.Error => new SolidColorBrush(Color.FromRgb(0xD0, 0x45, 0x3B)),
        _ => new SolidColorBrush(Color.FromRgb(0x7A, 0x7A, 0x7A)),
    };
}

public sealed class BallRow
{
    public int Id { get; set; }
    public string BallClass { get; set; } = "";
    public double CenterX { get; set; }
    public double CenterY { get; set; }
    public double WorldX { get; set; }
    public double WorldY { get; set; }
    public double Radius { get; set; }
    public double Confidence { get; set; }
    public double Speed { get; set; }
    public string State { get; set; } = "";
    public string Role { get; set; } = "";
}

public sealed class PocketRow
{
    public int Index { get; set; }
    public string Label { get; set; } = "";
    public double X { get; set; }
    public double Y { get; set; }
    public double Radius { get; set; }
    public string Meaning { get; set; } = "";
}

public sealed class ValidationRow
{
    public int BallId { get; set; }
    public double MeanWorld { get; set; }
    public double MeanPx { get; set; }
    public double? StopWorld { get; set; }
    public int Samples { get; set; }
    public string PredictedPocketed { get; set; } = "";
    public string ObservedPocketed { get; set; } = "";
}

public static class PocketNames
{
    public static readonly string[] Meanings =
    {
        "bottom-left", "bottom-right", "top-left", "top-right", "bottom-middle", "top-middle",
    };
}
