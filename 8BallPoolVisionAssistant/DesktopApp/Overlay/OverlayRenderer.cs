using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;

namespace PoolVision.Desktop.Overlay;

public sealed class BallVisual
{
    public int Id { get; set; }
    public Point Center { get; set; }
    public double Radius { get; set; }
    public string BallClass { get; set; } = "unknown";
    public bool IsCue { get; set; }
    public bool IsTarget { get; set; }
    public bool OutlineVisible { get; set; } = true;
    public string Label { get; set; } = "";
    public double Confidence { get; set; } = 1.0;
}

public sealed class PocketVisual
{
    public int Index { get; set; }
    public string Label { get; set; } = "";
    public Point Center { get; set; }
    public double Radius { get; set; }
    public bool Selected { get; set; }
    public bool Draggable { get; set; }
    public bool Calibrating { get; set; }
}

public sealed class TrajectoryVisual
{
    public int BallId { get; set; }
    public bool IsCue { get; set; }
    public bool IsTarget { get; set; }
    public List<Point> Points { get; set; } = new();
    public bool Observed { get; set; }
    public Color Color { get; set; }
    public bool Pocketed { get; set; }
}

public sealed class MarkerVisual
{
    public Point Position { get; set; }
    public string Kind { get; set; } = "";   // collision|bounce|pocket_enter|pocketed|stop|direction
    public Color Color { get; set; }
    public Vector? Direction { get; set; }
    public string Label { get; set; } = "";
}

public sealed class OverlayScene
{
    public Rect? TableRect { get; set; }
    public List<Point>? TableCorners { get; set; }
    public List<Point> ObservedPath { get; set; } = new();
    public List<PocketVisual> Pockets { get; set; } = new();
    public List<BallVisual> Balls { get; set; } = new();
    public List<TrajectoryVisual> Trajectories { get; set; } = new();
    public List<MarkerVisual> Markers { get; set; } = new();
    public string Banner { get; set; } = "";
    public bool BannerIsError { get; set; }
}

/// <summary>
/// Draws the overlay scene onto the WPF canvas. Uses WPF vector shapes, which are
/// GPU-composited through the WPF rendering thread where hardware acceleration is
/// available.
/// </summary>
public static class OverlayRenderer
{
    /// <summary>Distinct per-ball trajectory colours (requirement 11).</summary>
    public static readonly Color[] TrajectoryPalette =
    {
        Colors.White, Color.FromRgb(0xFF, 0xC1, 0x07), Color.FromRgb(0x29, 0xB6, 0xF6),
        Color.FromRgb(0x66, 0xBB, 0x6A), Color.FromRgb(0xEF, 0x53, 0x50),
        Color.FromRgb(0xAB, 0x47, 0xBC), Color.FromRgb(0xFF, 0x8A, 0x65),
        Color.FromRgb(0x4D, 0xB6, 0xAC), Color.FromRgb(0xEC, 0x40, 0xAB),
    };

    public static Color TrajectoryColorFor(int ballId, bool isCue, bool isTarget)
    {
        if (isCue) return Colors.White;
        if (isTarget) return Color.FromRgb(0xFF, 0xC1, 0x07);
        return TrajectoryPalette[Math.Abs(ballId) % TrajectoryPalette.Length];
    }

    public static Color OutlineColorFor(string ballClass) => ballClass switch
    {
        "cue" => Colors.White,                              // requirement: white cue outline
        "solid" => Color.FromRgb(0x3C, 0xBE, 0xFF),
        "stripe" => Color.FromRgb(0xFF, 0xA0, 0x3C),
        "eight" => Color.FromRgb(0x5A, 0x5A, 0xFF),
        _ => Color.FromRgb(0xBE, 0xBE, 0xBE),
    };

    public static void Render(Canvas canvas, OverlayScene scene, OverlayState state)
    {
        canvas.Children.Clear();

        if (state.ShowTable) DrawTable(canvas, scene);
        if (state.ShowTrajectories) DrawTrajectories(canvas, scene);
        if (scene.ObservedPath.Count > 1) DrawObservedPath(canvas, scene);
        if (state.ShowPockets) DrawPockets(canvas, scene);
        if (state.ShowBalls) DrawBalls(canvas, scene, state);
        if (state.ShowMarkers) DrawMarkers(canvas, scene);
        if (!string.IsNullOrEmpty(scene.Banner)) DrawBanner(canvas, scene);
    }

    private static void DrawTable(Canvas canvas, OverlayScene scene)
    {
        if (scene.TableCorners is { Count: 4 })
        {
            var poly = new Polygon
            {
                Stroke = new SolidColorBrush(Color.FromArgb(0xC0, 0x3D, 0x8B, 0xFD)),
                StrokeThickness = 2,
                Fill = new SolidColorBrush(Color.FromArgb(0x18, 0x3D, 0x8B, 0xFD)),
            };
            foreach (var c in scene.TableCorners) poly.Points.Add(c);
            canvas.Children.Add(poly);
            for (int i = 0; i < 4; i++)
            {
                var dot = new Ellipse
                {
                    Width = 16, Height = 16,
                    Fill = new SolidColorBrush(Color.FromArgb(0xFF, 0x3D, 0x8B, 0xFD)),
                    Stroke = Brushes.White, StrokeThickness = 2,
                    Tag = $"corner:{i}",
                };
                Canvas.SetLeft(dot, scene.TableCorners[i].X - 8);
                Canvas.SetTop(dot, scene.TableCorners[i].Y - 8);
                canvas.Children.Add(dot);
                AddLabel(canvas, scene.TableCorners[i] + new Vector(10, -18), $"C{i + 1}",
                         Colors.White);
            }
        }
        else if (scene.TableRect is Rect r && r.Width > 1 && r.Height > 1)
        {
            var rect = new Rectangle
            {
                Width = r.Width, Height = r.Height,
                Stroke = new SolidColorBrush(Color.FromArgb(0xC0, 0x3D, 0x8B, 0xFD)),
                StrokeThickness = 2,
                Fill = new SolidColorBrush(Color.FromArgb(0x14, 0x3D, 0x8B, 0xFD)),
            };
            Canvas.SetLeft(rect, r.X);
            Canvas.SetTop(rect, r.Y);
            canvas.Children.Add(rect);
        }
    }

    private static void DrawTrajectories(Canvas canvas, OverlayScene scene)
    {
        foreach (var t in scene.Trajectories)
        {
            if (t.Points.Count < 2) continue;
            var brush = new SolidColorBrush(Color.FromArgb(
                (byte)(t.Observed ? 0x80 : 0xF0), t.Color.R, t.Color.G, t.Color.B));
            var line = new Polyline
            {
                Stroke = brush,
                StrokeThickness = t.IsCue ? 3.0 : (t.IsTarget ? 2.6 : 2.0),
                StrokeLineJoin = PenLineJoin.Round,
                StrokeStartLineCap = PenLineCap.Round,
                StrokeEndLineCap = PenLineCap.Round,
            };
            // predicted paths are solid; observed paths are dashed (requirement 11)
            if (t.Observed) line.StrokeDashArray = new DoubleCollection { 4, 3 };
            foreach (var p in t.Points) line.Points.Add(p);
            canvas.Children.Add(line);

            // arrow head at the end of the path showing direction of travel
            var a = t.Points[^2];
            var b = t.Points[^1];
            var v = b - a;
            if (v.Length > 1e-3) DrawArrowHead(canvas, b, v, brush, t.IsCue ? 9 : 7);
        }
    }

    private static void DrawObservedPath(Canvas canvas, OverlayScene scene)
    {
        var line = new Polyline
        {
            Stroke = new SolidColorBrush(Color.FromArgb(0x90, 0x9E, 0x9E, 0x9E)),
            StrokeThickness = 1.6,
            StrokeDashArray = new DoubleCollection { 3, 3 },
        };
        foreach (var p in scene.ObservedPath) line.Points.Add(p);
        canvas.Children.Add(line);
    }

    private static void DrawPockets(Canvas canvas, OverlayScene scene)
    {
        foreach (var p in scene.Pockets)
        {
            Color c = p.Selected ? Color.FromRgb(0xFF, 0xC1, 0x07)
                    : p.Calibrating ? Color.FromRgb(0x3D, 0x8B, 0xFD)
                    : Color.FromArgb(0xC0, 0xFF, 0xFF, 0xFF);
            var circle = new Ellipse
            {
                Width = p.Radius * 2, Height = p.Radius * 2,
                Stroke = new SolidColorBrush(c),
                StrokeThickness = p.Selected || p.Calibrating ? 3 : 2,
                Fill = new SolidColorBrush(Color.FromArgb(
                    (byte)(p.Selected ? 0x50 : 0x20), c.R, c.G, c.B)),
                Tag = $"pocket-marker:{p.Index}",
            };
            Canvas.SetLeft(circle, p.Center.X - p.Radius);
            Canvas.SetTop(circle, p.Center.Y - p.Radius);
            canvas.Children.Add(circle);
            AddLabel(canvas, p.Center + new Vector(-8, -p.Radius - 18), p.Label, c);
        }
    }

    private static void DrawBalls(Canvas canvas, OverlayScene scene, OverlayState state)
    {
        foreach (var b in scene.Balls)
        {
            if (!b.OutlineVisible) continue;
            if (b.IsCue && !state.ShowCueOutline) continue;
            Color c = b.IsCue ? Colors.White
                    : b.IsTarget ? Color.FromRgb(0xFF, 0xC1, 0x07)
                    : OutlineColorFor(b.BallClass);
            double r = Math.Max(6, b.Radius);
            var circle = new Ellipse
            {
                Width = r * 2, Height = r * 2,
                Stroke = new SolidColorBrush(c),
                StrokeThickness = b.IsCue ? 3.0 : (b.IsTarget ? 2.8 : 1.8),
                Fill = Brushes.Transparent,
            };
            Canvas.SetLeft(circle, b.Center.X - r);
            Canvas.SetTop(circle, b.Center.Y - r);
            canvas.Children.Add(circle);

            string label = b.Label;
            if (string.IsNullOrEmpty(label))
                label = b.IsCue ? "CUE" : (b.IsTarget ? "TARGET" : b.BallClass.ToUpperInvariant());
            AddLabel(canvas, b.Center + new Vector(-16, -r - 16), label, c);
        }
    }

    private static void DrawMarkers(Canvas canvas, OverlayScene scene)
    {
        foreach (var m in scene.Markers)
        {
            switch (m.Kind)
            {
                case "collision":
                    DrawCross(canvas, m.Position, 7, m.Color);
                    break;
                case "bounce":
                    DrawDiamond(canvas, m.Position, 7, m.Color);
                    break;
                case "pocket_enter":
                case "pocketed":
                    DrawRing(canvas, m.Position, 9, m.Color, 2.5);
                    break;
                case "stop":
                    DrawRing(canvas, m.Position, 5, m.Color, 1.6);
                    break;
                case "direction":
                    if (m.Direction.HasValue)
                        DrawArrowHead(canvas, m.Position, m.Direction.Value,
                                      new SolidColorBrush(m.Color), 6);
                    break;
            }
            if (!string.IsNullOrEmpty(m.Label) && m.Kind != "direction")
                AddLabel(canvas, m.Position + new Vector(8, 8), m.Label, m.Color);
        }
    }

    private static void DrawBanner(Canvas canvas, OverlayScene scene)
    {
        var border = new Border
        {
            Background = new SolidColorBrush(Color.FromArgb(0xD0, 0x1E, 0x21, 0x26)),
            BorderBrush = new SolidColorBrush(scene.BannerIsError
                ? Color.FromRgb(0xD0, 0x45, 0x3B) : Color.FromRgb(0x3D, 0x8B, 0xFD)),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(4),
            Padding = new Thickness(10, 6, 10, 6),
            Child = new TextBlock
            {
                Text = scene.Banner,
                Foreground = Brushes.White,
                FontSize = 13,
                TextWrapping = TextWrapping.Wrap,
                MaxWidth = 640,
            },
        };
        Canvas.SetLeft(border, 20);
        Canvas.SetTop(border, 20);
        canvas.Children.Add(border);
    }

    // ---- primitives ----
    private static void AddLabel(Canvas canvas, Point p, string text, Color c)
    {
        var tb = new TextBlock
        {
            Text = text,
            Foreground = new SolidColorBrush(c),
            FontSize = 11,
            FontWeight = FontWeights.SemiBold,
            Effect = null,
        };
        Canvas.SetLeft(tb, p.X);
        Canvas.SetTop(tb, p.Y);
        canvas.Children.Add(tb);
    }

    private static void DrawCross(Canvas canvas, Point p, double size, Color c)
    {
        var brush = new SolidColorBrush(c);
        canvas.Children.Add(new Line { X1 = p.X - size, Y1 = p.Y - size, X2 = p.X + size, Y2 = p.Y + size, Stroke = brush, StrokeThickness = 2 });
        canvas.Children.Add(new Line { X1 = p.X - size, Y1 = p.Y + size, X2 = p.X + size, Y2 = p.Y - size, Stroke = brush, StrokeThickness = 2 });
    }

    private static void DrawDiamond(Canvas canvas, Point p, double size, Color c)
    {
        var poly = new Polygon { Stroke = new SolidColorBrush(c), StrokeThickness = 2, Fill = Brushes.Transparent };
        poly.Points.Add(new Point(p.X, p.Y - size));
        poly.Points.Add(new Point(p.X + size, p.Y));
        poly.Points.Add(new Point(p.X, p.Y + size));
        poly.Points.Add(new Point(p.X - size, p.Y));
        canvas.Children.Add(poly);
    }

    private static void DrawRing(Canvas canvas, Point p, double r, Color c, double thickness)
    {
        var e = new Ellipse { Width = r * 2, Height = r * 2, Stroke = new SolidColorBrush(c), StrokeThickness = thickness, Fill = Brushes.Transparent };
        Canvas.SetLeft(e, p.X - r);
        Canvas.SetTop(e, p.Y - r);
        canvas.Children.Add(e);
    }

    public static void DrawArrowHead(Canvas canvas, Point tip, Vector dir, Brush brush, double size)
    {
        var v = dir;
        if (v.Length < 1e-6) return;
        v.Normalize();
        var n = new Vector(-v.Y, v.X);
        var p1 = tip - v * size + n * (size * 0.55);
        var p2 = tip - v * size - n * (size * 0.55);
        var poly = new Polygon { Fill = brush };
        poly.Points.Add(tip);
        poly.Points.Add(p1);
        poly.Points.Add(p2);
        canvas.Children.Add(poly);
    }
}
