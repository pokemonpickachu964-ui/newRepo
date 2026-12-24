using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Shapes;
using System.Windows.Threading;

namespace PoolVision.Desktop.Overlay;

/// <summary>What the overlay is currently drawing.</summary>
public sealed class OverlayState
{
    public bool ShowTable { get; set; } = true;
    public bool ShowPockets { get; set; } = true;
    public bool ShowBalls { get; set; } = true;
    public bool ShowTrajectories { get; set; } = true;
    public bool ShowMarkers { get; set; } = true;
    public bool ShowCueOutline { get; set; } = true;
    /// <summary>Manual calibration interaction (markers draggable).</summary>
    public bool CalibrationInteraction { get; set; }
    public bool BallSelectionInteraction { get; set; }
    /// <summary>Canvas opacity of the whole overlay.</summary>
    public double OverlayOpacity { get; set; } = 1.0;
    public bool ClickThrough { get; set; } = true;
    public bool Locked { get; set; }
}

/// <summary>
/// Transparent, borderless, always-on-top overlay drawn over the user's own game
/// window. It only renders information derived from screen capture; it never
/// interacts with the game process.
/// </summary>
public partial class OverlayWindow : Window
{
    private HwndSource? _source;
    private readonly OverlayState _state = new();
    private int _dragMarker = -1;
    private Point _dragOffset;
    private bool _ready;

    /// <summary>Raised when a calibration pocket marker is dragged to a new
    /// screen position (marker index 0..5 -> P1..P6).</summary>
    public event Action<int, Point>? PocketMarkerDragged;
    /// <summary>Raised when a calibration corner is dragged.</summary>
    public event Action<int, Point>? CornerDragged;
    /// <summary>Raised when the user clicks the overlay in ball-selection mode.</summary>
    public event Action<Point>? OverlayClicked;
    /// <summary>Raised when a pocket marker is clicked in pocket-selection mode.</summary>
    public event Action<int>? PocketSelected;
    /// <summary>Global hotkey pressed.</summary>
    public event Action<string>? HotkeyPressed;

    public OverlayState State => _state;
    public Canvas DrawLayer => DrawCanvas;
    public double DpiScale { get; private set; } = 1.0;

    public OverlayWindow()
    {
        InitializeComponent();
        Loaded += OnLoaded;
        SourceInitialized += OnSourceInitialized;
        MouseLeftButtonDown += OnMouseDown;
        MouseMove += OnMouseMove;
        MouseLeftButtonUp += OnMouseUp;
    }

    // ------------------------------------------------------------------
    // Window setup
    // ------------------------------------------------------------------
    private void OnSourceInitialized(object? sender, EventArgs e)
    {
        var helper = new WindowInteropHelper(this);
        _source = HwndSource.FromHwnd(helper.Handle);
        _source?.AddHook(WndProc);
        ApplyWindowStyles();
        RegisterHotkeys();
        DpiScale = NativeMethods.GetDpiScale(this);
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        _ready = true;
        CoverPrimaryScreen();
        ApplyWindowStyles();
    }

    /// <summary>Covers the whole primary screen so the overlay can draw anywhere
    /// the game is displayed.</summary>
    public void CoverPrimaryScreen()
    {
        Left = 0; Top = 0;
        Width = SystemParameters.PrimaryScreenWidth;
        Height = SystemParameters.PrimaryScreenHeight;
    }

    /// <summary>Covers a specific physical screen rectangle (in WPF DIPs).</summary>
    public void CoverRect(Rect r)
    {
        Left = r.X; Top = r.Y; Width = r.Width; Height = r.Height;
    }

    private void ApplyWindowStyles()
    {
        if (!_ready && _source == null) return;
        var helper = new WindowInteropHelper(this);
        if (helper.Handle == IntPtr.Zero) return;

        int ex = NativeMethods.GetWindowLong(helper.Handle, NativeMethods.GWL_EXSTYLE);
        ex |= NativeMethods.WS_EX_LAYERED | NativeMethods.WS_EX_TOOLWINDOW | NativeMethods.WS_EX_NOACTIVATE;
        // Click-through only when no interaction mode is active.
        bool clickThrough = _state.ClickThrough && !_state.CalibrationInteraction
                            && !_state.BallSelectionInteraction;
        if (clickThrough) ex |= NativeMethods.WS_EX_TRANSPARENT;
        else ex &= ~NativeMethods.WS_EX_TRANSPARENT;
        NativeMethods.SetWindowLong(helper.Handle, NativeMethods.GWL_EXSTYLE, ex);

        if (Topmost)
        {
            NativeMethods.SetWindowPos(helper.Handle, NativeMethods.HWND_TOPMOST,
                                       0, 0, 0, 0,
                                       NativeMethods.SWP_NOMOVE | NativeMethods.SWP_NOSIZE |
                                       NativeMethods.SWP_NOACTIVATE);
        }
    }

    private void RegisterHotkeys()
    {
        var helper = new WindowInteropHelper(this);
        if (helper.Handle == IntPtr.Zero) return;
        // Ctrl+Shift+F9 show/hide overlay, Ctrl+Shift+F10 toggle click-through,
        // Ctrl+Shift+F11 toggle lock position
        NativeMethods.RegisterHotKey(helper.Handle, 0x9001,
            NativeMethods.MOD_CONTROL | NativeMethods.MOD_SHIFT | NativeMethods.MOD_NOREPEAT, 0x78); // F9
        NativeMethods.RegisterHotKey(helper.Handle, 0x9002,
            NativeMethods.MOD_CONTROL | NativeMethods.MOD_SHIFT | NativeMethods.MOD_NOREPEAT, 0x79); // F10
        NativeMethods.RegisterHotKey(helper.Handle, 0x9003,
            NativeMethods.MOD_CONTROL | NativeMethods.MOD_SHIFT | NativeMethods.MOD_NOREPEAT, 0x7A); // F11
    }

    private IntPtr WndProc(IntPtr hwnd, int msg, IntPtr wParam, IntPtr lParam, ref bool handled)
    {
        if (msg == NativeMethods.WM_HOTKEY)
        {
            switch (wParam.ToInt32())
            {
                case 0x9001: HotkeyPressed?.Invoke("toggle-overlay"); break;
                case 0x9002: HotkeyPressed?.Invoke("toggle-clickthrough"); break;
                case 0x9003: HotkeyPressed?.Invoke("toggle-lock"); break;
            }
            handled = true;
        }
        return IntPtr.Zero;
    }

    // ------------------------------------------------------------------
    // Public controls (requirement 3)
    // ------------------------------------------------------------------
    public void SetVisible(bool visible)
    {
        Visibility = visible ? Visibility.Visible : Visibility.Hidden;
        if (visible) ApplyWindowStyles();
    }

    public void SetTopmost(bool topmost)
    {
        Topmost = topmost;
        ApplyWindowStyles();
    }

    public void SetOpacity(double opacity)
    {
        _state.OverlayOpacity = Math.Clamp(opacity, 0.1, 1.0);
        DrawCanvas.Opacity = _state.OverlayOpacity;
    }

    public void SetClickThrough(bool enabled)
    {
        _state.ClickThrough = enabled;
        ApplyWindowStyles();
    }

    public void SetLocked(bool locked) => _state.Locked = locked;

    public void SetCalibrationInteraction(bool enabled)
    {
        _state.CalibrationInteraction = enabled;
        if (enabled) SetClickThrough(false);
        ApplyWindowStyles();
    }

    public void SetBallSelectionInteraction(bool enabled)
    {
        _state.BallSelectionInteraction = enabled;
        if (enabled) SetClickThrough(false);
        ApplyWindowStyles();
    }

    /// <summary>Hit-test helper used by tests and by the interaction layer.</summary>
    public static bool HitTest(Point p, Point centre, double radius) =>
        Math.Sqrt(Math.Pow(p.X - centre.X, 2) + Math.Pow(p.Y - centre.Y, 2)) <= radius;

    // ------------------------------------------------------------------
    // Mouse interaction with calibration markers
    // ------------------------------------------------------------------
    private void OnMouseDown(object sender, MouseButtonEventArgs e)
    {
        Point p = e.GetPosition(DrawCanvas);

        if (_state.BallSelectionInteraction && !_state.CalibrationInteraction)
        {
            // pocket selection takes priority when the click is on a pocket marker
            int pocket = HitTestPocket(p);
            if (pocket >= 0) { PocketSelected?.Invoke(pocket); e.Handled = true; return; }
            OverlayClicked?.Invoke(p);
            e.Handled = true;
            return;
        }
        if (!_state.CalibrationInteraction || _state.Locked) return;

        int marker = HitTestPocket(p);
        if (marker >= 0)
        {
            _dragMarker = marker;
            _dragOffset = p;
            DrawCanvas.CaptureMouse();
            e.Handled = true;
            return;
        }
        int corner = HitTestCorner(p);
        if (corner >= 0)
        {
            _dragMarker = 100 + corner;      // corners are 100..103 internally
            _dragOffset = p;
            DrawCanvas.CaptureMouse();
            e.Handled = true;
        }
    }

    private void OnMouseMove(object sender, MouseEventArgs e)
    {
        if (_dragMarker < 0) return;
        Point p = e.GetPosition(DrawCanvas);
        if (_dragMarker < 100) PocketMarkerDragged?.Invoke(_dragMarker, p);
        else CornerDragged?.Invoke(_dragMarker - 100, p);
        _dragOffset = p;
        e.Handled = true;
    }

    private void OnMouseUp(object sender, MouseButtonEventArgs e)
    {
        if (_dragMarker < 0) return;
        _dragMarker = -1;
        DrawCanvas.ReleaseMouseCapture();
        e.Handled = true;
    }

    private int HitTestPocket(Point p)
    {
        foreach (var child in DrawCanvas.Children)
        {
            if (child is FrameworkElement fe && fe.Tag is string tag && tag.StartsWith("pocket-marker:"))
            {
                if (!int.TryParse(tag.AsSpan(14), out int idx)) continue;
                double cx = Canvas.GetLeft(fe), cy = Canvas.GetTop(fe);
                double w = fe.Width <= 0 ? 24 : fe.Width;
                if (HitTest(p, new Point(cx + w / 2, cy + w / 2), w / 2 + 6)) return idx;
            }
        }
        return -1;
    }

    private int HitTestCorner(Point p)
    {
        foreach (var child in DrawCanvas.Children)
        {
            if (child is FrameworkElement fe && fe.Tag is string tag && tag.StartsWith("corner:"))
            {
                if (!int.TryParse(tag.AsSpan(7), out int idx)) continue;
                double cx = Canvas.GetLeft(fe), cy = Canvas.GetTop(fe);
                double w = fe.Width <= 0 ? 18 : fe.Width;
                if (HitTest(p, new Point(cx + w / 2, cy + w / 2), w / 2 + 6)) return idx;
            }
        }
        return -1;
    }

    protected override void OnClosed(EventArgs e)
    {
        var helper = new WindowInteropHelper(this);
        if (helper.Handle != IntPtr.Zero)
        {
            for (int id = 0x9001; id <= 0x9003; id++)
                NativeMethods.UnregisterHotKey(helper.Handle, id);
        }
        _source?.RemoveHook(WndProc);
        base.OnClosed(e);
    }
}
