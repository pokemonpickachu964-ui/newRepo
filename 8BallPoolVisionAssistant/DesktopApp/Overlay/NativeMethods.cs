using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Interop;

namespace PoolVision.Desktop.Overlay;

/// <summary>
/// Win32 interop used by the transparent overlay window.
/// Only window-composition, hit-testing, hotkey and DPI APIs are used here.
/// This application never opens the game process, never reads process memory,
/// never injects a DLL and never sends input to another window.
/// </summary>
internal static class NativeMethods
{
    // ---- extended window styles ----
    public const int GWL_EXSTYLE = -20;
    public const int WS_EX_TRANSPARENT = 0x00000020;   // click-through
    public const int WS_EX_LAYERED = 0x00080000;       // transparent composition
    public const int WS_EX_TOOLWINDOW = 0x00000080;    // hide from alt-tab
    public const int WS_EX_NOACTIVATE = 0x08000000;    // never steal focus
    public const int WS_EX_TOPMOST = 0x00000008;

    // ---- SetWindowPos ----
    public static readonly IntPtr HWND_TOPMOST = new(-1);
    public const uint SWP_NOSIZE = 0x0001;
    public const uint SWP_NOMOVE = 0x0002;
    public const uint SWP_NOACTIVATE = 0x0010;

    // ---- RegisterHotKey modifiers ----
    public const uint MOD_ALT = 0x0001;
    public const uint MOD_CONTROL = 0x0002;
    public const uint MOD_SHIFT = 0x0004;
    public const uint MOD_NOREPEAT = 0x4000;
    public const int WM_HOTKEY = 0x0312;

    // ---- monitor / DPI ----
    public const int MDT_EFFECTIVE_DPI = 0;

    [DllImport("user32.dll", SetLastError = true)]
    public static extern int GetWindowLong(IntPtr hWnd, int nIndex);

    [DllImport("user32.dll", SetLastError = true)]
    public static extern int SetWindowLong(IntPtr hWnd, int nIndex, int dwNewLong);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool SetWindowPos(IntPtr hWnd, IntPtr hWndInsertAfter,
                                           int x, int y, int cx, int cy, uint uFlags);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool RegisterHotKey(IntPtr hWnd, int id, uint fsModifiers, uint vk);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool UnregisterHotKey(IntPtr hWnd, int id);

    [DllImport("user32.dll")]
    public static extern uint GetDpiForWindow(IntPtr hWnd);

    [DllImport("shcore.dll")]
    public static extern int GetDpiForMonitor(IntPtr hmonitor, int dpiType,
                                              out uint dpiX, out uint dpiY);

    [DllImport("user32.dll")]
    public static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint dwFlags);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GetCursorPos(out POINT lpPoint);

    [StructLayout(LayoutKind.Sequential)]
    public struct POINT { public int X; public int Y; }

    /// <summary>Current DPI scale factor for a window (1.0 = 96 DPI).</summary>
    public static double GetDpiScale(Window w)
    {
        try
        {
            var hwnd = new WindowInteropHelper(w).Handle;
            if (hwnd != IntPtr.Zero)
            {
                uint dpi = GetDpiForWindow(hwnd);
                if (dpi > 0) return dpi / 96.0;
            }
        }
        catch (DllNotFoundException) { }
        catch (EntryPointNotFoundException) { }
        return 1.0;
    }

    /// <summary>Human-readable note when the display scaling is unusual.</summary>
    public static string DescribeDpi(double scale) => scale switch
    {
        <= 0.0 => "Unknown display scaling.",
        1.0 => "Display scaling 100%.",
        _ => $"Display scaling {scale * 100:F0}% detected; overlay coordinates are converted accordingly.",
    };
}
