using System.Windows;
using System.Windows.Controls;
using PoolVision.Desktop.Overlay;
using PoolVision.Desktop.Services;
using PoolVision.Desktop.Settings;

namespace PoolVision.Desktop;

/// <summary>Overlay and capture controls.</summary>
public partial class MainWindow
{
    private void BtnStartOverlay_Click(object sender, RoutedEventArgs e)
    {
        if (_overlay == null)
        {
            _overlay = new OverlayWindow();
            _overlay.PocketMarkerDragged += OnPocketMarkerDragged;
            _overlay.CornerDragged += OnCornerDragged;
            _overlay.OverlayClicked += OnOverlayClicked;
            _overlay.PocketSelected += OnPocketSelected;
            _overlay.HotkeyPressed += OnHotkey;
            _overlay.Show();
            _overlay.CoverPrimaryScreen();
            _overlay.SetOpacity(SliderOpacity.Value);
            _overlay.SetTopmost(ChkTopmost.IsChecked == true);
            _overlay.SetClickThrough(ChkClickThrough.IsChecked == true);
            _overlay.SetLocked(ChkLocked.IsChecked == true);
            _overlay.State.ShowTable = ChkShowTable.IsChecked == true;
            _overlay.State.ShowPockets = ChkShowPockets.IsChecked == true;
            _overlay.State.ShowBalls = ChkShowBalls.IsChecked == true;
            _overlay.State.ShowTrajectories = ChkShowTrajectories.IsChecked == true;
            _overlay.State.ShowMarkers = ChkShowMarkers.IsChecked == true;
            _overlay.State.ShowCueOutline = ChkShowCueOutline.IsChecked == true;
            _analysis.Overlay = _overlay;
            DpiInfo.Text = Overlay.NativeMethods.DescribeDpi(_overlay.DpiScale);
            _analysis.AppendLog("Overlay window created.");
        }
        _overlay.SetVisible(true);
        _analysis.StartCapture();
        RefreshUi();
    }

    private void BtnStopOverlay_Click(object sender, RoutedEventArgs e)
    {
        _analysis.StopCapture();
        if (_overlay != null)
        {
            _overlay.SetVisible(false);
            _analysis.AppendLog("Overlay stopped and hidden.");
        }
        RefreshUi();
    }

    private void BtnShowHideOverlay_Click(object sender, RoutedEventArgs e)
    {
        if (_overlay == null) return;
        bool visible = _overlay.Visibility != Visibility.Visible;
        _overlay.SetVisible(visible);
        BtnShowHideOverlay.Content = visible ? "Hide overlay" : "Show overlay";
        RefreshUi();
    }

    private void OnHotkey(string action)
    {
        Dispatcher.BeginInvoke(() =>
        {
            switch (action)
            {
                case "toggle-overlay":
                    if (_overlay != null) _overlay.SetVisible(_overlay.Visibility != Visibility.Visible);
                    break;
                case "toggle-clickthrough":
                    ChkClickThrough.IsChecked = !(ChkClickThrough.IsChecked == true);
                    break;
                case "toggle-lock":
                    ChkLocked.IsChecked = !(ChkLocked.IsChecked == true);
                    break;
            }
            RefreshUi();
        });
    }

    private void OverlayOption_Changed(object sender, RoutedEventArgs e)
    {
        if (_overlay == null || _suppressEvents) return;
        _overlay.SetTopmost(ChkTopmost.IsChecked == true);
        _overlay.SetClickThrough(ChkClickThrough.IsChecked == true);
        _overlay.SetLocked(ChkLocked.IsChecked == true);
        _settings.OverlayTopmost = ChkTopmost.IsChecked == true;
        _settings.ClickThrough = ChkClickThrough.IsChecked == true;
        _settings.OverlayLocked = ChkLocked.IsChecked == true;
        RefreshUi();
    }

    private void SliderOpacity_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!IsLoaded || OpacityValue == null) return;
        OpacityValue.Text = $"{SliderOpacity.Value * 100:F0}%";
        _settings.OverlayOpacity = SliderOpacity.Value;
        _overlay?.SetOpacity(SliderOpacity.Value);
    }

    private void SliderFps_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!IsLoaded || FpsValue == null) return;
        FpsValue.Text = SliderFps.Value.ToString("F0");
        _analysis.SetDetectionFps(SliderFps.Value);
    }

    private void Layer_Changed(object sender, RoutedEventArgs e)
    {
        if (_overlay == null || _suppressEvents) return;
        _overlay.State.ShowTable = ChkShowTable.IsChecked == true;
        _overlay.State.ShowPockets = ChkShowPockets.IsChecked == true;
        _overlay.State.ShowBalls = ChkShowBalls.IsChecked == true;
        _overlay.State.ShowTrajectories = ChkShowTrajectories.IsChecked == true;
        _overlay.State.ShowMarkers = ChkShowMarkers.IsChecked == true;
        _overlay.State.ShowCueOutline = ChkShowCueOutline.IsChecked == true;
        _analysis.RenderOverlay();
    }

    private void Mode_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressEvents || !IsLoaded) return;
        _settings.Mode = RadManualMode.IsChecked == true ? DetectionMode.Manual : DetectionMode.Automatic;
        _analysis.AppendLog("Detection mode: " + _settings.Mode);
        _overlay?.SetCalibrationInteraction(_settings.Mode == DetectionMode.Manual);
        if (_settings.Mode == DetectionMode.Manual)
            _analysis.AppendLog("Manual mode: the overlay is interactive so you can drag calibration markers.");
        RefreshUi();
    }

    // ---------------- capture source (pixels only - never game memory) ----------------
    private async void CaptureSource_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressEvents || !IsLoaded) return;
        _settings.CaptureSource = RadSourceWindow.IsChecked == true ? "window"
            : RadSourceMonitor.IsChecked == true ? "monitor" : "screen";
        CaptureSourceStatus.Text = _settings.CaptureSource switch
        {
            "window" => "Capture source: window titled '" + _settings.CaptureWindowTitle + "'.",
            "monitor" => "Capture source: monitor " + (_settings.CaptureMonitorIndex + 1) + ".",
            _ => "Capture source: entire screen.",
        };
        if (_analysis.CaptureRunning) await _analysis.ApplyCaptureSourceAsync();
        RefreshUi();
    }

    private async void BtnRefreshMonitors_Click(object sender, RoutedEventArgs e)
    {
        var mons = await _analysis.ListMonitorsAsync();
        CmbMonitors.Items.Clear();
        foreach (var m in mons) CmbMonitors.Items.Add(m);
        if (mons.Count == 0)
        {
            CaptureSourceStatus.Text = "No monitors reported. Start the vision service first.";
            return;
        }
        int idx = Math.Clamp(_settings.CaptureMonitorIndex, 0, mons.Count - 1);
        CmbMonitors.SelectedIndex = idx;
        CaptureSourceStatus.Text = $"{mons.Count} monitor(s) detected: " +
                                   string.Join(", ", mons.Select(m => m.ToString()));
    }

    private async void CmbMonitors_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressEvents || CmbMonitors.SelectedItem is not MonitorEntry m) return;
        _settings.CaptureMonitorIndex = m.Index;
        _settings.CaptureSource = "monitor";
        _suppressEvents = true; RadSourceMonitor.IsChecked = true; _suppressEvents = false;
        CaptureSourceStatus.Text = "Capture source: " + m;
        if (_analysis.CaptureRunning) await _analysis.ApplyCaptureSourceAsync();
    }

    private async void BtnListWindows_Click(object sender, RoutedEventArgs e)
    {
        string typed = CmbWindows.Text ?? "";
        var wins = await _analysis.ListWindowsAsync(typed.Trim());
        CmbWindows.Items.Clear();
        foreach (var w in wins) CmbWindows.Items.Add(w);
        CaptureSourceStatus.Text = wins.Count == 0
            ? "No matching windows found. Type part of the game window's title and try again " +
              "(window listing is only available on Windows)."
            : $"{wins.Count} window(s) found. Select the game window in the list.";
    }

    private async void CmbWindows_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressEvents) return;
        string title = (CmbWindows.SelectedItem as WindowEntry)?.Title ?? (CmbWindows.Text ?? "");
        if (string.IsNullOrWhiteSpace(title)) return;
        _settings.CaptureWindowTitle = title;
        _settings.CaptureSource = "window";
        _suppressEvents = true; RadSourceWindow.IsChecked = true; _suppressEvents = false;
        CaptureSourceStatus.Text = "Capture source: window titled '" + title + "'.";
        if (_analysis.CaptureRunning) await _analysis.ApplyCaptureSourceAsync();
    }

    private async void BtnFindWindow_Click(object sender, RoutedEventArgs e)
    {
        string title = (CmbWindows.Text ?? "").Trim();
        if (title.Length == 0) { CaptureSourceStatus.Text = "Type part of the window title first."; return; }
        var wins = await _analysis.ListWindowsAsync(title);
        if (wins.Count == 0)
        {
            CaptureSourceStatus.Text = $"No window whose title contains '{title}' was found. " +
                                       "Make sure the game window is open and not minimised.";
            return;
        }
        var w = wins[0];
        _settings.CaptureWindowTitle = w.Title;
        _settings.CaptureSource = "window";
        _suppressEvents = true; RadSourceWindow.IsChecked = true; _suppressEvents = false;
        CaptureSourceStatus.Text = $"Capturing window '{w.Title}'.";
        if (_analysis.CaptureRunning) await _analysis.ApplyCaptureSourceAsync();
    }
}
