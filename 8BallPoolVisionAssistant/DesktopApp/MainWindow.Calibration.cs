using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using PoolVision.Desktop.Services;
using PoolVision.Desktop.UI;

namespace PoolVision.Desktop;

/// <summary>Table and pocket calibration (automatic detection plus manual alignment).</summary>
public partial class MainWindow
{
    private async void BtnDetectTable_Click(object sender, RoutedEventArgs e)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var resp = await _client.CallAsync("detect_table", new { apply = false });
        if (resp is not { Ok: true })
        {
            TableDetectionResult.Text = "Table detection failed: " + _client.LastError + " " + _client.LastHint;
            _analysis.AppendLog(TableDetectionResult.Text);
            return;
        }
        _lastDetectionJson = resp.Result.GetRawText();
        try
        {
            var det = resp.Result.GetProperty("detection");
            bool found = det.GetProperty("found").GetBoolean();
            double conf = det.GetProperty("confidence").GetDouble();
            string reason = det.GetProperty("reason").GetString() ?? "";
            int pockets = det.GetProperty("pockets").GetArrayLength();
            if (!found) { TableDetectionResult.Text = $"No table detected. {reason}"; return; }
            var rect = det.GetProperty("rect");
            double w = rect.GetProperty("width").GetDouble();
            double h = rect.GetProperty("height").GetDouble();
            TableDetectionResult.Text =
                $"Table detected in {sw.ElapsedMilliseconds} ms. Area {w:F0} x {h:F0} px, confidence {conf:F2}, " +
                $"aspect {w / Math.Max(1, h):F2} (expected 2.00 from the reference 254x127 dimensions). " +
                $"Pockets found: {pockets}/6. {reason}";
            ApplyDetectionToModel(det);
        }
        catch (Exception ex) { TableDetectionResult.Text = "Could not read the detection result: " + ex.Message; }
        RefreshPocketGrid();
        RefreshUi();
    }

    private void BtnApplyDetection_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrEmpty(_lastDetectionJson)) { TableDetectionResult.Text = "Run automatic detection first."; return; }
        try
        {
            using var doc = JsonDocument.Parse(_lastDetectionJson);
            ApplyDetectionToModel(doc.RootElement.GetProperty("detection"));
        }
        catch (Exception ex) { TableDetectionResult.Text = "Could not apply: " + ex.Message; }
        RefreshPocketGrid();
        RefreshUi();
    }

    private void ApplyDetectionToModel(JsonElement det)
    {
        if (!det.GetProperty("found").GetBoolean()) return;
        var rect = det.GetProperty("rect");
        double left = rect.GetProperty("left").GetDouble();
        double top = rect.GetProperty("top").GetDouble();
        double w = rect.GetProperty("width").GetDouble();
        double h = rect.GetProperty("height").GetDouble();
        double conf = det.GetProperty("confidence").GetDouble();
        List<Point>? corners = null;
        if (det.TryGetProperty("corners", out var cs) && cs.ValueKind == JsonValueKind.Array)
            corners = cs.EnumerateArray().Select(c => new Point(c[0].GetDouble(), c[1].GetDouble())).ToList();
        var pockets = new List<(Point, double)>();
        foreach (var p in det.GetProperty("pockets").EnumerateArray())
        {
            var c = p.GetProperty("center");
            pockets.Add((new Point(c[0].GetDouble(), c[1].GetDouble()), p.GetProperty("radius").GetDouble()));
        }
        bool applied = _analysis.Calibration.ApplyAutomatic(left, top, w, h, corners, conf, pockets);
        TableDetectionResult.Text += applied
            ? " Applied as the active calibration."
            : " NOT applied: " + _analysis.Calibration.Notes;
        _analysis.AppendLog("Table detection " + (applied ? "applied." : "ignored (" + _analysis.Calibration.Notes + ")"));
        _analysis.RenderOverlay();
    }

    private void EnsureOverlayForInteraction()
    {
        if (_overlay == null) BtnStartOverlay_Click(this, new RoutedEventArgs());
        _overlay?.SetVisible(true);
        _overlay?.SetClickThrough(false);
    }

    private void BtnPickCorners_Click(object sender, RoutedEventArgs e)
    {
        EnsureOverlayForInteraction();
        _pickingCorners = true; _placingPockets = false;
        _analysis.Calibration.Corners = null;
        _analysis.Calibration.Source = "manual";
        _overlay?.SetCalibrationInteraction(true);
        _analysis.AppendLog("Click the four table corners on the overlay in order: top-left, top-right, bottom-right, bottom-left.");
        CalibrationStatus.Text = "Click corner 1 of 4 (top-left) on the overlay.";
    }

    private void BtnDragLines_Click(object sender, RoutedEventArgs e)
    {
        EnsureOverlayForInteraction();
        _pickingCorners = false;
        _overlay?.SetCalibrationInteraction(true);
        CalibrationStatus.Text = "Drag the corner handles (C1-C4) and pocket circles (P1-P6) on the overlay. " +
                                "Boundary lines follow the corners.";
        _analysis.AppendLog("Boundary-line dragging enabled on the overlay.");
    }

    private void BtnPlacePockets_Click(object sender, RoutedEventArgs e)
    {
        EnsureOverlayForInteraction();
        _placingPockets = true; _pickingCorners = false;
        _overlay?.SetCalibrationInteraction(true);
        _analysis.AppendLog("Click each pocket position on the overlay in order P1..P6.");
        CalibrationStatus.Text = "Click pocket P1 (bottom-left) on the overlay, then P2..P6.";
    }

    private void BtnAutoPlacePockets_Click(object sender, RoutedEventArgs e)
    {
        var c = _analysis.Calibration;
        if (c.RectWidth <= 1)
        {
            CalibrationStatus.Text = "Set the table area first (automatic detection or manual corners).";
            return;
        }
        c.AutoPlacePockets();
        _analysis.AppendLog("Six pocket markers P1-P6 placed on the current table area.");
        RefreshPocketGrid();
        _analysis.RenderOverlay();
        RefreshUi();
    }

    private void BtnResetCalibration_Click(object sender, RoutedEventArgs e)
    {
        _analysis.Calibration.Reset();
        _pickingCorners = false; _placingPockets = false;
        _overlay?.SetCalibrationInteraction(false);
        _analysis.AppendLog("Calibration reset.");
        RefreshPocketGrid();
        _analysis.RenderOverlay();
        RefreshUi();
    }

    private void BtnApplyTableSize_Click(object sender, RoutedEventArgs e)
    {
        if (double.TryParse(TxtTableWidth.Text, out double w) && double.TryParse(TxtTableHeight.Text, out double h)
            && w > 0 && h > 0)
        {
            _analysis.Calibration.TableWidth = w;
            _analysis.Calibration.TableHeight = h;
            if (double.TryParse(TxtCushionInset.Text, out double inset))
                _analysis.Calibration.CushionInset = inset;
            _analysis.AppendLog($"Table size set to {w} x {h} world units, cushion inset {TxtCushionInset.Text} px.");
            _analysis.RenderOverlay();
        }
        else CalibrationStatus.Text = "Table width and height must be positive numbers.";
        RefreshUi();
    }

    private void OnPocketMarkerDragged(int index, Point p) => Dispatcher.BeginInvoke(() =>
    {
        _analysis.Calibration.MovePocket(index, p);
        _analysis.RenderOverlay();
        RefreshPocketGrid();
    });

    private void OnCornerDragged(int index, Point p) => Dispatcher.BeginInvoke(() =>
    {
        _analysis.Calibration.MoveCorner(index, p);
        _analysis.RenderOverlay();
        UpdateCalibrationStatus();
    });

    private void OnPocketSelected(int index) => Dispatcher.BeginInvoke(() =>
    {
        _settings.PocketIndex = index;
        _analysis.AppendLog($"Pocket {index + 1} selected for the shot.");
        UpdateWizardUi();
        _analysis.RenderOverlay();
    });

    private void OnOverlayClicked(Point p) => Dispatcher.BeginInvoke(() =>
    {
        if (_pickingCorners)
        {
            var corners = _analysis.Calibration.Corners?.ToList() ?? new List<Point>();
            corners.Add(p);
            _analysis.Calibration.Corners = corners;
            if (corners.Count >= 4)
            {
                _analysis.Calibration.SetCorners(corners.Take(4).ToList());
                _pickingCorners = false;
                _analysis.AppendLog("Four table corners set manually.");
                CalibrationStatus.Text = "Four corners set. Now place the six pocket markers.";
            }
            else CalibrationStatus.Text = $"Click corner {corners.Count + 1} of 4 on the overlay.";
            _analysis.RenderOverlay();
            return;
        }
        if (_placingPockets)
        {
            int index = Math.Min(5, _analysis.Calibration.Pockets.Count);
            _analysis.Calibration.PlacePocket(index, p);
            _analysis.AppendLog($"Pocket P{index + 1} placed manually at ({p.X:F0}, {p.Y:F0}).");
            if (_analysis.Calibration.Pockets.Count >= 6)
            {
                _placingPockets = false;
                _overlay?.SetCalibrationInteraction(false);
                CalibrationStatus.Text = "All six pocket markers P1-P6 placed. Manual calibration is complete.";
            }
            else CalibrationStatus.Text = $"Click pocket P{_analysis.Calibration.Pockets.Count + 1} on the overlay.";
            RefreshPocketGrid();
            _analysis.RenderOverlay();
            RefreshUi();
            return;
        }
        if (_selectingBall || _addingManualBall) HandleBallClick(p);
    });

    private void RefreshPocketGrid()
    {
        PocketRows.Clear();
        var c = _analysis.Calibration;
        for (int i = 0; i < 6; i++)
        {
            var p = c.Pockets.FirstOrDefault(q => q.Index == i);
            PocketRows.Add(new PocketRow
            {
                Index = i, Label = $"P{i + 1}", X = p?.X ?? 0, Y = p?.Y ?? 0, Radius = p?.Radius ?? 0,
                Meaning = PocketNames.Meanings[i],
            });
        }
    }

    private void BtnApplyPocketEdits_Click(object sender, RoutedEventArgs e)
    {
        foreach (var row in PocketRows)
            if (row.Radius > 0 && (row.X != 0 || row.Y != 0))
                _analysis.Calibration.PlacePocket(row.Index, new Point(row.X, row.Y), row.Radius);
        _analysis.AppendLog("Pocket marker edits applied.");
        _analysis.RenderOverlay();
        RefreshUi();
    }

    private void SliderPocketRadius_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!IsLoaded || PocketRadiusValue == null) return;
        PocketRadiusValue.Text = $"{SliderPocketRadius.Value:F0} px";
        if (PocketGrid.SelectedItem is PocketRow row)
        {
            _analysis.Calibration.ResizePocket(row.Index, SliderPocketRadius.Value);
            row.Radius = SliderPocketRadius.Value;
            _analysis.RenderOverlay();
        }
    }

    private void BtnSaveCalibration_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            _analysis.Calibration.DpiScale = _overlay?.DpiScale ?? 1.0;
            string path = _analysis.Store.Save(_analysis.Calibration, TxtProfileName.Text);
            ProfileStatus.Text = "Calibration saved to " + path;
            _analysis.AppendLog("Calibration profile saved: " + TxtProfileName.Text);
            RefreshProfileList();
        }
        catch (Exception ex) { ProfileStatus.Text = "Could not save the calibration: " + ex.Message; }
    }

    private void BtnLoadCalibration_Click(object sender, RoutedEventArgs e)
    {
        string name = (CmbProfiles.SelectedItem as string) ?? TxtProfileName.Text;
        var loaded = _analysis.Store.Load(name);
        if (loaded == null) { ProfileStatus.Text = $"No saved calibration named '{name}' was found."; return; }
        CopyCalibration(loaded, _analysis.Calibration);
        ProfileStatus.Text = $"Calibration '{name}' reloaded ({loaded.Pockets.Count} pockets).";
        _analysis.AppendLog("Calibration profile loaded: " + name);
        RefreshPocketGrid();
        _analysis.RenderOverlay();
        RefreshUi();
    }

    private static void CopyCalibration(CalibrationModel from, CalibrationModel to)
    {
        to.Name = from.Name; to.Source = from.Source;
        to.Corners = from.Corners?.ToList();
        to.RectLeft = from.RectLeft; to.RectTop = from.RectTop;
        to.RectWidth = from.RectWidth; to.RectHeight = from.RectHeight;
        to.CushionLeft = from.CushionLeft; to.CushionRight = from.CushionRight;
        to.CushionTop = from.CushionTop; to.CushionBottom = from.CushionBottom;
        to.CushionInset = from.CushionInset;
        to.TableWidth = from.TableWidth; to.TableHeight = from.TableHeight;
        to.DpiScale = from.DpiScale;
        to.Pockets = from.Pockets.Select(p => new PocketMarkerModel
        { Index = p.Index, X = p.X, Y = p.Y, Radius = p.Radius }).ToList();
        to.Notes = from.Notes;
    }

    private void BtnRefreshProfiles_Click(object sender, RoutedEventArgs e) => RefreshProfileList();

    private void RefreshProfileList()
    {
        CmbProfiles.Items.Clear();
        foreach (var p in _analysis.Store.ListProfiles()) CmbProfiles.Items.Add(p);
        if (CmbProfiles.Items.Count > 0) CmbProfiles.SelectedIndex = 0;
    }
}
