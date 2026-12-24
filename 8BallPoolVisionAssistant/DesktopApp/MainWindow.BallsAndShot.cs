using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;

namespace PoolVision.Desktop;

/// <summary>Manual ball selection/correction and the shot configuration wizard.</summary>
public partial class MainWindow
{
    // ---------------- ball detection and manual selection ----------------
    private void BallGrid_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (BallGrid.SelectedItem is not UI.BallRow row) return;
        _selectedBallId = row.Id;
        _suppressEvents = true;
        var ball = _analysis.Balls.FirstOrDefault(b => b.Id == row.Id);
        ChkHideSelectedOutline.IsChecked = !(ball?.OutlineVisible ?? true);
        int idx = CmbBallClass.Items.Cast<ComboBoxItem>().ToList().FindIndex(i => (string)i.Content == row.BallClass);
        if (idx >= 0) CmbBallClass.SelectedIndex = idx;
        _suppressEvents = false;
    }

    private void BtnSelectBallMode_Click(object sender, RoutedEventArgs e)
    {
        EnsureOverlayForInteraction();
        _selectingBall = true; _addingManualBall = false;
        _overlay?.SetBallSelectionInteraction(true);
        BallDetectionStatus.Text = "Click a ball on the overlay to select it.";
    }

    private void BtnAddManualBall_Click(object sender, RoutedEventArgs e)
    {
        EnsureOverlayForInteraction();
        _addingManualBall = true; _selectingBall = false;
        _overlay?.SetBallSelectionInteraction(true);
        BallDetectionStatus.Text = "Click the position of the missing ball on the overlay.";
    }

    private async void HandleBallClick(Point p)
    {
        if (_addingManualBall)
        {
            string cls = ((CmbBallClass.SelectedItem as ComboBoxItem)?.Content as string) ?? "unknown";
            var resp = await _client.CallAsync("manual_ball", new
            {
                action = "add", center = new[] { p.X, p.Y }, radius = 10.0, ball_class = cls,
            });
            BallDetectionStatus.Text = resp is { Ok: true }
                ? "Ball added manually at the clicked position."
                : "Could not add the ball: " + _client.LastError + " " + _client.LastHint;
            _analysis.AppendLog(BallDetectionStatus.Text);
            _addingManualBall = false;
        }
        else
        {
            var nearest = _analysis.Balls
                .OrderBy(b => Math.Pow(b.Center.X - p.X, 2) + Math.Pow(b.Center.Y - p.Y, 2))
                .FirstOrDefault();
            if (nearest == null)
            {
                BallDetectionStatus.Text = "No tracked ball near that position. Use 'Add ball manually'.";
                return;
            }
            _selectedBallId = nearest.Id;
            BallDetectionStatus.Text = $"Ball #{nearest.Id} selected ({nearest.BallClass}).";
            int idx = BallRows.ToList().FindIndex(r => r.Id == nearest.Id);
            if (idx >= 0) BallGrid.SelectedIndex = idx;
            _settings.TargetBallId = nearest.Id;
            UpdateWizardUi();
        }
        _selectingBall = false;
        _overlay?.SetBallSelectionInteraction(false);
        _analysis.RenderOverlay();
        RefreshUi();
    }

    private async void BtnSetCue_Click(object sender, RoutedEventArgs e)
    {
        if (_selectedBallId == null) { BallDetectionStatus.Text = "Select a ball first."; return; }
        var resp = await _client.CallAsync("manual_ball", new { action = "set_cue", track_id = _selectedBallId });
        BallDetectionStatus.Text = resp is { Ok: true }
            ? $"Ball #{_selectedBallId} is now the cue ball."
            : "Could not set the cue ball: " + _client.LastError;
        _analysis.AppendLog(BallDetectionStatus.Text);
        RefreshUi();
    }

    private async void BtnSetTarget_Click(object sender, RoutedEventArgs e)
    {
        if (_selectedBallId == null) { BallDetectionStatus.Text = "Select a ball first."; return; }
        var resp = await _client.CallAsync("manual_ball", new { action = "set_target", track_id = _selectedBallId });
        _settings.TargetBallId = _selectedBallId;
        BallDetectionStatus.Text = resp is { Ok: true }
            ? $"Ball #{_selectedBallId} is now the target ball."
            : "Could not set the target ball: " + _client.LastError;
        _analysis.AppendLog(BallDetectionStatus.Text);
        UpdateWizardUi();
        _analysis.RenderOverlay();
    }

    private async void BtnClearSelection_Click(object sender, RoutedEventArgs e)
    {
        _selectedBallId = null;
        _settings.TargetBallId = null;
        await _client.CallAsync("manual_ball", new { action = "set_target", track_id = (int?)null });
        BallGrid.SelectedItem = null;
        BallDetectionStatus.Text = "Selection cleared. The cue ball remains the reference ball.";
        UpdateWizardUi();
        _analysis.RenderOverlay();
        RefreshUi();
    }

    private async void BtnRemoveBall_Click(object sender, RoutedEventArgs e)
    {
        if (_selectedBallId == null) { BallDetectionStatus.Text = "Select a ball first."; return; }
        var resp = await _client.CallAsync("manual_ball", new { action = "remove", track_id = _selectedBallId });
        BallDetectionStatus.Text = resp is { Ok: true }
            ? $"Ball #{_selectedBallId} removed from tracking."
            : "Could not remove: " + _client.LastError;
        _selectedBallId = null;
        RefreshUi();
    }

    private async void BtnApplyClass_Click(object sender, RoutedEventArgs e)
    {
        if (_selectedBallId == null) { BallDetectionStatus.Text = "Select a ball first."; return; }
        string cls = ((CmbBallClass.SelectedItem as ComboBoxItem)?.Content as string) ?? "unknown";
        var resp = await _client.CallAsync("manual_ball",
            new { action = "set_class", track_id = _selectedBallId, ball_class = cls });
        BallDetectionStatus.Text = resp is { Ok: true }
            ? $"Ball #{_selectedBallId} reclassified as {cls}."
            : "Could not reclassify: " + _client.LastError;
        _analysis.AppendLog(BallDetectionStatus.Text);
        RefreshUi();
    }

    private async void ChkHideOutline_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressEvents || !IsLoaded || _selectedBallId == null) return;
        bool hide = ChkHideSelectedOutline.IsChecked == true;
        var resp = await _client.CallAsync("manual_ball",
            new { action = "set_outline", track_id = _selectedBallId, visible = !hide });
        bool isCue = _analysis.Balls.FirstOrDefault(b => b.Id == _selectedBallId)?.IsCue == true;
        BallDetectionStatus.Text = hide
            ? $"Outline hidden for ball #{_selectedBallId}. Tracking is unaffected" +
              (isCue ? " - the cue ball is still tracked." : ".")
            : $"Outline shown for ball #{_selectedBallId}.";
        if (resp is not { Ok: true }) BallDetectionStatus.Text = "Could not change the outline: " + _client.LastError;
        _analysis.RenderOverlay();
    }

    private void SliderMinConfidence_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!IsLoaded || MinConfidenceValue == null) return;
        MinConfidenceValue.Text = SliderMinConfidence.Value.ToString("F2");
        _settings.MinDetectionConfidence = SliderMinConfidence.Value;
    }

    // ---------------- shot wizard ----------------
    private void RefreshTargetBallList()
    {
        CmbTargetBall.Items.Clear();
        foreach (var b in _analysis.Balls.Where(x => !x.IsCue))
            CmbTargetBall.Items.Add($"Ball #{b.Id} ({b.BallClass})");
        if (_settings.TargetBallId is int tid)
        {
            var b = _analysis.Balls.FirstOrDefault(x => x.Id == tid);
            if (b != null) CmbTargetBall.SelectedItem = $"Ball #{b.Id} ({b.BallClass})";
        }
    }

    private void UpdateWizardUi()
    {
        WizardStep1.Visibility = _wizardStep == 1 ? Visibility.Visible : Visibility.Collapsed;
        WizardStep2.Visibility = _wizardStep == 2 ? Visibility.Visible : Visibility.Collapsed;
        WizardStep3.Visibility = _wizardStep == 3 ? Visibility.Visible : Visibility.Collapsed;
        WizardStepTitle.Text = _wizardStep switch
        {
            1 => "Step 1 of 3 - Which ball do you want to pocket?",
            2 => "Step 2 of 3 - Which pocket do you want to use?",
            _ => "Step 3 of 3 - What type of shot do you want to analyze?",
        };
        WizardStepHint.Text = _wizardStep switch
        {
            1 => "Pick the target ball from the list, click a ball on the table, or let the assistant choose automatically.",
            2 => "Choose one of the six pockets, or click a pocket directly on the table.",
            _ => "Select the shot type, then calculate. You can go back at any time to change a selection.",
        };
        BtnWizardBack.IsEnabled = _wizardStep > 1;
        BtnWizardNext.IsEnabled = _wizardStep < 3;
        BtnWizardCalculate.IsEnabled = _analysis.Calibration.IsComplete;

        string target = _settings.TargetBallId is int t ? $"ball #{t}" : "not selected";
        string pocket = _settings.PocketIndex is int pi ? $"Pocket {pi + 1}" : "not selected";
        WizardSummary.Text = $"Target: {target}   |   Pocket: {pocket}   |   Shot type: {_settings.ShotType}";
    }

    private void CmbTargetBall_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (CmbTargetBall.SelectedItem is not string s) return;
        var digits = new string(s.Where(char.IsDigit).ToArray());
        if (int.TryParse(digits, out int id)) _settings.TargetBallId = id;
        UpdateWizardUi();
    }

    private void BtnWizardPickBall_Click(object sender, RoutedEventArgs e)
    {
        EnsureOverlayForInteraction();
        _selectingBall = true;
        _overlay?.SetBallSelectionInteraction(true);
        WizardStepHint.Text = "Click the ball you want to pocket on the overlay.";
    }

    private void BtnWizardAutoBall_Click(object sender, RoutedEventArgs e)
    {
        var auto = _analysis.Balls.FirstOrDefault(b => !b.IsCue && b.BallClass is "solid" or "stripe" or "eight")
                   ?? _analysis.Balls.FirstOrDefault(b => !b.IsCue);
        if (auto == null) { WizardStepHint.Text = "No candidate ball detected yet."; return; }
        _settings.TargetBallId = auto.Id;
        _analysis.AppendLog($"Target ball chosen automatically: #{auto.Id} ({auto.BallClass}).");
        UpdateWizardUi();
    }

    private void BtnPocketChoice_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string tag } && int.TryParse(tag, out int idx))
        {
            _settings.PocketIndex = idx;
            _analysis.AppendLog($"Pocket {idx + 1} selected.");
            UpdateWizardUi();
            _analysis.RenderOverlay();
        }
    }

    private void BtnWizardPickPocket_Click(object sender, RoutedEventArgs e)
    {
        EnsureOverlayForInteraction();
        _overlay?.SetBallSelectionInteraction(true);
        WizardStepHint.Text = "Click one of the six pockets (P1-P6) on the overlay.";
    }

    private void ShotType_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressEvents || !IsLoaded) return;
        _settings.ShotType = RadShotDirect.IsChecked == true ? "direct"
            : RadShotBank.IsChecked == true ? "bank"
            : RadShotCombination.IsChecked == true ? "combination"
            : RadShotTrick.IsChecked == true ? "trick" : "automatic";
        UpdateWizardUi();
    }

    private void BtnWizardBack_Click(object sender, RoutedEventArgs e)
    {
        if (_wizardStep > 1) _wizardStep--;
        UpdateWizardUi();
    }

    private void BtnWizardNext_Click(object sender, RoutedEventArgs e)
    {
        if (_wizardStep < 3) _wizardStep++;
        UpdateWizardUi();
    }

    private async void BtnWizardCalculate_Click(object sender, RoutedEventArgs e) => await CalculateShotAsync();
    private async void BtnRecalculate_Click(object sender, RoutedEventArgs e) => await CalculateShotAsync();

    private async Task CalculateShotAsync()
    {
        var cue = _analysis.Balls.FirstOrDefault(b => b.IsCue);
        if (cue == null)
        {
            PredictionSummary.Text = "No cue ball detected. Detect the balls and identify the cue ball first.";
            return;
        }
        if (!_analysis.Calibration.IsComplete)
        {
            PredictionSummary.Text = "Table calibration is incomplete. Complete Table Calibration first.";
            return;
        }
        var target = _settings.TargetBallId is int tid ? _analysis.Balls.FirstOrDefault(b => b.Id == tid) : null;
        target ??= _analysis.Balls.FirstOrDefault(b => !b.IsCue);
        Vector direction = target != null
            ? new Vector(target.WorldPosition.X - cue.WorldPosition.X, target.WorldPosition.Y - cue.WorldPosition.Y)
            : new Vector(1, 0);
        if (direction.Length < 1e-6) direction = new Vector(1, 0);
        direction.Normalize();

        var resp = await _client.CallAsync("predict_shot", new
        {
            balls = _analysis.Balls.Select(b => new
            {
                id = b.Id,
                position = new[] { b.WorldPosition.X, b.WorldPosition.Y },
                ball_class = b.BallClass,
            }).ToArray(),
            cue_id = cue.Id,
            target_id = target?.Id,
            pocket_index = _settings.PocketIndex,
            direction = new[] { direction.X, direction.Y },
            power = _settings.PowerFraction * _settings.InitialSpeedMultiplier,
            spin = new[] { _settings.SpinX, _settings.SpinY },
            shot_type = _settings.ShotType,
        });
        if (resp is not { Ok: true })
        {
            PredictionSummary.Text = "Prediction failed: " + _client.LastError + " " + _client.LastHint;
            return;
        }
        _analysis.SetPrediction(resp.Result.GetRawText());
        try
        {
            var pred = resp.Result.GetProperty("prediction");
            int trajs = pred.GetProperty("trajectories").EnumerateObject().Count();
            int markers = pred.GetProperty("markers").GetArrayLength();
            double t = pred.GetProperty("total_time").GetDouble();
            bool done = pred.GetProperty("completed").GetBoolean();
            var warns = pred.GetProperty("warnings").EnumerateArray()
                .Select(w => w.GetString()).Where(w => !string.IsNullOrEmpty(w)).ToList();
            PredictionSummary.Text =
                $"Predicted {trajs} ball trajectory(ies) with {markers} marker(s) over {t:F2} s of simulated time. " +
                (done ? "All simulated balls came to rest or were pocketed."
                      : "The simulation reached its time limit before every ball stopped.") +
                (warns.Count > 0 ? "\n" + string.Join("\n", warns) : "") +
                "\nNote: the cue-power mapping is ESTIMATED, so exact agreement with the game is not claimed.";
        }
        catch (Exception ex) { PredictionSummary.Text = "Could not read the prediction: " + ex.Message; }
        _analysis.RenderOverlay();
    }

    private void ShotParam_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!IsLoaded || PowerValue == null) return;
        PowerValue.Text = SliderPower.Value.ToString("F2");
        SpinXValue.Text = SliderSpinX.Value.ToString("F2");
        SpinYValue.Text = SliderSpinY.Value.ToString("F2");
        _settings.PowerFraction = SliderPower.Value;
        _settings.SpinX = SliderSpinX.Value;
        _settings.SpinY = SliderSpinY.Value;
        _ = RecalculateSoonAsync();
    }

    private async Task RecalculateSoonAsync()
    {
        if (!_analysis.Calibration.IsComplete || _analysis.Balls.All(b => !b.IsCue)) return;
        await Task.Delay(120);       // debounce rapid slider movement
        await CalculateShotAsync();
    }
}
