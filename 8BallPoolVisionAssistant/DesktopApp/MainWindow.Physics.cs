using System.Windows;
using PoolVision.Physics.BallPhysics;

namespace PoolVision.Desktop;

/// <summary>Physics calibration menu (speed, friction, restitution, spin, quality).</summary>
public partial class MainWindow
{
    private void SpeedPreset_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressEvents || !IsLoaded) return;
        string preset = RadSpeedLow.IsChecked == true ? PhysicsPresets.Low
            : RadSpeedHigh.IsChecked == true ? PhysicsPresets.High : PhysicsPresets.Medium;
        _settings.SpeedPreset = preset;
        PhysicsPresets.Apply(_settings.Physics, preset);
        _settings.InitialSpeedMultiplier = 1.0;
        _suppressEvents = true;
        SliderSpeedMult.Value = 1.0;
        _suppressEvents = false;
        UpdateSpeedPresetInfo();
        _ = PushPhysicsAsync();
    }

    private void BtnSetCustomSpeed_Click(object sender, RoutedEventArgs e)
    {
        if (!double.TryParse(TxtSpeedCustom.Text, out double v) || v <= 0)
        {
            SettingsStatus.Text = "Enter a positive numeric value for the custom speed multiplier.";
            return;
        }
        _settings.InitialSpeedMultiplier = Math.Clamp(v, 0.05, 5.0);
        _suppressEvents = true;
        SliderSpeedMult.Value = Math.Clamp(_settings.InitialSpeedMultiplier, 0.1, 3.0);
        _suppressEvents = false;
        SpeedMultValue.Text = _settings.InitialSpeedMultiplier.ToString("F2");
        _analysis.AppendLog($"Custom simulation speed multiplier set to {_settings.InitialSpeedMultiplier:F2} " +
                            "(this changes the simulation's assumed initial velocity, not the game's speed).");
        _ = PushPhysicsAsync();
    }

    private async void Physics_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressEvents || !IsLoaded) return;
        ApplyPhysicsFromUi();
        await PushPhysicsAsync();
    }

    private void ApplyPhysicsFromUi()
    {
        var p = _settings.Physics;
        p.RollingDeceleration = SliderFriction.Value;
        p.UseCustomCushionReflect = ChkCustomCushion.IsChecked == true;
        p.CustomCushionReflect = SliderCushion.Value;
        p.CushionNormalReflect = SliderCushion.Value;
        p.BallRestitution = SliderBallRest.Value;
        p.EnableSpin = ChkEnableSpin.IsChecked == true;
        p.MaxCueSpin = SliderSpinScale.Value;
        _settings.InitialSpeedMultiplier = SliderSpeedMult.Value;
        if (double.TryParse(TxtSlipCoeff.Text, out double slip)) p.SlipFrictionCoeff = slip;
        if (double.TryParse(TxtSpinDecay.Text, out double decay)) p.VerticalSpinDecayRate = decay;
        FrictionValue.Text = SliderFriction.Value.ToString("F3");
        CushionValue.Text = SliderCushion.Value.ToString("F3");
        BallRestValue.Text = SliderBallRest.Value.ToString("F3");
        SpinScaleValue.Text = SliderSpinScale.Value.ToString("F2");
        SpeedMultValue.Text = SliderSpeedMult.Value.ToString("F2");
        UpdateProvenance();
        _analysis.RefreshStaticStatus();
    }

    private async Task PushPhysicsAsync()
    {
        ApplyPhysicsFromUi();
        var p = _settings.Physics;
        var resp = await _client.CallAsync("set_physics", new
        {
            physics = new
            {
                rolling_deceleration = p.RollingDeceleration,
                slip_friction_coeff = p.SlipFrictionCoeff,
                slip_friction_linear = p.SlipFrictionLinear,
                vertical_spin_decay_rate = p.VerticalSpinDecayRate,
                cushion_normal_reflect = p.CushionNormalReflect,
                use_custom_cushion_reflect = p.UseCustomCushionReflect,
                custom_cushion_reflect = p.CustomCushionReflect,
                ball_restitution = p.BallRestitution,
                enable_spin = p.EnableSpin,
                max_cue_speed = p.MaxCueSpeed * _settings.InitialSpeedMultiplier,
                max_cue_spin = p.MaxCueSpin,
                substeps_per_tick = p.SubstepsPerTick,
            },
        });
        SettingsStatus.Text = resp is { Ok: true }
            ? "Physics parameters applied. Trajectories recalculated."
            : "Could not apply physics: " + _client.LastError + " " + _client.LastHint;
        _analysis.State.SimulationSettingsSummary =
            $"power {_settings.PowerFraction:F2} | speed x{_settings.InitialSpeedMultiplier:F2} | " +
            $"friction {p.RollingDeceleration:F3} | cushion {p.EffectiveCushionReflect:F3} | " +
            $"ball-ball {p.BallRestitution:F3} | {_settings.QualityPreset}";
        await RecalculateSoonAsync();     // requirement 10: settings changes recalculate paths
    }

    private void Quality_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressEvents || !IsLoaded) return;
        string q = RadQualityMax.IsChecked == true ? PhysicsPresets.MaximumDetail
            : RadQualityHigh.IsChecked == true ? PhysicsPresets.HighAccuracy : PhysicsPresets.Balanced;
        _settings.QualityPreset = q;
        PhysicsPresets.Apply(_settings.Physics, q);
        UpdateQualityInfo();
        _ = PushPhysicsAsync();
    }

    private void UpdateQualityInfo()
    {
        int sub = _settings.Physics.SubstepsPerTick;
        QualityInfo.Text = $"{_settings.QualityPreset}: {sub} sub-step(s) per 0.005 s physics tick. " +
                           "More sub-steps reduce numerical error but take longer to compute. " +
                           "The reference source itself uses a single fixed 0.005 s tick.";
    }

    private void UpdateSpeedPresetInfo()
    {
        SpeedPresetInfo.Text =
            $"{_settings.SpeedPreset} preset: assumed maximum cue speed {_settings.Physics.MaxCueSpeed:F1} " +
            "world units per second at power 1.0. This value is ESTIMATED - the reference source reads the real " +
            "maximum power from game memory, which this application never does. Calibrate it with the " +
            "observed-speed measurement or the Validation page.";
    }

    private void UpdateProvenance()
    {
        ProvenanceInfo.Text =
            "CONFIRMED from the supplied reference source (src/Prediction.cpp, src/Ball.h, src/TableInfo.h, src/const.h):\n" +
            "  ball radius 3.800475 | table 254 x 127 | pocket radius 8.0 | tick 0.005 s\n" +
            "  rolling deceleration 10.878 | sliding coefficients 196 and 0.00145772594752187\n" +
            "  cushion normal reflection 0.804 | spin couplings 2.5/r and 0.54/r | vertical spin decay 9.8\n" +
            "  pocket attraction 120 and falling pull 1.5 | equal-mass elastic ball collision\n\n" +
            "ESTIMATED (not available in the supplied source - the original reads these from game memory):\n" +
            "  maximum cue power -> initial speed mapping | spin magnitude scale\n" +
            "  table shape polygon and real pocket positions (replaced by your screen calibration)\n\n" +
            "This application therefore does NOT claim to reproduce the game's physics exactly. " +
            "See Documentation/PHYSICS_AUDIT.md.";
    }

    private void BtnResetPhysics_Click(object sender, RoutedEventArgs e)
    {
        _settings.Physics = new PhysicsParams();
        _suppressEvents = true;
        SliderFriction.Value = _settings.Physics.RollingDeceleration;
        SliderCushion.Value = _settings.Physics.CushionNormalReflect;
        SliderBallRest.Value = _settings.Physics.BallRestitution;
        SliderSpinScale.Value = _settings.Physics.MaxCueSpin;
        SliderSpeedMult.Value = 1.0;
        ChkCustomCushion.IsChecked = false;
        ChkEnableSpin.IsChecked = true;
        TxtSlipCoeff.Text = _settings.Physics.SlipFrictionCoeff.ToString();
        TxtSpinDecay.Text = _settings.Physics.VerticalSpinDecayRate.ToString();
        _suppressEvents = false;
        ApplyPhysicsFromUi();
        _ = PushPhysicsAsync();
        SettingsStatus.Text = "Physics parameters reset to the reference defaults.";
    }

    private void BtnSaveSettings_Click(object sender, RoutedEventArgs e)
    {
        if (_settings.Save(out string err))
        {
            SettingsStatus.Text = "Settings saved locally to " + Settings.AppSettings.SettingsDirectory;
            _analysis.AppendLog("Settings saved.");
        }
        else SettingsStatus.Text = "Could not save settings: " + err;
    }

    // ---- observed-speed estimation: measures real screen movement, does NOT change the game ----
    private void BtnStartObservedSpeed_Click(object sender, RoutedEventArgs e)
    {
        _measuringObservedSpeed = true;
        _observedSpeedSamples.Clear();
        ObservedSpeedResult.Text = "Measuring... strike the cue ball in your own game window and let it roll.";
        _analysis.AppendLog("Observed-speed measurement started (uses tracked screen movement).");
    }

    private async void BtnStopObservedSpeed_Click(object sender, RoutedEventArgs e)
    {
        _measuringObservedSpeed = false;
        if (_observedSpeedSamples.Count < 3)
        {
            ObservedSpeedResult.Text =
                $"Only {_observedSpeedSamples.Count} speed sample(s) captured. Start the overlay, make sure the " +
                "cue ball is tracked, then strike a shot while measuring.";
            return;
        }
        var values = _observedSpeedSamples.OrderBy(v => v).ToList();
        double median = values[values.Count / 2];
        int i90 = Math.Min(values.Count - 1, (int)(values.Count * 0.9));
        double p90 = values[i90];
        double sx = _analysis.Calibration.RectWidth / Math.Max(1e-6, _analysis.Calibration.TableWidth);
        double worldMedian = sx > 0 ? median / sx : 0;
        double worldP90 = sx > 0 ? p90 / sx : 0;
        ObservedSpeedResult.Text =
            $"Measured {values.Count} sample(s). Cue-ball speed: median {median:F1} px/s ({worldMedian:F1} table units/s), " +
            $"90th percentile {p90:F1} px/s ({worldP90:F1} table units/s).\n" +
            "This is the OBSERVED speed in your own game window, estimated from screen movement - it does not " +
            "change the game. Applying it sets the simulation's assumed maximum cue speed so predictions match " +
            "what you actually observed.";
        if (worldP90 > 1)
        {
            _settings.Physics.MaxCueSpeed = worldP90 / Math.Max(0.05, _settings.PowerFraction);
            UpdateSpeedPresetInfo();
            _analysis.AppendLog($"Simulation maximum cue speed calibrated to {_settings.Physics.MaxCueSpeed:F1} " +
                                "from observed movement.");
            await PushPhysicsAsync();
        }
    }

    /// <summary>Called from the detection loop while measuring observed speed.</summary>
    internal void RecordObservedSpeed(double speedPxPerSec)
    {
        if (_measuringObservedSpeed && speedPxPerSec > 1.0) _observedSpeedSamples.Add(speedPxPerSec);
    }

    /// <summary>Called from the detection loop while recording for validation.</summary>
    internal void RecordObservedPositions()
    {
        if (!_recording) return;
        double t = (DateTime.UtcNow - _recordStart).TotalSeconds;
        foreach (var b in _analysis.Balls)
            _observed.Add(new ObservedSampleRow
            { T = t, BallId = b.Id, X = b.WorldPosition.X, Y = b.WorldPosition.Y });
    }
}
