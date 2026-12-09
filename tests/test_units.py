import numpy as np
import pandas as pd
import pytest

from bhm.config import FS
from bhm.diagnostics import alarm_summary, diagnose_fault_mode, first_alarm_position
from bhm.features import (
    FEATURE_COLUMNS,
    drop_stopped_snapshots,
    envelope_spectrum,
    peak_ratio,
    snapshot_features,
    time_domain_features,
)
from bhm.health_index import HealthIndexModel
from bhm.physics import fault_frequencies, vector_magnitude
from bhm.rul import add_trend_features, exponential_rul_curve
from bhm.synthetic import synthetic_snapshot
from bhm.config import EXPERIMENTS


def test_fault_frequencies_match_published_ims_values():
    f = fault_frequencies()
    assert f["BPFO"] == pytest.approx(236.4, abs=0.1)
    assert f["BPFI"] == pytest.approx(296.9, abs=0.1)
    assert f["BSF"] == pytest.approx(139.9, abs=0.1)
    assert f["FTF"] == pytest.approx(14.8, abs=0.1)


def test_vector_magnitude():
    assert np.allclose(vector_magnitude(np.array([3.0]), np.array([4.0])), [5.0])


def test_time_features_of_sine_and_noise():
    t = np.arange(FS) / FS
    sine = 2.0 * np.sin(2 * np.pi * 50 * t)
    f = time_domain_features(sine)
    assert f["rms"] == pytest.approx(2 / np.sqrt(2), rel=1e-3)
    assert f["kurtosis"] == pytest.approx(1.5, rel=1e-2)       # sine wave
    assert f["crest"] == pytest.approx(np.sqrt(2), rel=1e-3)
    noise = np.random.default_rng(0).standard_normal(200_000)
    assert time_domain_features(noise)["kurtosis"] == pytest.approx(3.0, abs=0.05)  # Gaussian


def test_snapshot_features_has_all_columns_and_band_energy_lands_in_right_band():
    t = np.arange(20_480) / FS
    x = np.sin(2 * np.pi * 2000 * t)          # 2 kHz tone -> 1-3 kHz band
    feats = snapshot_features([x, x])
    assert list(feats) == FEATURE_COLUMNS and len(FEATURE_COLUMNS) == 21
    bands = {k: v for k, v in feats.items() if k.startswith("band_")}
    assert max(bands, key=bands.get) == "band_1_3khz"


def test_envelope_spectrum_recovers_modulation_frequency():
    t = np.arange(20_480) / FS
    x = (1 + 0.8 * np.cos(2 * np.pi * 120 * t)) * np.sin(2 * np.pi * 5000 * t)
    freqs, amp = envelope_spectrum(x, band=(3000, 7000))
    assert freqs[np.argmax(amp[freqs > 20]) + np.sum(freqs <= 20)] == pytest.approx(120, abs=1.5)


@pytest.mark.parametrize("bearing,mode", [(3, "inner race"), (4, "roller element")])
def test_fault_mode_identified_from_synthetic_defect(bearing, mode):
    rng = np.random.default_rng(1)
    spec = EXPERIMENTS[1]
    signals = [synthetic_snapshot(rng, spec, 0.95, {3: 0.6, 4: 0.6})[:, spec.channels[bearing][0]]
               for _ in range(4)]
    assert diagnose_fault_mode(signals)["mode"] == mode


def test_healthy_bearing_is_undetermined():
    rng = np.random.default_rng(2)
    spec = EXPERIMENTS[1]
    signals = [synthetic_snapshot(rng, spec, 0.95, {3: 0.6, 4: 0.6})[:, 0] for _ in range(4)]
    assert diagnose_fault_mode(signals)["mode"] == "undetermined"


def _am_signal(f_mod, seed, n=20_480, carrier=5000.0, depth=0.8, noise=0.3):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    return (1 + depth * np.cos(2 * np.pi * f_mod * t)) * np.sin(2 * np.pi * carrier * t) \
        + noise * rng.standard_normal(n)


def test_peak_ratio_allows_for_roller_slip():
    # IMS test 2: the outer-race peak sits at ~231 Hz although kinematics give 236.4 Hz.
    freqs, amp = envelope_spectrum(_am_signal(231.0, 0), band=(3000, 7000))
    ratio, peak = peak_ratio(freqs, amp, 236.4)
    assert ratio > 10 and peak == pytest.approx(231.0, abs=1.5)
    far_ratio, _ = peak_ratio(freqs, amp, 231.0 / 0.93)   # a defect frequency 7 % away should not match
    assert far_ratio < ratio / 3


def _cage_modulated_impacts(seed, n=20_480):
    """Irregular roller impacts whose strength rises and falls once per cage revolution."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    impacts = np.zeros(n)
    impacts[rng.choice(n, size=600, replace=False)] = 1.0
    impacts *= 1 + 0.9 * np.cos(2 * np.pi * fault_frequencies()["FTF"] * t)
    tk = np.arange(80) / FS
    ring = np.exp(-tk / 0.0004) * np.sin(2 * np.pi * 4500 * tk)
    return np.convolve(impacts, ring)[:n] + 0.05 * rng.standard_normal(n)


def test_roller_defect_recognised_from_cage_modulation():
    # IMS test 1 bearing 4: a damaged roller rides with the cage, so the envelope shows FTF lines.
    result = diagnose_fault_mode([_cage_modulated_impacts(s) for s in range(4)])
    assert result["mode"] == "roller element"
    assert result["evidence"]["roller element"]["signature"] == "FTF"


def test_stopped_rig_snapshots_are_dropped():
    ts = pd.date_range("2004-01-01", periods=8, freq="10min")
    levels = [(0.1, 0.1)] * 6 + [(0.1, 0.001), (0.002, 0.001)]   # running, one quiet sensor, rig stopped
    rows = [(t, b, rms) for t, pair in zip(ts, levels) for b, rms in zip(("T2-B1", "T2-B2"), pair)]
    df = pd.DataFrame(rows, columns=["timestamp", "bearing_id", "rms"]).assign(experiment=2)
    kept = drop_stopped_snapshots(df)
    assert sorted(kept["timestamp"].unique()) == list(ts[:7])   # only the all-quiet snapshot goes


def test_false_alarms_are_only_those_before_the_failed_bearing():
    t = pd.Timestamp("2004-01-01")
    alarms = pd.DataFrame({
        "bearing_id": ["T1-B1", "T1-B2", "T1-B3", "T1-B4"], "experiment": 1,
        "failed": [False, False, True, False],
        "alarm_time": [t, t + pd.Timedelta(hours=5), t + pd.Timedelta(hours=2), pd.NaT],
        "lead_time_hours": [np.nan, np.nan, 30.0, np.nan],
    })
    s = alarm_summary(alarms)
    assert s["healthy_alarms_before_failure_alarm"] == ["T1-B1"]
    assert s["healthy_alarms_after_failure_alarm"] == ["T1-B2"]
    assert s["first_alarm_on_failed_bearing"] == 0 and s["median_lead_hours"] == 30.0


def test_first_alarm_needs_consecutive_exceedances():
    hi = np.array([0, 2, 2, 0, 2, 2, 2, 0], dtype=float)
    assert first_alarm_position(hi, persistence=3) == 6
    assert first_alarm_position(hi, persistence=2) == 2
    assert first_alarm_position(hi, persistence=4) is None


def test_health_index_separates_shifted_data():
    rng = np.random.default_rng(3)
    cols = ["rms", "kurtosis", "skew"]

    def healthy(n):
        return pd.DataFrame({"rms": rng.lognormal(0, 0.05, n), "kurtosis": rng.normal(3, 0.1, n),
                             "skew": rng.normal(0, 0.05, n)})

    base = healthy(500)
    model = HealthIndexModel(cols).fit(base)
    # New healthy data should exceed the limit about 1 % of the time (out-of-fold calibration).
    assert np.mean(model.health_index(healthy(20_000)) > 1) == pytest.approx(0.01, abs=0.006)
    shifted = base.assign(rms=base["rms"] * 3, kurtosis=base["kurtosis"] + 2)
    assert np.all(model.health_index(shifted) > 1)


def test_exponential_rul_on_perfect_exponential():
    hours = np.arange(0, 21, 1.0)
    log_hi = 0.1 * hours                       # HI = 10**(0.1 t)
    preds = exponential_rul_curve(hours, log_hi, log_hi_fail=3.0)
    assert preds[10] == pytest.approx(20.0, abs=1e-6)   # reaches 3.0 at t = 30
    assert np.isnan(preds[0])                            # too few points yet


def test_rolling_slope_matches_linear_trend():
    ts = pd.date_range("2004-01-01", periods=100, freq="10min")
    hours = np.arange(100) / 6.0
    g = pd.DataFrame({"timestamp": ts, "hours": hours, "log_hi": 0.5 * hours + 1.0})
    out = add_trend_features(g)
    assert np.allclose(out["log_hi_slope_6h"].iloc[10:], 0.5)
