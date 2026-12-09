"""Full pipeline on small IMS-format synthetic data: checks the plumbing, not real-world accuracy."""
import json

import pytest

from bhm.pipeline import run_analysis, run_extract
from bhm.synthetic import generate_synthetic_ims


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = tmp_path_factory.mktemp("ims")
    generate_synthetic_ims(root / "raw", n_files=160, n_samples=8192, seed=0)
    features = run_extract(root / "raw", root / "features.parquet", workers=1)
    out = root / "reports"
    run_analysis(features, out)
    return out, json.loads((out / "results.json").read_text())


def test_outputs_written(results):
    out, _ = results
    for name in ["results.md", "results.json", "dashboard.html", "health_index.csv", "rul_predictions.csv",
                 "figures/health_index.png", "figures/envelope_spectra.png", "figures/rul_predictions.png"]:
        assert (out / name).exists(), name
    assert "SYNTHETIC DATA" in (out / "results.md").read_text()


def test_data_summary(results):
    _, r = results
    assert r["data"]["synthetic"] is True
    assert r["data"]["n_snapshots"] == 3 * 160
    assert r["data"]["n_bearings"] == 12
    assert r["data"]["n_features"] == 21


def test_every_failure_is_detected_early_and_identified(results):
    _, r = results
    failed = [b for b in r["bearings"] if b["failed"]]
    assert len(failed) == 4
    for b in failed:
        assert b["lead_time_hours"] is not None and b["lead_time_hours"] > 2, b
        assert b["mode_correct"] is True, b
        c = r["confirmations"][b["bearing_id"]]
        assert c is not None and c["correct"] is True, (b["bearing_id"], c)
        assert 0 < c["lead_time_hours"] <= b["lead_time_hours"] + 1e-6


def test_failed_bearing_alarms_first_and_no_false_alarms(results):
    _, r = results
    s = r["alarm_summary"]
    assert s["first_alarm_on_failed_bearing"] == s["n_tests"] == 3
    assert s["healthy_alarms_before_failure_alarm"] == []
    assert len(r["alarm_sensitivity"]) == 4


def test_rul_models_evaluated(results):
    _, r = results
    summary = r["rul"]["summary"]
    assert set(summary) == {"baseline", "exponential", "random_forest"}
    assert all(v["mae_hours"] is not None for v in summary.values())
