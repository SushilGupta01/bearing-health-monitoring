"""End-to-end pipeline: features -> health index -> alarms -> fault mode -> RUL -> report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .config import (
    ALARM_PERCENTILE,
    ALARM_PERSISTENCE,
    BASELINE_WINDOW,
    FS,
    PCA_VARIANCE,
    RADIAL_LOAD_LB,
    SHAFT_RPM,
)
from .dashboard import build_dashboard
from .diagnostics import alarm_summary, confirm_faults, detect_alarms, diagnose_bearings
from .features import FEATURE_COLUMNS, add_labels, drop_stopped_snapshots, extract_features
from .health_index import fit_health_indices
from .loader import discover_experiments
from .physics import fault_frequencies
from .rul import build_rul_dataset, evaluate_rul, rf_feature_columns
from .synthetic import SYNTHETIC_MARKER


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _meta_path(features_path: Path) -> Path:
    return features_path.with_suffix(".meta.json")


# --- Step 1: features -------------------------------------------------------------------
def run_extract(data_root: str | Path, features_path: str | Path, workers: int | None = None) -> Path:
    data_root, features_path = Path(data_root), Path(features_path)
    folders = discover_experiments(data_root)
    _log("Found tests: " + ", ".join(f"test {k} -> {v}" for k, v in sorted(folders.items())))
    df = extract_features(folders, workers=workers)
    features_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(features_path, index=False)
    _meta_path(features_path).write_text(json.dumps({
        "data_root": str(data_root.resolve()),
        "synthetic": (data_root / SYNTHETIC_MARKER).exists(),
        "folders": {str(k): str(v) for k, v in folders.items()},
    }, indent=2))
    _log(f"Saved {len(df):,} rows ({df['timestamp'].nunique():,} snapshots) to {features_path}")
    return features_path


# --- Step 2: analysis --------------------------------------------------------------------
def run_analysis(features_path: str | Path, out_dir: str | Path,
                 baseline_window: tuple[float, float] = BASELINE_WINDOW,
                 persistence: int = ALARM_PERSISTENCE, percentile: float = ALARM_PERCENTILE,
                 diagnose: bool = True) -> dict:
    features_path, out_dir = Path(features_path), Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(_meta_path(features_path).read_text()) if _meta_path(features_path).exists() else {}
    synthetic = bool(meta.get("synthetic", False))

    raw = add_labels(drop_stopped_snapshots(pd.read_parquet(features_path)))
    _log("Fitting health indices ...")
    df, models = fit_health_indices(raw, FEATURE_COLUMNS, baseline_window, PCA_VARIANCE, percentile)
    alarms = detect_alarms(df, baseline_end=baseline_window[1], persistence=persistence)
    summary = alarm_summary(alarms)
    _log("Checking how the alarms depend on the settings ...")
    sensitivity = alarm_sensitivity(raw, percentile)

    diagnoses: dict[str, dict] = {}
    confirmations: dict[str, dict] = {}
    if diagnose:
        _log("Checking envelope spectra for failure modes ...")
        try:
            diagnoses = diagnose_bearings(df, alarms)
            _log("Scanning post-alarm windows for the first confirmed fault signature ...")
            confirmations = confirm_faults(df, alarms)
        except FileNotFoundError as exc:
            _log(f"  skipped: raw snapshot files not found ({exc}).")

    _log("Evaluating RUL models (leave-one-bearing-out) ...")
    rul_df = build_rul_dataset(df, alarms, models, FEATURE_COLUMNS)
    rul_eval = evaluate_rul(rul_df, rf_feature_columns(FEATURE_COLUMNS))
    rul_pred, rul_per_bearing, rul_summary = rul_eval if rul_eval else (None, None, None)

    _log("Writing figures, dashboard and results ...")
    figures = [
        plots.plot_feature_trends(df, fig_dir / "feature_trends.png"),
        plots.plot_histograms(df, baseline_window, fig_dir / "kurtosis_histograms.png"),
        plots.plot_health_index(df, alarms, fig_dir / "health_index.png"),
        plots.plot_envelope_spectra(diagnoses, fig_dir / "envelope_spectra.png"),
        plots.plot_rul(rul_pred, fig_dir / "rul_predictions.png"),
    ]
    title = "Bearing health monitoring" + (" (SYNTHETIC DATA)" if synthetic else " - NASA IMS")
    build_dashboard(df, alarms, rul_pred, out_dir / "dashboard.html", title=title)

    df[["bearing_id", "timestamp", "life_frac", "hi", "rms", "kurtosis"]].to_csv(
        out_dir / "health_index.csv", index=False)
    if rul_pred is not None:
        rul_pred.to_csv(out_dir / "rul_predictions.csv", index=False)

    results = _collect_results(df, alarms, diagnoses, rul_per_bearing, rul_summary, synthetic,
                               baseline_window, persistence, percentile)
    results["alarm_summary"] = summary
    results["alarm_sensitivity"] = sensitivity
    results["confirmations"] = {
        bid: None if c is None else {
            "time": str(c["time"]), "mode": c["mode"], "correct": c["correct"],
            "lead_time_hours": c["lead_time_hours"],
            "evidence": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in c["evidence"].items()},
        } for bid, c in confirmations.items()
    }
    results["figures"] = [str(p.relative_to(out_dir)) for p in figures if p is not None]
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    (out_dir / "results.md").write_text(results_markdown(results))
    _log(f"Done. Open {out_dir / 'results.md'} and {out_dir / 'dashboard.html'}")
    return results


def alarm_sensitivity(raw: pd.DataFrame, percentile: float = ALARM_PERCENTILE,
                      baselines=((0.05, 0.30), (0.05, 0.50)), persistences=(3, 6)) -> list[dict]:
    """Re-run detection under other settings, so the report shows how much the results depend on them."""
    rows = []
    for baseline in baselines:
        df, _ = fit_health_indices(raw, FEATURE_COLUMNS, baseline, PCA_VARIANCE, percentile)
        for persistence in persistences:
            s = alarm_summary(detect_alarms(df, baseline_end=baseline[1], persistence=persistence))
            rows.append({
                "baseline_window": list(baseline), "persistence": persistence,
                "first_alarm_on_failed_bearing": s["first_alarm_on_failed_bearing"], "n_tests": s["n_tests"],
                "failures_detected": s["failures_detected"], "n_failures": s["n_failures"],
                "median_lead_hours": s["median_lead_hours"],
                "false_alarms": len(s["healthy_alarms_before_failure_alarm"]), "n_healthy": s["n_healthy"],
            })
    return rows


def _f(x) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def _collect_results(df, alarms, diagnoses, rul_per_bearing, rul_summary, synthetic,
                     baseline_window, persistence, percentile) -> dict:
    snapshots = df.groupby("experiment")["timestamp"].nunique()
    experiments = {}
    for e, g in df.groupby("experiment"):
        experiments[str(e)] = {
            "snapshots": int(g["timestamp"].nunique()),
            "start": str(g["timestamp"].min()), "end": str(g["timestamp"].max()),
            "duration_hours": float(g["hours"].max()),
        }
    bearings = []
    for _, a in alarms.iterrows():
        d = diagnoses.get(a["bearing_id"], {})
        bearings.append({
            "bearing_id": a["bearing_id"], "failed": bool(a["failed"]),
            "documented_mode": a["documented_mode"] if a["failed"] else None,
            "alarm_time": None if pd.isna(a["alarm_time"]) else str(a["alarm_time"]),
            "end_time": str(a["end_time"]),
            "lead_time_hours": _f(a["lead_time_hours"]),
            "identified_mode": d.get("mode"),
            "mode_scores": {k: round(v, 2) for k, v in d.get("scores", {}).items()},
            "evidence": ({k: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in e.items()}
                          for k, e in d["evidence"].items()} if d else None),
            "envelope_band_hz": list(d["band_hz"]) if d else None,
            "mode_correct": d.get("correct"),
        })
    rul = None
    if rul_summary is not None:
        rul = {
            "summary": {m: {k: _f(v) for k, v in row.items()} for m, row in rul_summary.iterrows()},
            "per_bearing": rul_per_bearing.to_dict(orient="records"),
        }
    return {
        "data": {
            "synthetic": synthetic,
            "n_snapshots": int(snapshots.sum()),
            "n_bearings": int(df["bearing_id"].nunique()),
            "n_features": len(FEATURE_COLUMNS),
            "sampling_rate_hz": FS, "shaft_rpm": SHAFT_RPM, "radial_load_lb": RADIAL_LOAD_LB,
            "experiments": experiments,
        },
        "settings": {
            "baseline_window": list(baseline_window), "pca_variance": PCA_VARIANCE,
            "alarm_percentile": percentile, "alarm_persistence": persistence,
            "fault_frequencies_hz": {k: round(v, 2) for k, v in fault_frequencies().items()},
        },
        "bearings": bearings,
        "rul": rul,
    }


# --- Report -------------------------------------------------------------------------------
def _duration(hours: float) -> str:
    return f"{hours / 24:.1f} days" if hours >= 48 else f"{hours:.1f} hours"


def results_markdown(r: dict) -> str:
    data = r["data"]
    lines: list[str] = []
    if data["synthetic"]:
        lines += ["> **SYNTHETIC DATA.** These numbers come from generated test data, not the NASA IMS",
                  "> measurements. Do not put them on your resume. Run the pipeline on the real dataset.", ""]
    lines += ["# Results", "", "## Data", "",
              f"- Snapshots processed: **{data['n_snapshots']:,}** "
              f"({data['sampling_rate_hz'] / 1000:g} kHz, 1-second snapshots)",
              f"- Bearings monitored: **{data['n_bearings']}**",
              f"- Features per snapshot: **{data['n_features']}**", ""]
    lines += ["| Test | Snapshots | Start | End | Duration |", "|---|---|---|---|---|"]
    for e, x in data["experiments"].items():
        lines.append(f"| {e} | {x['snapshots']:,} | {x['start']} | {x['end']} | {_duration(x['duration_hours'])} |")

    failed = [b for b in r["bearings"] if b["failed"]]
    s = r.get("alarm_summary")
    lines += ["", "## Diagnostics: bearings with a documented failure", "",
              "| Bearing | Documented failure | Alarm time | Lead time before failure | Identified mode "
              "| Evidence (envelope peak) | Correct |",
              "|---|---|---|---|---|---|---|"]
    for b in failed:
        lead = _duration(b["lead_time_hours"]) if b["lead_time_hours"] is not None else "no alarm"
        correct = {True: "yes", False: "no", None: "-"}[b["mode_correct"]]
        ev = "-"
        if b.get("evidence") and b["identified_mode"] in b["evidence"]:
            e = b["evidence"][b["identified_mode"]]
            ev = (f"{e['signature']}: {e['peak_hz']:.1f} Hz (expected {e['expected_hz']:.1f}), "
                  f"{e['ratio']:.1f}x background")
        lines.append(f"| {b['bearing_id']} | {b['documented_mode']} | {b['alarm_time'] or '-'} | {lead} "
                     f"| {b['identified_mode'] or '-'} | {ev} | {correct} |")
    conf = r.get("confirmations") or {}
    if conf:
        lines += ["", "### Two-stage timeline: anomaly, then confirmed fault", "",
                  "Stage 1 is the health-index alarm (the bearing left its healthy range). Stage 2 steps through",
                  "post-alarm windows (up to 36 snapshots, about 6 hours) and confirms a fault once the envelope",
                  "spectrum names the same one in 2 windows in a row. The health index can move before a defect",
                  "is large enough to show its own frequency, and a sensor also hears the other bearings on its",
                  "shaft: if stage 2 names a different fault than the whole-period check above, that is the usual",
                  "cause.", "",
                  "| Bearing | Stage 1: anomaly | Stage 2: fault confirmed | Confirmed as | Evidence | Correct |",
                  "|---|---|---|---|---|---|"]
        for b in failed:
            c = conf.get(b["bearing_id"])
            s1 = _duration(b["lead_time_hours"]) + " before failure" if b["lead_time_hours"] is not None else "no alarm"
            if c:
                e = c["evidence"]
                lines.append(f"| {b['bearing_id']} | {s1} | {_duration(c['lead_time_hours'])} before failure "
                             f"| {c['mode']} | {e['signature']} {e['peak_hz']:.1f} Hz, {e['ratio']:.1f}x "
                             f"| {'yes' if c['correct'] else 'no'} |")
            else:
                lines.append(f"| {b['bearing_id']} | {s1} | not confirmed | - | - | - |")
        cross = {bid: c for bid, c in conf.items() if c and c["correct"] is None}
        if cross:
            lines += ["", "Healthy bearings whose sensor later showed a fault signature (vibration from the failing",
                      "bearing travels through the shaft and housing): "
                      + ", ".join(f"{bid} ({c['mode']}, {c['evidence']['signature']} "
                                  f"{c['evidence']['ratio']:.1f}x)" for bid, c in sorted(cross.items()))]
    if s:
        lines += ["", "### Alarms in each test", "",
                  "All four bearings in a test sit on one shaft, so a failing bearing's vibration reaches every",
                  "sensor. A healthy-bearing alarm counts as a **false alarm** only if it comes before the failed",
                  "bearing's alarm; later ones are the spreading damage being picked up.", "",
                  "| Test | First bearing to alarm | Was it the failed bearing? |", "|---|---|---|"]
        for t in s["tests"]:
            lines.append(f"| {t['experiment']} | {t['first_alarm_bearing'] or '-'} "
                         f"| {'yes' if t['first_alarm_on_failed_bearing'] else 'no'} |")
        early, late = s["healthy_alarms_before_failure_alarm"], s["healthy_alarms_after_failure_alarm"]
        lines += ["",
                  f"- False alarms (healthy bearing before the failed one): **{len(early)} of {s['n_healthy']}**"
                  + (f" ({', '.join(early)})" if early else ""),
                  f"- Healthy bearings alarming after the failed one: {len(late)} of {s['n_healthy']}"
                  + (f" ({', '.join(late)})" if late else ""), ""]
    if r.get("alarm_sensitivity"):
        lines += ["### Sensitivity to the alarm settings", "",
                  "| Healthy baseline (fraction of test) | Readings in a row | First alarm on failed bearing "
                  "| Failures detected | Median lead time | False alarms |", "|---|---|---|---|---|---|"]
        for x in r["alarm_sensitivity"]:
            lead = _duration(x["median_lead_hours"]) if x["median_lead_hours"] is not None else "-"
            lines.append(f"| {x['baseline_window'][0]:.2f}-{x['baseline_window'][1]:.2f} | {x['persistence']} "
                         f"| {x['first_alarm_on_failed_bearing']}/{x['n_tests']} "
                         f"| {x['failures_detected']}/{x['n_failures']} | {lead} "
                         f"| {x['false_alarms']}/{x['n_healthy']} |")
        lines.append("")

    if r["rul"]:
        lines += ["## Prognostics: remaining useful life after the alarm (leave-one-bearing-out)", "",
                  "| Model | MAE (hours) | RMSE (hours) | Mean error (% of post-alarm life) |", "|---|---|---|---|"]
        for m, s in r["rul"]["summary"].items():
            lines.append(f"| {m} | {s['mae_hours']:.1f} | {s['rmse_hours']:.1f} | {s['mae_pct']:.0f}% |")
        lines.append("")
    else:
        lines += ["## Prognostics", "", "Skipped: fewer than two failed bearings raised an alarm.", ""]

    lines += _resume_bullets(r)
    return "\n".join(lines) + "\n"


def _resume_bullets(r: dict) -> list[str]:
    data = r["data"]
    failed = [b for b in r["bearings"] if b["failed"]]
    detected = [b for b in failed if b["lead_time_hours"] is not None]
    judged = [b for b in failed if b["mode_correct"] is not None]
    correct = sum(1 for b in judged if b["mode_correct"])
    out = ["## Resume bullets with your numbers (LaTeX)", ""]
    if data["synthetic"]:
        out += ["_Not shown for synthetic data._", ""]
        return out

    bullets = [
        f"Developed Python algorithms to assess machinery health state from {data['n_snapshots']:,} "
        f"run-to-failure vibration snapshots (20 kHz accelerometers, {data['n_bearings']} bearings, NASA IMS "
        f"dataset) at 2,000 RPM and 6,000 lb radial load.",
        f"Extracted {data['n_features']} time/frequency-domain features from raw signals (RMS, kurtosis, crest "
        "factor, percentiles, FFT band energy, x/y acceleration vector magnitude) and computed fault "
        "frequencies from bearing geometry.",
    ]
    s = r.get("alarm_summary")
    conf = r.get("confirmations") or {}
    if detected and s:
        median_lead = float(np.median([b["lead_time_hours"] for b in detected]))
        false_alarms = len(s["healthy_alarms_before_failure_alarm"])
        modes = (f"; matched {correct}/{len(judged)} documented failure modes via envelope-spectrum peaks"
                 if judged else "")
        bullets.append(
            "Built a PCA-based health index (Hotelling's T$^2$, 99th-percentile healthy-baseline threshold) that "
            f"flagged the failing bearing first in {s['first_alarm_on_failed_bearing']}/{s['n_tests']} tests "
            f"{'with no false alarms' if false_alarms == 0 else f'with {false_alarms} false alarms'}, a median of "
            f"{_duration(median_lead)} before failure{modes}.")
    if r["rul"]:
        s = r["rul"]["summary"]
        best = min(("exponential", "random_forest"), key=lambda m: s[m]["mae_pct"])
        name = {"exponential": "exponential degradation fit", "random_forest": "Random Forest"}[best]
        bullets.append(
            "Built a prognostic Remaining Useful Life (RUL) model (exponential degradation fit vs.\\ Random "
            f"Forest) with leave-one-bearing-out validation; the {name} reached {s[best]['mae_pct']:.0f}\\% "
            f"mean RUL error vs.\\ {s['baseline']['mae_pct']:.0f}\\% for a naive baseline.")
    out += ["```latex"] + [f"  \\item {b}" for b in bullets] + ["```", "",
            "Check each claim against the tables above before pasting. If a number looks weak, say what it",
            "is honestly; an interviewer will ask how you measured it.", ""]
    return out
