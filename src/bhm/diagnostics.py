"""Diagnostics: when does each bearing leave its healthy state, and which component is failing?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal, stats

from .config import (
    ALARM_PERSISTENCE,
    BASELINE_WINDOW,
    DIAGNOSIS_SNAPSHOTS,
    EXPERIMENTS,
    FAULT_MIN_RATIO,
    FS,
)
from .features import envelope_spectrum, peak_ratio
from .loader import load_snapshot
from .physics import diagnostic_signatures


# --- Alarms ----------------------------------------------------------------------------
def first_alarm_position(hi: np.ndarray, threshold: float = 1.0,
                         persistence: int = ALARM_PERSISTENCE, start: int = 0) -> int | None:
    """Index at which ``persistence`` consecutive values above ``threshold`` have been seen."""
    run = 0
    for i in range(start, len(hi)):
        run = run + 1 if hi[i] > threshold else 0
        if run >= persistence:
            return i
    return None


def detect_alarms(df: pd.DataFrame, baseline_end: float = BASELINE_WINDOW[1],
                  persistence: int = ALARM_PERSISTENCE) -> pd.DataFrame:
    """One row per bearing: first confirmed alarm after the baseline window, and its lead time."""
    rows = []
    for bearing_id, g in df.groupby("bearing_id", sort=True):
        g = g.sort_values("timestamp")
        start = int(np.searchsorted(g["life_frac"].to_numpy(), baseline_end, side="right"))
        pos = first_alarm_position(g["hi"].to_numpy(), 1.0, persistence, start)
        end_time = g["timestamp"].iloc[-1]
        alarm_time = g["timestamp"].iloc[pos] if pos is not None else pd.NaT
        hours_before_end = (end_time - alarm_time).total_seconds() / 3600.0 if pos is not None else np.nan
        rows.append({
            "bearing_id": bearing_id,
            "experiment": int(g["experiment"].iloc[0]),
            "bearing": int(g["bearing"].iloc[0]),
            "failed": bool(g["failed"].iloc[0]),
            "documented_mode": g["failure_mode"].iloc[0] if g["failed"].iloc[0] else None,
            "alarm_time": alarm_time,
            "end_time": end_time,
            "lead_time_hours": hours_before_end,
        })
    return pd.DataFrame(rows)


def alarm_summary(alarms: pd.DataFrame) -> dict:
    """How the alarms behaved in each test.

    Bearings share one shaft, so once a bearing fails its vibration reaches every sensor and
    healthy bearings eventually alarm too. A healthy-bearing alarm therefore counts as a *false
    alarm* only if it comes before any alarm on the failed bearing in the same test.
    """
    tests, early, late = [], [], []
    for exp, a in alarms.groupby("experiment", sort=True):
        failed_times = a.loc[a["failed"] & a["alarm_time"].notna(), "alarm_time"]
        first_failure_alarm = failed_times.min() if len(failed_times) else pd.NaT
        for _, h in a[~a["failed"] & a["alarm_time"].notna()].iterrows():
            is_early = pd.isna(first_failure_alarm) or h["alarm_time"] < first_failure_alarm
            (early if is_early else late).append(h["bearing_id"])
        alarmed = a[a["alarm_time"].notna()].sort_values("alarm_time")
        first = alarmed.iloc[0] if len(alarmed) else None
        tests.append({
            "experiment": int(exp),
            "first_alarm_bearing": None if first is None else first["bearing_id"],
            "first_alarm_on_failed_bearing": bool(first is not None and first["failed"]),
        })
    failed = alarms[alarms["failed"]]
    detected = failed[failed["alarm_time"].notna()]
    return {
        "tests": tests,
        "first_alarm_on_failed_bearing": sum(t["first_alarm_on_failed_bearing"] for t in tests),
        "n_tests": len(tests),
        "failures_detected": int(len(detected)),
        "n_failures": int(len(failed)),
        "median_lead_hours": float(detected["lead_time_hours"].median()) if len(detected) else None,
        "healthy_alarms_before_failure_alarm": early,
        "healthy_alarms_after_failure_alarm": late,
        "n_healthy": int((~alarms["failed"]).sum()),
    }


# --- Failure-mode identification -----------------------------------------------------
def select_band(signals: list[np.ndarray], fs: float = FS, widths=(1000, 2000),
                step: float = 500, f_min: float = 1000, f_max: float = 9500) -> tuple[float, float]:
    """Pick the demodulation band where the filtered signal is most impulsive (highest kurtosis).

    A simplified kurtogram: defect impacts make the band around the excited resonance spiky.
    """
    best_band, best_k = (2000.0, 9000.0), -np.inf
    for width in widths:
        for centre in np.arange(f_min + width / 2, f_max - width / 2 + 1, step):
            band = (centre - width / 2, centre + width / 2)
            sos = signal.butter(4, band, btype="bandpass", fs=fs, output="sos")
            k = float(np.mean([stats.kurtosis(signal.sosfiltfilt(sos, s), fisher=False) for s in signals]))
            if k > best_k:
                best_band, best_k = band, k
    return best_band


def diagnose_fault_mode(signals: list[np.ndarray], fs: float = FS,
                        min_ratio: float = FAULT_MIN_RATIO) -> dict:
    """Average the envelope spectra of several snapshots and look for a peak at each defect frequency.

    Each mode is scored by the strongest of its signature peaks (ratio to the local background);
    the bearing is assigned the top-scoring mode if that score reaches ``min_ratio``.
    """
    band = select_band(signals, fs)
    spectra = [envelope_spectrum(s, fs, band) for s in signals]
    freqs = spectra[0][0]
    amp = np.mean([a for _, a in spectra], axis=0)
    evidence = {}
    for mode, signatures in diagnostic_signatures().items():
        candidates = []
        for name, f0 in signatures.items():
            ratio, peak_hz = peak_ratio(freqs, amp, f0)
            if np.isfinite(ratio):
                candidates.append({"signature": name, "expected_hz": f0, "peak_hz": peak_hz, "ratio": ratio})
        evidence[mode] = max(candidates, key=lambda c: c["ratio"])
    scores = {mode: e["ratio"] for mode, e in evidence.items()}
    mode = max(scores, key=scores.get)
    if not scores[mode] >= min_ratio:
        mode = "undetermined"
    return {"mode": mode, "scores": scores, "evidence": evidence, "band_hz": band, "freqs": freqs, "amp": amp}


def diagnosis_rows(g: pd.DataFrame, alarm_time, n: int = DIAGNOSIS_SNAPSHOTS) -> pd.DataFrame:
    """Snapshots to examine: spread over the post-alarm period, or the last 20 % of life if no alarm."""
    g = g.sort_values("timestamp")
    cand = g[g["timestamp"] >= alarm_time] if pd.notna(alarm_time) else g[g["life_frac"] >= 0.8]
    if cand.empty:
        cand = g.tail(n)
    positions = np.unique(np.linspace(0, len(cand) - 1, min(n, len(cand))).round().astype(int))
    return cand.iloc[positions]


def confirm_fault(g: pd.DataFrame, alarm_time, channel: int, max_window: int = 36,
                  per_window: int = 6, repeats: int = 2) -> dict | None:
    """Stage 2: after the health-index alarm, step through post-alarm windows until the envelope
    spectrum names the *same* fault in ``repeats`` consecutive windows.

    The health index says *something* changed; this says *what* failed, and when that became
    visible. Requiring repeats guards against a chance peak, since many windows are tested.
    Windows hold up to ``max_window`` snapshots (6 h at 10-min sampling), fewer for short runs.
    The decision is dated at the end of the last window, when its data are available.
    """
    g = g.sort_values("timestamp")
    g = g[g["timestamp"] >= alarm_time]
    size = int(np.clip(len(g) // 6, 6, max_window))
    streak_mode, streak = None, 0
    for start in range(0, len(g) - size + 1, size):
        w = g.iloc[start:start + size]
        idx = np.unique(np.linspace(0, len(w) - 1, min(per_window, len(w))).round().astype(int))
        d = diagnose_fault_mode([load_snapshot(p)[:, channel] for p in w["file"].iloc[idx]])
        mode = d["mode"]
        streak = streak + 1 if (mode != "undetermined" and mode == streak_mode) else (1 if mode != "undetermined" else 0)
        streak_mode = mode
        if streak >= repeats:
            return {"time": w["timestamp"].iloc[-1], "mode": mode, "evidence": d["evidence"][mode]}
    return None


def confirm_faults(df: pd.DataFrame, alarms: pd.DataFrame) -> dict[str, dict]:
    """Run the stage-2 confirmation for every bearing that raised an alarm."""
    out = {}
    for _, a in alarms[alarms["alarm_time"].notna()].iterrows():
        channel = EXPERIMENTS[int(a["experiment"])].channels[int(a["bearing"])][0]
        c = confirm_fault(df[df["bearing_id"] == a["bearing_id"]], a["alarm_time"], channel)
        if c is not None:
            c["lead_time_hours"] = (a["end_time"] - c["time"]).total_seconds() / 3600.0
            c["correct"] = (c["mode"] == a["documented_mode"]) if a["failed"] else None
        out[a["bearing_id"]] = c
    return out


def diagnose_bearings(df: pd.DataFrame, alarms: pd.DataFrame) -> dict[str, dict]:
    """Run the envelope check on every failed or alarmed bearing, reading its raw snapshot files."""
    results = {}
    targets = alarms[alarms["failed"] | alarms["alarm_time"].notna()]
    for _, a in targets.iterrows():
        g = df[df["bearing_id"] == a["bearing_id"]]
        rows = diagnosis_rows(g, a["alarm_time"])
        channel = EXPERIMENTS[int(a["experiment"])].channels[int(a["bearing"])][0]
        signals = [load_snapshot(path)[:, channel] for path in rows["file"]]
        result = diagnose_fault_mode(signals)
        result["documented_mode"] = a["documented_mode"] if a["failed"] else None
        result["correct"] = (result["mode"] == a["documented_mode"]) if a["failed"] else None
        results[a["bearing_id"]] = result
    return results
