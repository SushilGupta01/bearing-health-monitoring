"""Turn raw vibration snapshots into a table of health features.

For every snapshot and every bearing we compute 21 features:
  * 11 time-domain statistics of the primary (x) axis,
  *  5 spectral features from the Welch power spectrum,
  *  3 envelope-spectrum peak ratios at the bearing's defect frequencies,
  *  2 statistics of the acceleration vector magnitude (x and y axes where both exist).
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

from .config import ENVELOPE_BAND_HZ, EXPERIMENTS, FS, SPECTRAL_BANDS_HZ
from .loader import list_snapshots, load_snapshot, parse_timestamp
from .physics import fault_signature_frequencies, vector_magnitude

EPS = 1e-12


def _band_name(lo: float, hi: float) -> str:
    return f"band_{lo / 1000:g}_{hi / 1000:g}khz"


BAND_COLUMNS = [_band_name(lo, hi) for lo, hi in SPECTRAL_BANDS_HZ]
ENVELOPE_COLUMNS = {"outer race": "env_bpfo", "inner race": "env_bpfi", "roller element": "env_2bsf"}

FEATURE_COLUMNS = [
    "rms", "std", "peak", "p2p", "crest", "kurtosis", "skew",
    "shape_factor", "impulse_factor", "p95_abs", "p99_abs",
    *BAND_COLUMNS, "spectral_centroid",
    *ENVELOPE_COLUMNS.values(),
    "vec_rms", "vec_p99",
]

# Scale-type features (amplitudes, energies, ratios) are log10-transformed before modelling
# because they grow by orders of magnitude as a bearing degrades.
LOG_FEATURES = {
    "rms", "std", "peak", "p2p", "p95_abs", "p99_abs",
    *BAND_COLUMNS, *ENVELOPE_COLUMNS.values(), "vec_rms", "vec_p99",
}


# --- Single-signal features ------------------------------------------------------
def time_domain_features(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    abs_x = np.abs(x)
    rms = float(np.sqrt(np.mean(x**2))) + EPS
    mean_abs = float(abs_x.mean()) + EPS
    peak = float(abs_x.max())
    return {
        "rms": rms,
        "std": float(x.std()),
        "peak": peak,
        "p2p": float(np.ptp(x)),
        "crest": peak / rms,
        "kurtosis": float(stats.kurtosis(x, fisher=False)),   # ~3 for Gaussian-like healthy vibration
        "skew": float(stats.skew(x)),
        "shape_factor": rms / mean_abs,
        "impulse_factor": peak / mean_abs,
        "p95_abs": float(np.percentile(abs_x, 95)),
        "p99_abs": float(np.percentile(abs_x, 99)),
    }


def spectral_features(x: np.ndarray, fs: float = FS) -> dict[str, float]:
    f, pxx = signal.welch(x, fs=fs, nperseg=min(4096, len(x)))
    df = f[1] - f[0]
    out = {
        _band_name(lo, hi): float(pxx[(f >= lo) & (f < hi)].sum() * df)
        for lo, hi in SPECTRAL_BANDS_HZ
    }
    out["spectral_centroid"] = float(np.sum(f * pxx) / (np.sum(pxx) + EPS))
    return out


def envelope_spectrum(
    x: np.ndarray, fs: float = FS, band: tuple[float, float] = ENVELOPE_BAND_HZ
) -> tuple[np.ndarray, np.ndarray]:
    """Band-pass around the structural resonance, demodulate with the Hilbert transform, take the FFT.

    Defect impacts excite a high-frequency resonance; the envelope's spectrum shows how often
    the impacts repeat, which identifies the damaged component.
    """
    sos = signal.butter(4, band, btype="bandpass", fs=fs, output="sos")
    env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x)))
    env = env - env.mean()
    amp = 2.0 * np.abs(np.fft.rfft(env)) / len(env)
    freqs = np.fft.rfftfreq(len(env), d=1.0 / fs)
    return freqs, amp


def peak_ratio(
    freqs: np.ndarray,
    amp: np.ndarray,
    fc: float,
    slip_low: float = 0.04,
    slip_high: float = 0.01,
    context_hz: float = 20.0,
) -> tuple[float, float]:
    """Largest peak near ``fc`` divided by the median of the neighbouring spectrum; returns (ratio, peak Hz).

    Rollers slip, so real defect frequencies sit 1-3 % *below* the kinematic value (on the IMS rig
    the outer-race peak is at ~230 Hz, not 236.4 Hz): the search window reaches further below
    ``fc`` than above it. The background is measured locally because envelope spectra fall with
    frequency, so a global median would hide peaks at the low end and exaggerate them at the top.
    """
    df = freqs[1] - freqs[0]
    lo, hi = fc * (1 - slip_low) - df, fc * (1 + slip_high) + df
    window = (freqs >= lo) & (freqs <= hi)
    context = (freqs > 0) & (((freqs >= lo - context_hz) & (freqs < lo)) | ((freqs > hi) & (freqs <= hi + context_hz)))
    if not window.any() or not context.any():
        return float("nan"), float("nan")
    i = np.flatnonzero(window)[np.argmax(amp[window])]
    return float(amp[i] / (np.median(amp[context]) + EPS)), float(freqs[i])


def harmonic_peak_ratio(freqs: np.ndarray, amp: np.ndarray, f0: float, n_harmonics: int = 3) -> float:
    """Mean ``peak_ratio`` over the first ``n_harmonics`` multiples of ``f0``."""
    ratios = [peak_ratio(freqs, amp, h * f0)[0] for h in range(1, n_harmonics + 1)]
    ratios = [r for r in ratios if np.isfinite(r)]
    return float(np.mean(ratios)) if ratios else float("nan")


def envelope_features(x: np.ndarray, fs: float = FS) -> dict[str, float]:
    freqs, amp = envelope_spectrum(x, fs)
    return {
        ENVELOPE_COLUMNS[mode]: harmonic_peak_ratio(freqs, amp, f0)
        for mode, f0 in fault_signature_frequencies().items()
    }


def snapshot_features(axes: list[np.ndarray], fs: float = FS) -> dict[str, float]:
    """All 21 features for one bearing in one snapshot. ``axes[0]`` is the primary (x) axis."""
    x = np.asarray(axes[0], dtype=float)
    vec = vector_magnitude(*axes)
    feats = {
        **time_domain_features(x),
        **spectral_features(x, fs),
        **envelope_features(x, fs),
        "vec_rms": float(np.sqrt(np.mean(vec**2))),
        "vec_p99": float(np.percentile(vec, 99)),
    }
    return {k: feats[k] for k in FEATURE_COLUMNS}


# --- Whole-dataset extraction ------------------------------------------------------
def _process_file(job: tuple[int, str]) -> list[dict]:
    experiment_id, path = job
    spec = EXPERIMENTS[experiment_id]
    data = load_snapshot(path)
    if data.ndim != 2 or data.shape[1] != spec.n_channels:
        raise ValueError(
            f"{path}: expected {spec.n_channels} channels for test {experiment_id}, got shape {data.shape}"
        )
    timestamp = parse_timestamp(Path(path).name)
    rows = []
    for bearing, cols in spec.channels.items():
        rows.append({
            "experiment": experiment_id,
            "bearing": bearing,
            "bearing_id": f"T{experiment_id}-B{bearing}",
            "timestamp": timestamp,
            "file": str(path),
            **snapshot_features([data[:, c] for c in cols]),
        })
    return rows


def extract_features(folders: dict[int, Path], workers: int | None = None, progress: bool = True) -> pd.DataFrame:
    """Build the feature table for every snapshot in the given test folders."""
    jobs = [(exp_id, str(p)) for exp_id, folder in sorted(folders.items()) for p in list_snapshots(folder)]
    if not jobs:
        raise ValueError("No snapshot files to process.")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    rows: list[dict] = []

    def report(i: int) -> None:
        if progress and (i % 250 == 0 or i == len(jobs)):
            print(f"  features: {i:,}/{len(jobs):,} snapshots", file=sys.stderr, flush=True)

    if workers == 1:
        for i, job in enumerate(jobs, 1):
            rows.extend(_process_file(job))
            report(i)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, file_rows in enumerate(pool.map(_process_file, jobs, chunksize=8), 1):
                rows.extend(file_rows)
                report(i)

    df = pd.DataFrame(rows).sort_values(["experiment", "bearing", "timestamp"]).reset_index(drop=True)
    return add_labels(drop_stopped_snapshots(df))


def drop_stopped_snapshots(df: pd.DataFrame, fraction: float = 0.25) -> pd.DataFrame:
    """Remove snapshots in which every bearing reads near zero: the rig was stopped, not failing.

    Tests 2 and 3 end with such files (RMS ~0.002 g against ~0.1 g in normal running).
    """
    typical = df.groupby("bearing_id")["rms"].transform("median")
    quiet = df["rms"] < fraction * typical
    stopped = quiet.groupby([df["experiment"], df["timestamp"]]).transform("all")
    return df[~stopped].reset_index(drop=True)


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add time since start, life fraction, documented failure and true remaining life."""
    df = df.copy()
    by_exp = df.groupby("experiment")["timestamp"]
    start, end = by_exp.transform("min"), by_exp.transform("max")
    df["hours"] = (df["timestamp"] - start).dt.total_seconds() / 3600.0
    df["life_frac"] = (df["timestamp"] - start) / (end - start)
    modes = [EXPERIMENTS[e].failures.get(b) for e, b in zip(df["experiment"], df["bearing"])]
    df["failure_mode"] = pd.Series(modes, index=df.index, dtype=object)
    df["failed"] = df["failure_mode"].notna()
    remaining = (end - df["timestamp"]).dt.total_seconds() / 3600.0
    df["rul_hours"] = remaining.where(df["failed"])
    return df
