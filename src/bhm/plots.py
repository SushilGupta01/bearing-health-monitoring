"""Static Matplotlib figures for the technical report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .physics import fault_frequencies, fault_signature_frequencies  # noqa: E402

MODE_COLOURS = {"outer race": "tab:red", "inner race": "tab:blue", "roller element": "tab:green"}


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_feature_trends(df: pd.DataFrame, path: Path) -> Path:
    exps = sorted(df["experiment"].unique())
    fig, axes = plt.subplots(len(exps), 2, figsize=(12, 3 * len(exps)), squeeze=False)
    for r, e in enumerate(exps):
        sub = df[df["experiment"] == e]
        for c, feat in enumerate(["rms", "kurtosis"]):
            ax = axes[r][c]
            for bid, g in sub.groupby("bearing_id"):
                failed = bool(g["failed"].iloc[0])
                ax.plot(g["timestamp"], g[feat], lw=1.0 if failed else 0.6, alpha=1.0 if failed else 0.6,
                        label=f"{bid}{' (failed)' if failed else ''}")
            ax.set_title(f"Test {e}: {feat}")
            ax.set_yscale("log")
            ax.legend(fontsize=7)
            ax.tick_params(axis="x", labelrotation=20, labelsize=7)
    return _save(fig, path)


def plot_histograms(df: pd.DataFrame, baseline_window: tuple[float, float], path: Path,
                    feature: str = "kurtosis") -> Path | None:
    failed = sorted(df.loc[df["failed"], "bearing_id"].unique())
    if not failed:
        return None
    lo, hi = baseline_window
    fig, axes = plt.subplots(1, len(failed), figsize=(4 * len(failed), 3.2), squeeze=False)
    for ax, bid in zip(axes[0], failed):
        g = df[df["bearing_id"] == bid]
        base = g.loc[(g["life_frac"] >= lo) & (g["life_frac"] <= hi), feature].to_numpy()
        late = g.loc[g["life_frac"] >= 0.9, feature].to_numpy()
        values = np.concatenate([base, late])
        bins = np.logspace(np.log10(values.min()), np.log10(values.max()), 40)
        ax.hist(base, bins, alpha=0.6, density=True, label="healthy baseline")
        ax.hist(late, bins, alpha=0.6, density=True, label="last 10% of life")
        ax.axvline(np.percentile(base, 99), color="k", ls="--", lw=1, label="baseline 99th pct")
        ax.set_xscale("log")
        ax.set_title(f"{bid}: {feature}")
        ax.legend(fontsize=7)
    return _save(fig, path)


def plot_health_index(df: pd.DataFrame, alarms: pd.DataFrame, path: Path) -> Path:
    bids = sorted(df["bearing_id"].unique())
    cols = 4
    rows = int(np.ceil(len(bids) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.8 * rows), squeeze=False)
    for ax, bid in zip(axes.flat, bids):
        g = df[df["bearing_id"] == bid]
        a = alarms.set_index("bearing_id").loc[bid]
        ax.plot(g["timestamp"], g["hi"].clip(lower=1e-3), lw=0.7, color="tab:red" if a["failed"] else "tab:gray")
        ax.axhline(1.0, color="k", ls="--", lw=0.8)
        if pd.notna(a["alarm_time"]):
            ax.axvline(a["alarm_time"], color="tab:orange", lw=1.2)
        ax.set_yscale("log")
        ax.set_title(f"{bid} - {a['documented_mode']}" if a["failed"] else bid, fontsize=9)
        ax.tick_params(axis="x", labelrotation=30, labelsize=6)
    for ax in list(axes.flat)[len(bids):]:
        ax.axis("off")
    fig.suptitle("Health index (T^2 / baseline 99th percentile); dashed = alarm limit, orange = alarm")
    return _save(fig, path)


def plot_envelope_spectra(diagnoses: dict[str, dict], path: Path) -> Path | None:
    if not diagnoses:
        return None
    sig = fault_signature_frequencies()
    ftf = fault_frequencies()["FTF"]
    fig, axes = plt.subplots(len(diagnoses), 1, figsize=(11, 2.6 * len(diagnoses)), squeeze=False)
    for ax, (bid, d) in zip(axes[:, 0], sorted(diagnoses.items())):
        keep = d["freqs"] <= 1000
        ax.plot(d["freqs"][keep], d["amp"][keep], lw=0.7, color="k")
        for mode, f0 in sig.items():
            for h in (1, 2, 3):
                ax.axvline(h * f0, color=MODE_COLOURS[mode], ls=":", lw=1, label=mode if h == 1 else None)
        for h in (1, 2, 3):
            ax.axvline(h * ftf, color="tab:green", ls="--", lw=0.8, label="cage (FTF)" if h == 1 else None)
        lo, hi = d["band_hz"]
        found = ""
        if d["mode"] in d.get("evidence", {}):
            e = d["evidence"][d["mode"]]
            found = f" - {e['signature']} peak at {e['peak_hz']:.0f} Hz, {e['ratio']:.1f}x background"
        ax.set_title(f"{bid}: identified {d['mode']}{found} (documented: {d['documented_mode'] or 'none'}); "
                     f"band {lo:.0f}-{hi:.0f} Hz", fontsize=9)
        ax.set_xlabel("Envelope frequency (Hz)")
        ax.legend(fontsize=7, loc="upper right")
    return _save(fig, path)


def plot_rul(pred: pd.DataFrame, path: Path) -> Path | None:
    if pred is None or pred.empty:
        return None
    bids = sorted(pred["bearing_id"].unique())
    fig, axes = plt.subplots(1, len(bids), figsize=(4.2 * len(bids), 3.2), squeeze=False)
    for ax, bid in zip(axes[0], bids):
        g = pred[pred["bearing_id"] == bid]
        ax.plot(g["hours_since_alarm"], g["rul_hours"], color="k", lw=2, label="true RUL")
        for m, style in (("baseline", ":"), ("exponential", "--"), ("random_forest", "-")):
            ax.plot(g["hours_since_alarm"], g[f"pred_{m}"], ls=style, lw=1, label=m)
        ax.set_title(bid)
        ax.set_xlabel("Hours since alarm")
        ax.set_ylabel("RUL (hours)")
        ax.legend(fontsize=7)
    return _save(fig, path)
