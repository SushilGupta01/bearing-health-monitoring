"""Prognostics: predict Remaining Useful Life (RUL) from the moment a bearing raises its alarm.

Three models are compared with leave-one-bearing-out validation:
  * baseline       -- typical post-alarm life of the training bearings minus time elapsed,
  * exponential    -- fit log(HI) = a + b*t (i.e. HI grows as exp(b*t)) and extrapolate to the
                      failure level learned from the training bearings,
  * random_forest  -- scikit-learn regressor on baseline-standardized features and HI trends.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut

MODELS = ("baseline", "exponential", "random_forest")
TREND_COLUMNS = ["log_hi_smooth", "log_hi_mean_1h", "log_hi_slope_6h", "hours_since_alarm"]


def add_trend_features(g: pd.DataFrame) -> pd.DataFrame:
    """Rolling health-index trends over time windows (robust to uneven sampling intervals)."""
    g = g.sort_values("timestamp").reset_index(drop=True).copy()
    s = pd.Series(g["log_hi"].to_numpy(), index=pd.DatetimeIndex(g["timestamp"]))
    g["log_hi_smooth"] = s.rolling("1h").median().to_numpy()
    g["log_hi_mean_1h"] = s.rolling("1h").mean().to_numpy()
    # Least-squares slope over the last 6 h: cov(t, y) / var(t), from rolling means.
    t = g["hours"].to_numpy()
    tmp = pd.DataFrame({"t": t, "y": s.to_numpy(), "ty": t * s.to_numpy(), "tt": t * t}, index=s.index)
    m = tmp.rolling("6h").mean()
    var = (m["tt"] - m["t"] ** 2).to_numpy()
    cov = (m["ty"] - m["t"] * m["y"]).to_numpy()
    g["log_hi_slope_6h"] = np.where(var > 1e-9, cov / np.where(var > 1e-9, var, 1.0), 0.0)
    return g


def build_rul_dataset(df: pd.DataFrame, alarms: pd.DataFrame, models: dict,
                      feature_columns: list[str]) -> pd.DataFrame:
    """Post-alarm rows of every failed bearing that raised an alarm, with model inputs and RUL target."""
    parts = []
    for _, a in alarms[alarms["failed"] & alarms["alarm_time"].notna()].iterrows():
        g = add_trend_features(df[df["bearing_id"] == a["bearing_id"]])
        z = pd.DataFrame(models[a["bearing_id"]].zscores(g), columns=[f"z_{c}" for c in feature_columns])
        g = pd.concat([g, z], axis=1)
        g = g[g["timestamp"] >= a["alarm_time"]].copy()
        g["hours_since_alarm"] = (g["timestamp"] - a["alarm_time"]).dt.total_seconds() / 3600.0
        g["post_alarm_life"] = float(a["lead_time_hours"])
        parts.append(g)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def rf_feature_columns(feature_columns: list[str]) -> list[str]:
    return [f"z_{c}" for c in feature_columns] + TREND_COLUMNS


def exponential_rul_curve(hours: np.ndarray, log_hi: np.ndarray, log_hi_fail: float,
                          min_points: int = 6, window_hours: float = 24.0,
                          max_rul: float | None = None) -> np.ndarray:
    """At each time step, fit a line to recent log(HI) and solve for when it reaches ``log_hi_fail``."""
    preds = np.full(len(hours), np.nan)
    for i in range(len(hours)):
        recent = (hours <= hours[i]) & (hours >= hours[i] - window_hours)
        if recent.sum() < min_points:
            continue
        slope, intercept = np.polyfit(hours[recent], log_hi[recent], 1)
        if slope <= 1e-9:
            continue          # not degrading yet: no crossing to extrapolate to
        rul = (log_hi_fail - intercept) / slope - hours[i]
        preds[i] = np.clip(rul, 0.0, max_rul if max_rul is not None else np.inf)
    return preds


def _final_log_hi(g: pd.DataFrame) -> float:
    return float(g.sort_values("timestamp")["log_hi_smooth"].iloc[-3:].median())


def evaluate_rul(rul_df: pd.DataFrame, rf_features: list[str], random_state: int = 42,
                 n_estimators: int = 300) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """Leave-one-bearing-out predictions and error metrics. Returns None if fewer than 2 bearings."""
    if rul_df.empty or rul_df["bearing_id"].nunique() < 2:
        return None
    rul_df = rul_df.reset_index(drop=True)
    groups = rul_df["bearing_id"].to_numpy()
    X = np.nan_to_num(rul_df[rf_features].to_numpy(dtype=float))
    y = rul_df["rul_hours"].to_numpy(dtype=float)
    preds = {m: np.full(len(rul_df), np.nan) for m in MODELS}

    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        train, test = rul_df.iloc[train_idx], rul_df.iloc[test_idx]
        lives = train.groupby("bearing_id")["post_alarm_life"].first()
        elapsed = test["hours_since_alarm"].to_numpy()

        baseline = np.clip(lives.median() - elapsed, 0.0, None)
        log_hi_fail = float(np.median([_final_log_hi(g) for _, g in train.groupby("bearing_id")]))
        expo = exponential_rul_curve(elapsed, test["log_hi_smooth"].to_numpy(), log_hi_fail,
                                     max_rul=2.0 * lives.max())
        rf = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=3,
                                   random_state=random_state, n_jobs=-1).fit(X[train_idx], y[train_idx])

        preds["baseline"][test_idx] = baseline
        preds["exponential"][test_idx] = np.where(np.isnan(expo), baseline, expo)
        preds["random_forest"][test_idx] = np.clip(rf.predict(X[test_idx]), 0.0, None)

    out = rul_df[["bearing_id", "timestamp", "hours_since_alarm", "rul_hours", "post_alarm_life"]].copy()
    for m in MODELS:
        out[f"pred_{m}"] = preds[m]
    per_bearing, summary = rul_metrics(out)
    return out, per_bearing, summary


def rul_metrics(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MAE / RMSE in hours, and MAE as a % of each bearing's post-alarm life (comparable across bearings)."""
    rows = []
    for bearing_id, g in pred.groupby("bearing_id", sort=True):
        life = float(g["post_alarm_life"].iloc[0])
        for m in MODELS:
            err = g[f"pred_{m}"] - g["rul_hours"]
            mae = float(err.abs().mean())
            rows.append({
                "bearing_id": bearing_id, "model": m, "mae_hours": mae,
                "rmse_hours": float(np.sqrt((err**2).mean())),
                "mae_pct": 100.0 * mae / life if life > 0 else np.nan,
            })
    per_bearing = pd.DataFrame(rows)
    summary = (per_bearing.groupby("model")[["mae_hours", "rmse_hours", "mae_pct"]].mean()
               .reindex(list(MODELS)))
    return per_bearing, summary
