"""PCA-based health index: Hotelling's T^2 distance from each bearing's own healthy baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .config import ALARM_PERCENTILE, BASELINE_WINDOW, PCA_VARIANCE
from .features import LOG_FEATURES


def prepare(frame: pd.DataFrame) -> np.ndarray:
    """log10-transform the scale-type features so they behave closer to normal distributions."""
    cols = []
    for c in frame.columns:
        v = frame[c].to_numpy(dtype=float)
        cols.append(np.log10(np.clip(v, 1e-12, None)) if c in LOG_FEATURES else v)
    return np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)


class HealthIndexModel:
    """Fit on healthy snapshots; health index = T^2 / (its baseline percentile), so the alarm limit is 1."""

    def __init__(self, feature_columns: list[str], variance: float = PCA_VARIANCE,
                 percentile: float = ALARM_PERCENTILE):
        self.feature_columns = list(feature_columns)
        self.variance = variance
        self.percentile = percentile

    def fit(self, baseline: pd.DataFrame, folds: int = 5, random_state: int = 0) -> "HealthIndexModel":
        if len(baseline) < 2 * folds:
            raise ValueError(f"Need at least {2 * folds} baseline snapshots, got {len(baseline)}.")
        x = prepare(baseline[self.feature_columns])
        self.scaler_, self.pca_ = self._fit_pca(x)
        # The limit is the percentile of *out-of-fold* T^2: each baseline snapshot is scored by a
        # model that never saw it. In-sample T^2 is biased low, which would cause false alarms
        # on new healthy data, especially when the baseline is short.
        oof = np.empty(len(x))
        for train, test in KFold(folds, shuffle=True, random_state=random_state).split(x):
            scaler, pca = self._fit_pca(x[train])
            oof[test] = self._t2_with(scaler, pca, x[test])
        self.t2_limit_ = float(np.percentile(oof, self.percentile))
        return self

    def _fit_pca(self, x: np.ndarray) -> tuple[StandardScaler, PCA]:
        scaler = StandardScaler().fit(x)
        return scaler, PCA(n_components=self.variance, svd_solver="full").fit(scaler.transform(x))

    @staticmethod
    def _t2_with(scaler: StandardScaler, pca: PCA, x: np.ndarray) -> np.ndarray:
        scores = pca.transform(scaler.transform(x))
        return np.sum(scores**2 / pca.explained_variance_, axis=1)

    def _t2(self, z: np.ndarray) -> np.ndarray:
        scores = self.pca_.transform(z)
        return np.sum(scores**2 / self.pca_.explained_variance_, axis=1)

    def zscores(self, frame: pd.DataFrame) -> np.ndarray:
        """Features standardized against the healthy baseline (after the log transform)."""
        return self.scaler_.transform(prepare(frame[self.feature_columns]))

    def t2(self, frame: pd.DataFrame) -> np.ndarray:
        return self._t2(self.zscores(frame))

    def health_index(self, frame: pd.DataFrame) -> np.ndarray:
        return self.t2(frame) / self.t2_limit_


def fit_health_indices(
    df: pd.DataFrame,
    feature_columns: list[str],
    baseline_window: tuple[float, float] = BASELINE_WINDOW,
    variance: float = PCA_VARIANCE,
    percentile: float = ALARM_PERCENTILE,
) -> tuple[pd.DataFrame, dict[str, HealthIndexModel]]:
    """Fit one model per bearing on its baseline window and add ``hi`` and ``log_hi`` columns."""
    lo, hi = baseline_window
    models: dict[str, HealthIndexModel] = {}
    index = pd.Series(np.nan, index=df.index, dtype=float)
    for bearing_id, g in df.groupby("bearing_id", sort=True):
        baseline = g[(g["life_frac"] >= lo) & (g["life_frac"] <= hi)]
        model = HealthIndexModel(feature_columns, variance, percentile).fit(baseline)
        index.loc[g.index] = model.health_index(g)
        models[bearing_id] = model
    out = df.copy()
    out["hi"] = index
    out["log_hi"] = np.log10(index.clip(lower=1e-6))
    return out, models
