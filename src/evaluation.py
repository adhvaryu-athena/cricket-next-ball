"""Metrics for a rare binary event: Average Precision (AP) and Brier, plus
calibration (reliability), per-slice honesty, and the held-out hotspot check
that replaces the prototype's circular top-decile "lift".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss


def ap_brier(y, p) -> tuple[float, float]:
    y = np.asarray(y)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan"), float(brier_score_loss(y, p))
    return float(average_precision_score(y, p)), float(brier_score_loss(y, p))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score interval for a proportion (correct for rare events)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, center - half, center + half


def reliability(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Quantile-binned reliability curve data (mean predicted vs observed)."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"], q=n_bins, duplicates="drop")
    g = (d.groupby("bin", observed=True)
           .agg(mean_pred=("p", "mean"), obs_freq=("y", "mean"), n=("y", "size")))
    return g.reset_index(drop=True)


def summarize_folds(fold_df: pd.DataFrame) -> pd.DataFrame:
    """mean +/- std of AP and Brier across folds*repeats, per model."""
    g = (fold_df.groupby("model")
                .agg(AP_mean=("ap", "mean"), AP_std=("ap", "std"),
                     Brier_mean=("brier", "mean"), Brier_std=("brier", "std"),
                     n_folds=("ap", "size"))
                .reset_index())
    return g


def per_slice_metrics(df: pd.DataFrame, p, slice_cols=("pace_spin", "phase", "hand"),
                      target="y", thin_threshold: int = 10) -> pd.DataFrame:
    """AP/Brier within each pace/spin x phase x hand slice, with n, n_wkt, thin flag."""
    d = df.copy()
    d["_p"] = np.asarray(p)
    rows = []
    for keys, grp in d.groupby(list(slice_cols), observed=True):
        y = grp[target].to_numpy()
        ap, br = ap_brier(y, grp["_p"].to_numpy())
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(slice_cols, keys)),
                     "n": len(grp), "n_wkt": int(y.sum()),
                     "AP": ap, "Brier": br,
                     "thin_flag": int(y.sum()) < thin_threshold})
    return pd.DataFrame(rows).sort_values(list(slice_cols)).reset_index(drop=True)


def hotspot_holdout(df: pd.DataFrame, p, target="y") -> dict:
    """Held-out OBSERVED vs model-PREDICTED wicket rate in the good-length /
    outside-off hotspot. Honest replacement for circular top-decile lift."""
    d = df.copy()
    d["_p"] = np.asarray(p)
    base = float(d[target].mean())
    hs = d[d["in_hotspot"]]
    obs, lo, hi = wilson(int(hs[target].sum()), len(hs))
    return {
        "base_rate": base,
        "hotspot_n": int(len(hs)),
        "hotspot_n_wkt": int(hs[target].sum()),
        "hotspot_obs_rate": obs, "hotspot_obs_lo": lo, "hotspot_obs_hi": hi,
        "hotspot_pred_rate": float(hs["_p"].mean()),
        "lift_obs_vs_base": obs / base if base else float("nan"),
    }
