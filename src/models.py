"""Phase 2 — the nested model ladder + baselines, under repeated grouped CV.

Models (all scored on identical StratifiedGroupKFold(match_id) folds):
  B0_constant  – global train wicket rate (floor)
  B1_logistic  – plain logistic regression on the same features (linear location)
  B2_gbt       – gradient-boosted trees (flexibility ceiling)
  M1_location  – GAM, te(pitch_y, line_off) only           (the "hotspot")
  M2_context   – GAM, speed + situational + style + hand    (no location)
  M3_full      – GAM, location + context                    (does the hotspot survive?)

The research question is answered by M3-vs-M2 (does location still add over context?)
and by comparing the M1 vs M3 location surface (Phase 3).

Fixes baked in: real baselines (1); per-slice n/n_wkt + mean+/-dispersion + thin flags (2);
held-out observed-vs-predicted hotspot check instead of circular lift (3); a single final
model refit on all data at the chosen lambda for the plotted surfaces (4); calibration (5).

Run:  python -m src.models [--datasets mens_ipl mens_odi] [--repeats N]
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from pygam import LogisticGAM, f, s, te
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CONFIG, SEED, get_path, set_global_seed
from .evaluation import (ap_brier, hotspot_holdout, per_slice_metrics,
                         reliability, summarize_folds)
from .features import CAT_FEATURES, CONT_FEATURES, build_features, feature_matrix

CONT_IDX = list(range(len(CONT_FEATURES)))                       # 0..6
CAT_IDX = list(range(len(CONT_FEATURES), len(CONT_FEATURES) + len(CAT_FEATURES)))  # 7..10
GAM_NAMES = ["M1_location", "M2_context", "M3_full"]
MODELS = ["B0_constant", "B1_logistic", "B2_gbt", *GAM_NAMES]
# Smoothing grid for per-variant lambda selection. Out-of-fold AP is flat across
# this range (see docs/data_audit / lambda diagnostic); we pick the AP-maximizer.
LAM_GRID = (0.1, 0.6, 1.0)


def make_terms(name):
    ctx = s(2) + s(3) + s(4) + s(5) + s(6) + f(7) + f(8) + f(9) + f(10)
    if name == "M1_location":
        return te(0, 1)
    if name == "M2_context":
        return ctx
    if name == "M3_full":
        return te(0, 1) + ctx
    raise ValueError(name)


def _logistic() -> Pipeline:
    ct = ColumnTransformer([("cont", StandardScaler(), CONT_IDX),
                            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_IDX)])
    return Pipeline([("ct", ct), ("lr", LogisticRegression(max_iter=3000, C=1.0))])


def _gbt(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        random_state=seed, max_iter=300, learning_rate=0.05,
        max_leaf_nodes=31, l2_regularization=1.0, early_stopping=False)


def _finite(p, fallback: float):
    """Replace any non-finite predictions with a fallback and clip into (0,1).

    A numerical safeguard: a rare pyGAM link-function overflow can yield NaN/inf
    predictions, which would otherwise poison AP/Brier or crash a multi-hour run.
    After capping run-rate features this should be a no-op; it is insurance.
    """
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all():
        p = np.where(np.isfinite(p), p, fallback)
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def choose_lam(name: str, X, y, groups, n_splits: int = 3, seed: int = 0) -> float:
    """Pick smoothing lambda per GAM variant by out-of-fold AP (grouped inner CV).

    AIC barely penalizes flexibility at n>1e5 and just picks the grid floor; AP
    under match-grouped CV is the criterion that matches our predictive framing,
    and is flat across the grid (so the choice is robust)."""
    folds = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                      random_state=seed).split(X, y, groups))
    best_lam, best_ap = None, -1.0
    for lam in LAM_GRID:
        aps = [average_precision_score(
                   y[te], _finite(LogisticGAM(make_terms(name), lam=lam)
                                  .fit(X[tr], y[tr]).predict_proba(X[te]), float(y[tr].mean())))
               for tr, te in folds]
        if (m := float(np.mean(aps))) > best_ap:
            best_ap, best_lam = m, float(lam)
    return best_lam


def fit_predict(Xtr, ytr, Xte, lams: dict, seed: int) -> dict:
    base = float(ytr.mean())
    out = {"B0_constant": np.full(len(Xte), base),
           "B1_logistic": _finite(_logistic().fit(Xtr, ytr).predict_proba(Xte)[:, 1], base),
           "B2_gbt": _finite(_gbt(seed).fit(Xtr, ytr).predict_proba(Xte)[:, 1], base)}
    for name in GAM_NAMES:
        out[name] = _finite(
            LogisticGAM(make_terms(name), lam=lams[name]).fit(Xtr, ytr).predict_proba(Xte), base)
    return out


def run_dataset(key: str, n_repeats: int, n_splits: int, seed: int) -> dict:
    df = build_features(key)
    df["hand"] = np.where(df["rh_code"] == 1, "RH", "LH")
    X, y, groups, _ = feature_matrix(df)
    base = float(y.mean())
    print(f"\n[{key}] pool={len(df):,} pos={int(y.sum())} base_rate={base:.4f}")

    lams = {n: choose_lam(n, X, y, groups, seed=seed) for n in GAM_NAMES}
    print(f"   chosen lambda (by out-of-fold AP): {lams}")

    fold_rows, slice_per_repeat = [], []
    cal0 = hot0 = oof0 = None
    for r in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        oof = {m: np.full(len(y), np.nan) for m in MODELS}
        for k, (tr, te_) in enumerate(sgkf.split(X, y, groups)):
            preds = fit_predict(X[tr], y[tr], X[te_], lams, seed + r)
            for m, p in preds.items():
                ap, br = ap_brier(y[te_], p)
                fold_rows.append(dict(model=m, repeat=r, fold=k, ap=ap, brier=br,
                                      n=len(te_), pos=int(y[te_].sum())))
                oof[m][te_] = p
        sl = per_slice_metrics(df, oof["M3_full"]); sl["repeat"] = r
        slice_per_repeat.append(sl)
        if r == 0:
            cal0 = reliability(y, oof["M3_full"])
            hot0 = {m: hotspot_holdout(df, oof[m]) for m in MODELS}
            oof0 = df[["y", "hand", "pace_spin", "phase", "pitch_x", "pitch_y",
                       "line_off", "in_hotspot"]].copy()
            for m in MODELS:
                oof0[f"p_{m}"] = oof[m]
        print(f"   repeat {r} done ({n_splits} folds)")

    # ---- summaries ----
    folds = pd.DataFrame(fold_rows)
    summary = summarize_folds(folds)
    summary["AP_over_base"] = summary["AP_mean"] / base
    summary["base_rate"] = base
    summary["dataset"] = key

    allsl = pd.concat(slice_per_repeat, ignore_index=True)
    slice_summary = (allsl.groupby(["pace_spin", "phase", "hand"], observed=True)
                          .agg(n=("n", "first"), n_wkt=("n_wkt", "first"),
                               AP_mean=("AP", "mean"), AP_std=("AP", "std"),
                               Brier_mean=("Brier", "mean"), Brier_std=("Brier", "std"),
                               thin_flag=("thin_flag", "first"))
                          .reset_index())
    slice_summary["dataset"] = key
    hotdf = pd.DataFrame(hot0).T.reset_index(names="model"); hotdf["dataset"] = key

    # ---- persist tables + artifacts ----
    td, ad = get_path("tables_dir"), get_path("artifacts_dir")
    folds.to_csv(td / f"cv_folds_{key}.csv", index=False)
    summary.to_csv(td / f"cv_summary_{key}.csv", index=False)
    slice_summary.to_csv(td / f"per_slice_{key}.csv", index=False)
    cal0.to_csv(td / f"calibration_{key}.csv", index=False)
    hotdf.to_csv(td / f"hotspot_holdout_{key}.csv", index=False)
    oof0.to_csv(ad / f"oof_{key}.csv.gz", index=False, compression="gzip")

    # ---- fix #4: final models refit on ALL data at the chosen lambda (for figures) ----
    for name in ["M1_location", "M3_full"]:
        g = LogisticGAM(make_terms(name), lam=lams[name]).fit(X, y)
        joblib.dump(g, ad / f"final_{name}_{key}.pkl")
    (ad / f"lambdas_{key}.json").write_text(json.dumps(lams, indent=2))

    print(summary[["model", "AP_mean", "AP_std", "Brier_mean", "Brier_std", "AP_over_base"]]
          .round(4).to_string(index=False))
    print(f"   hotspot held-out: obs={hot0['M3_full']['hotspot_obs_rate']:.4f} "
          f"pred={hot0['M3_full']['hotspot_pred_rate']:.4f} base={base:.4f}")
    return {"summary": summary, "slice": slice_summary}


def main() -> None:
    set_global_seed()
    modeled = [k for k, v in CONFIG["datasets"].items()
               if v["role"] in ("primary", "robustness_format")]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=modeled)
    ap.add_argument("--repeats", type=int, default=CONFIG["cv"]["n_repeats"])
    args = ap.parse_args()
    n_splits = CONFIG["cv"]["n_splits"]
    for key in args.datasets:
        run_dataset(key, args.repeats, n_splits, SEED)


if __name__ == "__main__":
    main()
