"""Extension models: does recent ball-by-ball history add over location+context,
and the E[runs] model needed for the prescriptive reward.

Wicket ladder (scored on identical StratifiedGroupKFold(match_id) folds, reusing
the paper's CV discipline and evaluation metrics):

  B0_constant  - training base wicket rate (floor)
  B2_gbt       - gradient-boosted trees on location+context+recency (flexibility ceiling)
  M3_full      - GAM: te(location) + context           (the paper's full model)
  M4_full      - GAM: te(location) + context + RECENCY  (the new contribution)

The extension's question is answered by **M4 vs M3** (does the recent-sequence
context add predictive skill beyond location+match-state?), on row-identical folds.

Reward model:
  runs_gam     - LinearGAM E[runs conceded | location, context, recency], refit on
                 all data for the smooth prescriptive surface; CV MAE reported via a
                 GBT regressor (cheap, r=0 fold pass) as a predictability sanity.

Recency GAM terms default to LINEAR (config sequence.recency_term) to keep M4
tractable; flip to `spline` for full nonlinearity at higher cost.

Run (heavy — use nice/chrt --idle in tmux):
  python -m src.seq.models_seq [--datasets mens_ipl mens_odi] [--repeats N]
  python -m src.seq.models_seq --smoke 40    # quick timing on N matches, 1x3 CV
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from pygam import LinearGAM, LogisticGAM, f, l, s, te
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.model_selection import StratifiedGroupKFold

from ..config import CONFIG, SEED, get_path, set_global_seed
from ..evaluation import ap_brier, hotspot_holdout, reliability, summarize_folds
from ..models import _finite
from .features_seq import (IDX_BASE_CAT, IDX_CTX_CONT, IDX_LOC, IDX_REC_CAT,
                           IDX_REC_CONT, PHASE_IDX, build_features_seq,
                           feature_matrix_seq)

GAM_NAMES_SEQ = ["M3_full", "M4_full", "M5_phaseloc"]
WICKET_MODELS = ["B0_constant", "B2_gbt", "M3_full", "M4_full", "M5_phaseloc"]
LAM_GRID = (0.1, 0.6, 1.0)
RECENCY_TERM = CONFIG["sequence"].get("recency_term", "linear")


# --------------------------------------------------------------- GAM terms ----
def _sum_terms(terms):
    t = terms[0]
    for x in terms[1:]:
        t = t + x
    return t


def make_terms_seq(name: str, recency_term: str = RECENCY_TERM):
    """Term spec on the SEQ feature matrix. M3 = location+context (paper model);
    M4 = + recency (continuous as linear or spline per config; loc-missing factor)."""
    base = _sum_terms([te(*IDX_LOC)]
                      + [s(i) for i in IDX_CTX_CONT]
                      + [f(i) for i in IDX_BASE_CAT])
    if name == "M3_full":
        return base
    if name == "M4_full":
        rec_cont = [(s(i) if recency_term == "spline" else l(i)) for i in IDX_REC_CONT]
        return _sum_terms([base] + rec_cont + [f(i) for i in IDX_REC_CAT])
    if name == "M5_phaseloc":
        # location x phase interaction: a separate location surface per phase
        # (phase as an unordered categorical tensor dimension, so no smooth/monotone
        # assumption across powerplay/middle/death). phase enters the tensor, so it
        # is dropped as a standalone factor to avoid double-counting.
        loc_phase = te(IDX_LOC[0], IDX_LOC[1], PHASE_IDX,
                       dtype=["numerical", "numerical", "categorical"])
        ctx = [s(i) for i in IDX_CTX_CONT] + [f(i) for i in IDX_BASE_CAT if i != PHASE_IDX]
        return _sum_terms([loc_phase] + ctx)
    raise ValueError(name)


def _gbt_clf(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        random_state=seed, max_iter=300, learning_rate=0.05,
        max_leaf_nodes=31, l2_regularization=1.0, early_stopping=False)


def _gbt_reg(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        random_state=seed, max_iter=300, learning_rate=0.05,
        max_leaf_nodes=31, l2_regularization=1.0, early_stopping=False)


def choose_lam_seq(name: str, X, y, groups, n_splits: int = 3, seed: int = 0) -> float:
    """Pick smoothing lambda per GAM variant by out-of-fold AP (grouped inner CV),
    same criterion as src.models.choose_lam but on the seq term spec."""
    folds = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                      random_state=seed).split(X, y, groups))
    best_lam, best_ap = None, -1.0
    for lam in LAM_GRID:
        aps = [average_precision_score(
                   y[te_], _finite(LogisticGAM(make_terms_seq(name), lam=lam)
                                   .fit(X[tr], y[tr]).predict_proba(X[te_]), float(y[tr].mean())))
               for tr, te_ in folds]
        if (m := float(np.mean(aps))) > best_ap:
            best_ap, best_lam = m, float(lam)
    return best_lam


def fit_predict_wicket(Xtr, ytr, Xte, lams: dict, seed: int) -> dict:
    base = float(ytr.mean())
    out = {"B0_constant": np.full(len(Xte), base),
           "B2_gbt": _finite(_gbt_clf(seed).fit(Xtr, ytr).predict_proba(Xte)[:, 1], base)}
    for name in GAM_NAMES_SEQ:
        out[name] = _finite(
            LogisticGAM(make_terms_seq(name), lam=lams[name]).fit(Xtr, ytr).predict_proba(Xte), base)
    return out


# --------------------------------------------------------------- driver -------
def run_dataset_seq(key: str, n_repeats: int, n_splits: int, seed: int,
                    smoke_matches: int | None = None) -> dict:
    df = build_features_seq(key)
    if smoke_matches:                                   # subsample matches for timing
        keep = pd.unique(df["match_id"])[:smoke_matches]
        df = df[df["match_id"].isin(keep)].reset_index(drop=True)
    df["hand"] = np.where(df["rh_code"] == 1, "RH", "LH")
    X, y, groups, cols = feature_matrix_seq(df)
    runs = df["runs_off_ball"].to_numpy(dtype=float)
    base = float(y.mean())
    print(f"\n[{key}] pool={len(df):,} pos={int(y.sum())} base_rate={base:.4f} "
          f"feat={X.shape[1]} recency_term={RECENCY_TERM}")

    if smoke_matches:                                   # fixed lambda, time each GAM fit
        lams = {n: 0.6 for n in GAM_NAMES_SEQ}
        for n in GAM_NAMES_SEQ:
            t0 = time.time()
            LogisticGAM(make_terms_seq(n), lam=lams[n]).fit(X, y)
            print(f"   [smoke] single full-data fit {n}: {time.time()-t0:.1f}s")
    else:
        t0 = time.time()
        lams = {n: choose_lam_seq(n, X, y, groups, seed=seed) for n in GAM_NAMES_SEQ}
        print(f"   chosen lambda (out-of-fold AP): {lams}  [{time.time()-t0:.1f}s]")

    fold_rows = []
    cal0 = hot0 = oof0 = None
    runs_mae = None
    for r in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        oof = {m: np.full(len(y), np.nan) for m in WICKET_MODELS}
        oof_runs = np.full(len(y), np.nan)
        for k, (tr, te_) in enumerate(sgkf.split(X, y, groups)):
            t0 = time.time()
            preds = fit_predict_wicket(X[tr], y[tr], X[te_], lams, seed + r)
            for m, p in preds.items():
                ap, br = ap_brier(y[te_], p)
                fold_rows.append(dict(model=m, repeat=r, fold=k, ap=ap, brier=br,
                                      n=len(te_), pos=int(y[te_].sum())))
                oof[m][te_] = p
            if r == 0:                                  # runs OOF once (secondary metric)
                oof_runs[te_] = _gbt_reg(seed).fit(X[tr], runs[tr]).predict(X[te_])
            print(f"   repeat {r} fold {k}: {time.time()-t0:.1f}s")
        if r == 0:
            cal0 = reliability(y, oof["M4_full"])
            hot0 = {m: hotspot_holdout(df, oof[m]) for m in WICKET_MODELS}
            runs_mae = float(mean_absolute_error(runs, oof_runs))
            oof0 = df[["y", "hand", "pace_spin", "phase", "pitch_x", "pitch_y",
                       "line_off", "in_hotspot"]].copy()
            oof0["runs_off_ball"] = runs
            oof0["runs_pred"] = oof_runs
            for m in WICKET_MODELS:
                oof0[f"p_{m}"] = oof[m]

    folds = pd.DataFrame(fold_rows)
    summary = summarize_folds(folds)
    summary["AP_over_base"] = summary["AP_mean"] / base
    summary["base_rate"] = base
    summary["dataset"] = key
    print(summary[["model", "AP_mean", "AP_std", "Brier_mean", "AP_over_base"]]
          .round(4).to_string(index=False))
    m3 = summary.loc[summary.model == "M3_full", "AP_mean"].iloc[0]
    m4 = summary.loc[summary.model == "M4_full", "AP_mean"].iloc[0]
    m5 = summary.loc[summary.model == "M5_phaseloc", "AP_mean"].iloc[0]
    print(f"   >>> M4-M3 (recency): {m4-m3:+.4f}   M5-M3 (loc x phase): {m5-m3:+.4f}   "
          f"runs MAE={runs_mae:.3f}")

    if smoke_matches:
        return {"summary": summary}

    # ---- persist tables + artifacts (full run only) ----
    td, ad = get_path("tables_dir"), get_path("artifacts_dir")
    folds.to_csv(td / f"cv_folds_seq_{key}.csv", index=False)
    summary.to_csv(td / f"cv_summary_seq_{key}.csv", index=False)
    cal0.to_csv(td / f"calibration_seq_{key}.csv", index=False)
    pd.DataFrame(hot0).T.reset_index(names="model").assign(dataset=key) \
        .to_csv(td / f"hotspot_holdout_seq_{key}.csv", index=False)
    oof0.to_csv(ad / f"oof_seq_{key}.csv.gz", index=False, compression="gzip")
    pd.DataFrame([{"dataset": key, "runs_mae_gbt": runs_mae,
                   "M4_minus_M3_AP": m4 - m3}]).to_csv(
        td / f"recency_value_{key}.csv", index=False)

    # final models on ALL data at chosen lambda (for the prescriptive surfaces)
    for name in GAM_NAMES_SEQ:
        joblib.dump(LogisticGAM(make_terms_seq(name), lam=lams[name]).fit(X, y),
                    ad / f"final_{name}_seq_{key}.pkl")
    runs_gam = LinearGAM(make_terms_seq("M5_phaseloc")).fit(X, runs)   # phase-specific E[runs] surface
    joblib.dump(runs_gam, ad / f"final_runs_seq_{key}.pkl")
    (ad / f"lambdas_seq_{key}.json").write_text(json.dumps(lams, indent=2))
    print(f"   [saved] artifacts + tables for {key}")
    return {"summary": summary}


def main() -> None:
    set_global_seed()
    modeled = [k for k, v in CONFIG["datasets"].items()
               if v["role"] in ("primary", "robustness_format")]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=modeled)
    ap.add_argument("--repeats", type=int, default=CONFIG["cv"]["n_repeats"])
    ap.add_argument("--smoke", type=int, default=None,
                    help="quick timing on N matches (1 repeat, 3 folds, fixed lambda)")
    args = ap.parse_args()
    n_splits = CONFIG["cv"]["n_splits"]
    for key in args.datasets:
        if args.smoke:
            run_dataset_seq(key, n_repeats=1, n_splits=3, seed=SEED, smoke_matches=args.smoke)
        else:
            run_dataset_seq(key, args.repeats, n_splits, SEED)


if __name__ == "__main__":
    main()
