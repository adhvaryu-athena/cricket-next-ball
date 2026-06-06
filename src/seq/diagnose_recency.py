"""Why is recency a predictive null? A direct, data-driven interrogation.

Tests the intuition that "recent wickets / recent boundaries / a fresh batter"
should raise next-ball wicket risk, by asking two questions for each candidate
signal:
  (1) RAW association  — does the observed wicket rate actually move with it?
  (2) MARGINAL value   — does it still move once we condition on the M3
                         (location + match-state) model's own prediction?

If a signal moves the raw rate but NOT the residual over M3, then M3 already
captures it and M4 (which adds recency) correctly gains nothing. If a signal moves
the residual too, it is a real gap we should add to the model.

Critically we also test STRIKER SET-NESS (the current batter's own balls faced so
far) — the classic driver of wicket risk, which the recency families did NOT
include. Run:  python -m src.seq.diagnose_recency
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import set_global_seed
from ..evaluation import wilson
from ..features import add_encodings, add_geometry, add_situational
from ..ingest import load_clean, modeling_pool, wicket_target
from .features_seq import build_features_seq  # noqa: F401  (kept for parity/order ref)
from .recency import add_recency

try:
    import statsmodels.api as sm
    from sklearn.metrics import average_precision_score
    _HAVE_SM = True
except Exception:                                          # pragma: no cover
    _HAVE_SM = False

KEY = "mens_ipl"


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _rate_table(df, col, bucket, label):
    """Observed wicket rate (Wilson) and mean M3-predicted, per bucket of `col`."""
    rows = []
    for b, g in df.groupby(bucket, observed=True):
        n, k = len(g), int(g["y"].sum())
        obs, lo, hi = wilson(k, n)
        rows.append({label: str(b), "n": n, "n_wkt": k,
                     "obs_rate": round(100 * obs, 2),
                     "wilson95": f"[{100*lo:.2f}, {100*hi:.2f}]",
                     "M3_pred": round(100 * g["p_M3"].mean(), 2)})
    return pd.DataFrame(rows)


def main() -> None:
    set_global_seed()
    # rebuild the pool the SAME way as models_seq (so order matches saved OOF),
    # but also carry striker set-ness computed on the full pre-pool sequence.
    clean = add_situational(load_clean(KEY))
    g = clean.groupby(["match_id", "innings", "batter_id"], sort=False)
    clean["striker_balls"] = g["legal"].transform(
        lambda s: s.shift(1, fill_value=False).astype(int).cumsum())
    clean["striker_runs"] = g["runs"].transform(
        lambda s: s.shift(1, fill_value=0).cumsum())
    clean = add_recency(clean)
    pool = add_encodings(add_geometry(modeling_pool(clean)))
    pool["y"] = wicket_target(pool).astype(int)
    pool = pool.reset_index(drop=True)

    from ..config import get_path
    oof = pd.read_csv(get_path("artifacts_dir") / f"oof_seq_{KEY}.csv.gz")
    assert len(pool) == len(oof), (len(pool), len(oof))
    pool["p_M3"] = oof["p_M3_full"].to_numpy()
    pool["p_M4"] = oof["p_M4_full"].to_numpy()

    base = 100 * pool["y"].mean()
    print(f"\n=== {KEY}: base wicket rate = {base:.2f}%  (n={len(pool):,}) ===\n")

    # buckets
    pool["b_recwkt"] = np.where(pool["rec_wkts"] >= 1, ">=1 wkt in last6", "0 wkt in last6")
    pool["b_four"] = pd.cut(pool["rec_fours_plus"], [-1, 0, 1, 99],
                            labels=["0 boundaries", "1 boundary", ">=2 boundaries"])
    pool["b_striker"] = pd.cut(pool["striker_balls"], [-1, 2, 9, 19, 9999],
                               labels=["fresh (0-2)", "3-9", "10-19", "20+ (set)"])
    pool["b_sincewkt"] = pd.cut(pool["mom_balls_since_wkt"], [-1, 6, 18, 9999],
                                labels=["<=6 since wkt", "7-18", "19+"])

    for col, label in [("b_recwkt", "recent wicket"), ("b_four", "recent boundaries"),
                       ("b_sincewkt", "balls since wkt"), ("b_striker", "striker balls faced")]:
        print(f"--- wicket rate by {label} (RAW obs vs what M3 already predicts) ---")
        print(_rate_table(pool, col, col, label).to_string(index=False))
        print()

    if not _HAVE_SM:
        print("[statsmodels unavailable — skipping the conditional logit test]")
        return

    # marginal value over M3: y ~ logit(p_M3) + candidate recency signals
    feats = ["rec_wkts", "rec_fours_plus", "mom_balls_since_wkt", "striker_balls"]
    X = pool[feats].astype(float).copy()
    X["logit_M3"] = _logit(pool["p_M3"])
    Xc = sm.add_constant(X)
    res = sm.Logit(pool["y"].to_numpy(), Xc).fit(disp=0)
    print("--- Logit: y ~ logit(p_M3) + recency  (does anything add OVER M3?) ---")
    summ = pd.DataFrame({"coef": res.params, "p_value": res.pvalues}).round(4)
    print(summ.to_string())

    ap_m3 = average_precision_score(pool["y"], pool["p_M3"])
    ap_aug = average_precision_score(pool["y"], res.predict(Xc))
    ap_str = average_precision_score(
        pool["y"], sm.Logit(pool["y"].to_numpy(),
                            sm.add_constant(pd.DataFrame({"logit_M3": _logit(pool["p_M3"]),
                                                          "striker_balls": pool["striker_balls"]}))
                            ).fit(disp=0).predict())
    print(f"\nIn-sample AP: M3 only={ap_m3:.4f}  M3+all-recency={ap_aug:.4f}  "
          f"M3+striker_balls={ap_str:.4f}")
    print("(n is large, so tiny coefficients can be 'significant' yet barely move AP.)")


if __name__ == "__main__":
    main()
