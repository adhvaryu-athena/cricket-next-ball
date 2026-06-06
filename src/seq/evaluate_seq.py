"""Honest, out-of-fold validation for the prescriptive layer.

Everything here runs on the saved OOF predictions (``oof_seq_{key}.csv.gz`` from
models_seq) — never on in-sample fits — so the numbers are genuinely held out.

Two artifacts:

* **zone_calibration** — generalises the paper's single-hotspot held-out check to
  the full length x line zone grid: per zone, the OOF *observed* wicket rate (with
  a Wilson 95% interval) vs the model's *predicted* rate, plus delivery/wicket
  counts and a thin-support flag. This is the evidence a coach needs to read the
  recommendation surface as "confidence, not just a point estimate".

* **policy_backtest** — an honest, support-constrained, *associational* check of
  the where-to-bowl idea. Within each context stratum (pace/spin x phase x hand)
  we define the recommended zone as the data-supported zone with the highest mean
  OOF predicted reward (P(wicket) - lambda * E[runs]); then we compare the OBSERVED
  wicket rate and runs on deliveries bowlers ACTUALLY sent to that zone vs.
  elsewhere, with Wilson intervals.

  This is NOT a causal effect. Bowlers choose where to bowl, and skilled bowlers
  already aim well, so "balls that landed in the recommended zone" differ from a
  random ball in unobserved ways. We report it stratified and interval-bounded as
  decision-support evidence, and the prescriptive tool refuses to advise where data
  is thin (see prescribe.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import CONFIG, get_path
from ..evaluation import wilson
from .features_seq import PRESCRIBE_MODEL

LENGTH_LABELS = ["yorker_full", "full", "good", "back_of_length", "short"]
LINE_LABELS = ["leg", "stumps", "outside_off", "wide_off"]
STRATA = ["pace_spin", "phase", "hand"]
MODELED = [k for k, v in CONFIG["datasets"].items()
           if v["role"] in ("primary", "robustness_format")]


def assign_zones(df: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    """Add coarse length_zone / line_zone (same edges as features.add_geometry)."""
    z = cfg["zones"]
    out = df.copy()
    out["length_zone"] = pd.cut(out["pitch_y"], [-np.inf, *z["length_edges_m"], np.inf],
                                labels=LENGTH_LABELS)
    out["line_zone"] = pd.cut(out["line_off"], [-np.inf, *z["line_off_edges_m"], np.inf],
                              labels=LINE_LABELS)
    return out


def zone_calibration(oof: pd.DataFrame, model: str = PRESCRIBE_MODEL,
                     thin_threshold: int = 10, cfg: dict = CONFIG) -> pd.DataFrame:
    """Per length x line zone: OOF observed wicket rate (Wilson) vs predicted."""
    d = assign_zones(oof, cfg)
    pcol = f"p_{model}"
    rows = []
    for (lz, lnz), g in d.groupby(["length_zone", "line_zone"], observed=True):
        n, k = len(g), int(g["y"].sum())
        obs, lo, hi = wilson(k, n)
        rows.append({
            "length_zone": lz, "line_zone": lnz, "n": n, "n_wkt": k,
            "obs_rate": obs, "obs_lo": lo, "obs_hi": hi,
            "pred_rate": float(g[pcol].mean()),
            "mean_runs": float(g["runs_off_ball"].mean()),
            "thin_flag": (k < thin_threshold)
                         or (n < cfg["prescribe"]["support"]["min_zone_deliveries"]),
        })
    return pd.DataFrame(rows).sort_values(["length_zone", "line_zone"]).reset_index(drop=True)


def policy_backtest(oof: pd.DataFrame, model: str = PRESCRIBE_MODEL,
                    cfg: dict = CONFIG) -> pd.DataFrame:
    """Associational backtest of the WICKET surface: per context stratum, the model
    recommends the supported zone with the highest predicted P(wicket); we then
    compare the OBSERVED out-of-fold wicket rate (and runs) on deliveries bowlers
    actually sent to that zone vs elsewhere. Wilson 95% intervals. NOT causal."""
    sup = cfg["prescribe"]["support"]
    d = assign_zones(oof, cfg)
    d["zone"] = d["length_zone"].astype(str) + " / " + d["line_zone"].astype(str)

    # per stratum x zone aggregates (predicted P from OOF; counts/obs from data)
    agg = (d.groupby(STRATA + ["zone"], observed=True)
             .agg(mean_pred=(f"p_{model}", "mean"), n=("y", "size"), n_wkt=("y", "sum"))
             .reset_index())
    agg["supported"] = (agg["n"] >= sup["min_zone_deliveries"]) & (agg["n_wkt"] >= sup["min_zone_wickets"])

    # recommended zone per stratum = highest predicted wicket prob among supported zones
    rec = (agg[agg["supported"]].sort_values("mean_pred", ascending=False)
              .groupby(STRATA, observed=True).head(1)[STRATA + ["zone"]]
              .rename(columns={"zone": "rec_zone"}))
    d = d.merge(rec, on=STRATA, how="left")
    d = d[d["rec_zone"].notna()].copy()                 # strata with a supported rec
    d["in_rec"] = d["zone"] == d["rec_zone"]

    rows = []
    for keys, g in d.groupby(STRATA, observed=True):
        rz = g["rec_zone"].iloc[0]
        a, b = g[g["in_rec"]], g[~g["in_rec"]]
        oa, loa, hia = wilson(int(a["y"].sum()), len(a))
        ob, lob, hib = wilson(int(b["y"].sum()), len(b))
        rows.append({
            **dict(zip(STRATA, keys)), "rec_zone": rz,
            "n_rec": len(a), "wkt_rec": oa, "wkt_rec_lo": loa, "wkt_rec_hi": hia,
            "runs_rec": float(a["runs_off_ball"].mean()) if len(a) else np.nan,
            "n_other": len(b), "wkt_other": ob, "wkt_other_lo": lob, "wkt_other_hi": hib,
            "runs_other": float(b["runs_off_ball"].mean()) if len(b) else np.nan,
            "wkt_lift": (oa / ob) if ob else np.nan,
        })
    return pd.DataFrame(rows).sort_values(STRATA).reset_index(drop=True)


def main() -> None:
    ad, td = get_path("artifacts_dir"), get_path("tables_dir")
    for key in MODELED:
        f = ad / f"oof_seq_{key}.csv.gz"
        if not f.exists():
            print(f"[skip] {key}: {f.name} missing (run `make model-seq`)")
            continue
        oof = pd.read_csv(f)
        zc = zone_calibration(oof)
        pb = policy_backtest(oof)
        zc.to_csv(td / f"zone_calibration_seq_{key}.csv", index=False)
        pb.to_csv(td / f"policy_backtest_seq_{key}.csv", index=False)
        n_thin = int(zc["thin_flag"].sum())
        print(f"[evaluate-seq] {key}: zones={len(zc)} ({n_thin} thin) "
              f"strata_with_rec={len(pb)}")
        if len(pb):
            pooled_rec = pb["wkt_rec"].mean()
            pooled_oth = pb["wkt_other"].mean()
            print(f"   mean obs wicket rate: recommended={pooled_rec:.3f} "
                  f"other={pooled_oth:.3f}  (associational — see docstring)")


if __name__ == "__main__":
    main()
