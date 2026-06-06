"""Results + validation tables for the extension (CSV in outputs/tables/, LaTeX
booktabs into paper/ for \\input). Reuses src.tables.df_to_latex.

  tab_recency_value   - cross-validated AP/Brier for B0/GBT/M3/M4 per dataset; the
                        M4-vs-M3 delta is the headline (does recent history add?).
  tab_zone_calibration- per-zone OOF observed (Wilson) vs predicted wicket rate.
  tab_policy_backtest - associational where-to-bowl backtest per context stratum.
  tab_recommendations - the tool's recommended zone per stratum (primary dataset).

Run after model-seq + prescribe:  python -m src.seq.tables_seq
"""
from __future__ import annotations

import pandas as pd

from ..config import CONFIG, REPO_ROOT, get_path
from ..tables import df_to_latex

MODELED = [k for k, v in CONFIG["datasets"].items()
           if v["role"] in ("primary", "robustness_format")]
PRIMARY = "mens_ipl"
PRETTY = {"B0_constant": "Constant", "B2_gbt": "GBT", "M3_full": "M3 loc+ctx",
          "M4_full": "M4 +recency", "M5_phaseloc": "M5 loc×phase"}
ORDER = list(PRETTY)


def _paper(name: str, text: str) -> None:
    (REPO_ROOT / "paper" / name).write_text(text)


def main() -> None:
    td = get_path("tables_dir")

    # ---- recency value (M4 vs M3) ----
    rows = []
    for key in MODELED:
        f = td / f"cv_summary_seq_{key}.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f).set_index("model")
        for m in [m for m in ORDER if m in s.index]:
            r = s.loc[m]
            rows.append({"Dataset": key, "Model": PRETTY[m],
                         "AP": f"{r.AP_mean:.3f} $\\pm$ {r.AP_std:.3f}",
                         "Brier": f"{r.Brier_mean:.4f}", "AP/base": f"{r.AP_over_base:.2f}"})
    if rows:
        res = pd.DataFrame(rows)
        res.to_csv(td / "recency_value_table.csv", index=False)
        _paper("tab_recency_value.tex", df_to_latex(
            res, "Match-grouped cross-validated Average Precision (mean $\\pm$ sd over "
                 "folds$\\times$repeats) and Brier. M4$-$M3 isolates the value of the "
                 "recent ball-by-ball context over location$+$match-state.",
            "tab:recency_value"))

    # ---- zone calibration (primary) ----
    zf = td / f"zone_calibration_seq_{PRIMARY}.csv"
    if zf.exists():
        z = pd.read_csv(zf)
        disp = z.assign(
            Zone=z["length_zone"].astype(str) + " / " + z["line_zone"].astype(str),
            Observed=lambda d: (100 * d["obs_rate"]).map("{:.2f}".format) + "\\% ["
                     + (100 * d["obs_lo"]).map("{:.2f}".format) + ", "
                     + (100 * d["obs_hi"]).map("{:.2f}".format) + "]",
            Predicted=lambda d: (100 * d["pred_rate"]).map("{:.2f}\\%".format),
            Thin=z["thin_flag"].map({True: "yes", False: ""}),
        )[["Zone", "n", "n_wkt", "Observed", "Predicted", "Thin"]].rename(columns={"n_wkt": "n\\_wkt"})
        disp.to_csv(td / "zone_calibration_display.csv", index=False)
        _paper("tab_zone_calibration.tex", df_to_latex(
            disp, f"Per length$\\times$line zone held-out (out-of-fold) observed vs.\\ "
                  f"predicted bowler-wicket rate with Wilson 95\\% intervals "
                  f"({PRIMARY}). Thin zones are flagged.", "tab:zone_calibration"))

    # ---- policy backtest (primary) ----
    pf = td / f"policy_backtest_seq_{PRIMARY}.csv"
    if pf.exists():
        p = pd.read_csv(pf)
        disp = p.assign(
            Stratum=p["pace_spin"] + " / " + p["phase"] + " / " + p["hand"],
            Recommended=p["rec_zone"],
            WktRec=lambda d: (100 * d["wkt_rec"]).map("{:.2f}\\%".format),
            WktOther=lambda d: (100 * d["wkt_other"]).map("{:.2f}\\%".format),
            Lift=lambda d: d["wkt_lift"].map("{:.2f}".format),
        )[["Stratum", "Recommended", "n_rec", "WktRec", "WktOther", "Lift"]]
        disp.to_csv(td / "policy_backtest_display.csv", index=False)
        _paper("tab_policy_backtest.tex", df_to_latex(
            disp, f"Associational where-to-bowl backtest ({PRIMARY}): observed "
                  f"out-of-fold wicket rate on deliveries bowlers actually sent to the "
                  f"recommended zone vs.\\ elsewhere, per context stratum. NOT causal "
                  f"(see text).", "tab:policy_backtest"))

    # ---- frontier recommendations (primary) ----
    rf = td / f"recommendations_seq_{PRIMARY}.csv"
    if rf.exists():
        r = pd.read_csv(rf)
        fr = r[r.get("on_frontier", False) == True].copy()      # noqa: E712
        if len(fr):
            fr["Stratum"] = fr["pace_spin"] + " / " + fr["phase"] + " / " + fr["hand"]
            fr["Zone"] = fr["length_zone"] + " / " + fr["line_zone"]
            fr["P(wkt)"] = (100 * fr["p_wkt"]).map("{:.2f}\\%".format)
            fr["E[runs]"] = fr["e_runs"].map("{:.2f}".format)
            fr["Obs"] = (100 * fr["obs_rate"]).map("{:.2f}\\%".format)
            fr["End"] = fr["end"].fillna("")
            disp = fr[["Stratum", "Zone", "P(wkt)", "E[runs]", "Obs", "n", "End"]]
            disp.to_csv(td / "frontier_display.csv", index=False)
            _paper("tab_frontier.tex", df_to_latex(
                disp, f"Pareto-frontier zones (wicket vs.\\ runs) per context stratum "
                      f"({PRIMARY}). 'End' marks the most attacking (max model P(wkt)) "
                      f"and most economical (min E[runs]) frontier zones; 'Obs' is the "
                      f"real observed wicket rate in the zone. The coach chooses along "
                      f"the frontier.", "tab:frontier"))

    print(f"[tables-seq] wrote recency_value / zone_calibration / policy_backtest "
          f"(CSV in {td}, LaTeX in paper/)")


if __name__ == "__main__":
    main()
