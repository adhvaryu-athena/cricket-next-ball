"""Phase 3 — results tables (CSV + LaTeX) for the paper.

Builds, from the Phase-2 outputs:
  * tab_results_main  – AP and Brier (mean +/- sd) for every model x dataset, with AP/base
  * tab_per_slice     – n, n_wickets, AP+/-sd per pace/spin x phase x hand slice (thin-flagged)
  * tab_hotspot       – held-out observed vs predicted wicket rate in the hotspot

LaTeX (booktabs) is written into paper/ for \\input; CSVs into outputs/tables/.
Run after `make model`:  python -m src.tables
"""
from __future__ import annotations

import pandas as pd

from .config import CONFIG, REPO_ROOT, get_path

MODELED = [k for k, v in CONFIG["datasets"].items()
           if v["role"] in ("primary", "robustness_format")]
PRIMARY = "mens_ipl"
PRETTY = {"B0_constant": "Constant", "B1_logistic": "Logistic", "B2_gbt": "GBT",
          "M1_location": "M1 location", "M2_context": "M2 context", "M3_full": "M3 full"}
ORDER = list(PRETTY)
NICE = {"mens_ipl": "Men's IPL", "mens_odi": "Men's ODI"}


def df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    colfmt = "l" + "r" * (len(df.columns) - 1)
    head = " & ".join(str(c).replace("_", r"\_") for c in df.columns)
    body = "\n".join(" & ".join(str(v).replace("_", r"\_") for v in row) + r" \\"
                     for row in df.itertuples(index=False))
    return "\n".join([
        r"\begin{table}[t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{colfmt}}}", r"\toprule", head + r" \\", r"\midrule",
        body, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def _paper(name: str, text: str) -> None:
    (REPO_ROOT / "paper" / name).write_text(text)


def main() -> None:
    td = get_path("tables_dir")

    # ---- main results table ----
    rows = []
    for key in MODELED:
        f = td / f"cv_summary_{key}.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f).set_index("model")
        for m in [m for m in ORDER if m in s.index]:
            r = s.loc[m]
            rows.append({
                "Dataset": NICE.get(key, key), "Model": PRETTY[m],
                "AP": f"{r.AP_mean:.3f} $\\pm$ {r.AP_std:.3f}",
                "Brier": f"{r.Brier_mean:.4f} $\\pm$ {r.Brier_std:.4f}",
                "AP/base": f"{r.AP_over_base:.2f}",
            })
    if not rows:
        print("[tables] no cv_summary_*.csv found — run `make model` first")
        return
    res = pd.DataFrame(rows)
    res.to_csv(td / "results_main.csv", index=False)
    _paper("tab_results_main.tex", df_to_latex(
        res, "Match-grouped cross-validated Average Precision (AP) and Brier score "
             "(mean $\\pm$ sd over folds$\\times$repeats). AP/base is AP relative to the "
             "base wicket rate. M3$-$M2 isolates the value of ball location once context "
             "is controlled.", "tab:results_main"))

    # ---- per-slice table (primary dataset) ----
    psf = td / f"per_slice_{PRIMARY}.csv"
    if psf.exists():
        ps = pd.read_csv(psf)
        disp = ps.assign(
            Slice=ps["pace_spin"] + " / " + ps["phase"] + " / " + ps["hand"],
            AP=lambda d: d["AP_mean"].map("{:.3f}".format) + " $\\pm$ "
                         + d["AP_std"].map("{:.3f}".format),
            Thin=ps["thin_flag"].map({True: "yes", False: ""}),
        )[["Slice", "n", "n_wkt", "AP", "Thin"]].rename(columns={"n_wkt": "n\\_wkt"})
        disp.to_csv(td / "per_slice_display.csv", index=False)
        _paper("tab_per_slice.tex", df_to_latex(
            disp, f"Per-slice support and M3 Average Precision (mean $\\pm$ sd) on the "
                  f"primary dataset ({NICE.get(PRIMARY, PRIMARY)}). Slices flagged 'thin' have $<$10 wickets.",
            "tab:per_slice"))

    # ---- hotspot held-out table ----
    hrows = []
    for key in MODELED:
        hf = td / f"hotspot_holdout_{key}.csv"
        if not hf.exists():
            continue
        h = pd.read_csv(hf)
        r = h[h["model"] == "M3_full"].iloc[0]
        hrows.append({
            "Dataset": NICE.get(key, key),
            "Base rate": f"{100*r.base_rate:.2f}\\%",
            "Hotspot obs.": f"{100*r.hotspot_obs_rate:.2f}\\% "
                            f"[{100*r.hotspot_obs_lo:.2f}, {100*r.hotspot_obs_hi:.2f}]",
            "Hotspot pred.": f"{100*r.hotspot_pred_rate:.2f}\\%",
            "Obs/base": f"{r.lift_obs_vs_base:.2f}",
            "n (wkts)": f"{int(r.hotspot_n)} ({int(r.hotspot_n_wkt)})",
        })
    if hrows:
        hd = pd.DataFrame(hrows)
        hd.to_csv(td / "hotspot_summary.csv", index=False)
        _paper("tab_hotspot.tex", df_to_latex(
            hd, "Held-out (out-of-fold) observed vs.\\ model-predicted bowler-wicket rate in "
                "the good-length/outside-off hotspot, with Wilson 95\\% CI on the observed "
                "rate. Replaces the circular top-decile lift.", "tab:hotspot"))

    print(f"[tables] wrote results_main / per_slice / hotspot (CSV in {td}, LaTeX in paper/)")


if __name__ == "__main__":
    main()
