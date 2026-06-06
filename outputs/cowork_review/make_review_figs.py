"""Cowork review figures — built from the static result tables (read-only).
Renders a small set of publication-style figures for the men's IPL results so a
human can eyeball whether the analysis hangs together. Writes to this folder
only; does not touch outputs/figures/ (owned by `make figures`)."""
from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # repo root
TD = ROOT / "outputs" / "tables"
OUT = HERE
OUT.mkdir(parents=True, exist_ok=True)
KEY = "mens_ipl"

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 12.5, "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "-",
})

# Consistent palette by model family
COL = {
    "B0_constant": "#9aa0a6", "B1_logistic": "#6c8ebf", "B2_gbt": "#3b6ea5",
    "M1_location": "#2a9d8f", "M2_context": "#e0a83b", "M3_full": "#c0392b",
}
PRETTY = {
    "B0_constant": "B0\nconstant", "B1_logistic": "B1\nlogistic", "B2_gbt": "B2\nGBT",
    "M1_location": "M1\nlocation", "M2_context": "M2\ncontext", "M3_full": "M3\nfull",
}
ORDER = ["B0_constant", "B1_logistic", "B2_gbt", "M1_location", "M2_context", "M3_full"]

cv = pd.read_csv(TD / f"cv_summary_{KEY}.csv").set_index("model").loc[ORDER]
folds = pd.read_csv(TD / f"cv_folds_{KEY}.csv")
hot = pd.read_csv(TD / f"hotspot_holdout_{KEY}.csv").set_index("model")
cal = pd.read_csv(TD / f"calibration_{KEY}.csv")
sl = pd.read_csv(TD / f"per_slice_{KEY}.csv")
base = float(cv["base_rate"].iloc[0])


# ----------------------------------------------------------------------------- 1
def fig_ladder():
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(ORDER))
    ax.bar(x, cv["AP_mean"], yerr=cv["AP_std"], capsize=4,
           color=[COL[m] for m in ORDER], edgecolor="black", lw=0.6, width=0.72)
    ax.axhline(base, color="#555", ls="--", lw=1.2)
    ax.text(len(ORDER) - 0.5, base, f"  base rate (chance AP = {base:.3f})",
            va="bottom", ha="right", fontsize=9, color="#555")
    for xi, m in zip(x, ORDER):
        ax.text(xi, cv["AP_mean"][m] + cv["AP_std"][m] + 0.0015,
                f"{cv['AP_over_base'][m]:.2f}×", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color=COL[m])
    ax.set_xticks(x); ax.set_xticklabels([PRETTY[m] for m in ORDER])
    ax.set_ylabel("Average Precision  (mean ± sd, 25 folds)")
    ax.set_ylim(0, cv["AP_mean"].max() * 1.22)
    ax.set_title("Model ladder — context dominates, location adds a little (men's IPL)")
    ax.annotate("", xy=(4, 0.0905), xytext=(3, 0.0905),
                arrowprops=dict(arrowstyle="->", color="#444", lw=1.1))
    ax.text(3.5, 0.093, "context-only ≫ location-only", ha="center", fontsize=9, color="#444")
    fig.tight_layout(); fig.savefig(OUT / "fig1_model_ladder.png"); plt.close(fig)


# ----------------------------------------------------------------------------- 2
def fig_hotspot():
    obs = hot["hotspot_obs_rate"].iloc[0] * 100
    lo = hot["hotspot_obs_lo"].iloc[0] * 100
    hi = hot["hotspot_obs_hi"].iloc[0] * 100
    models = ["B1_logistic", "B2_gbt", "M1_location", "M2_context", "M3_full"]
    pred = (hot.loc[models, "hotspot_pred_rate"] * 100).values

    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    # observed CI band + base line
    ax.axhspan(lo, hi, color="#c0392b", alpha=0.10, zorder=0)
    ax.axhline(obs, color="#c0392b", lw=1.6, ls="-",
               label=f"observed hotspot rate {obs:.2f}% (Wilson 95% CI)")
    ax.axhline(base * 100, color="#555", lw=1.3, ls="--",
               label=f"base rate {base*100:.2f}%")
    x = np.arange(len(models))
    bars = ax.bar(x, pred, color=[COL[m] for m in models], edgecolor="black",
                  lw=0.6, width=0.6, zorder=3)
    for xi, m, p in zip(x, models, pred):
        inci = lo <= p <= hi
        ax.text(xi, p + 0.04, f"{p:.2f}%", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold")
        ax.text(xi, 3.95, "captures\nhotspot" if inci else "misses\nhotspot",
                ha="center", va="bottom", fontsize=8,
                color="#1a7a1a" if inci else "#b00")
    ax.set_xticks(x); ax.set_xticklabels([PRETTY[m] for m in models])
    ax.set_ylabel("predicted wicket rate in hotspot (%)")
    ax.set_ylim(3.9, max(hi, pred.max()) + 0.45)
    ax.set_title("Does the good-length/outside-off hotspot survive?\n"
                 "Only models with a flexible location term recover the elevation")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax.annotate("context-only predicts\nbelow base → the hotspot\nis NOT a context artifact",
                xy=(3, hot.loc["M2_context", "hotspot_pred_rate"] * 100),
                xytext=(3.05, 5.45), fontsize=8.3, color="#b00", ha="left",
                arrowprops=dict(arrowstyle="->", color="#b00", lw=1.1))
    fig.tight_layout(); fig.savefig(OUT / "fig2_hotspot_survival.png"); plt.close(fig)


# ----------------------------------------------------------------------------- 3
def fig_folds():
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    data = [folds.loc[folds.model == m, "ap"].values for m in ORDER]
    bp = ax.boxplot(data, positions=np.arange(len(ORDER)), widths=0.55,
                    patch_artist=True, showfliers=False, zorder=2,
                    medianprops=dict(color="black", lw=1.3))
    for patch, m in zip(bp["boxes"], ORDER):
        patch.set_facecolor(COL[m]); patch.set_alpha(0.65); patch.set_edgecolor("black")
    rng = np.random.default_rng(0)
    for xi, m in enumerate(ORDER):
        y = folds.loc[folds.model == m, "ap"].values
        ax.scatter(xi + rng.uniform(-0.13, 0.13, len(y)), y, s=10,
                   color=COL[m], edgecolor="black", lw=0.25, zorder=3, alpha=0.8)
    ax.axhline(base, color="#555", ls="--", lw=1.1)
    ax.set_xticks(np.arange(len(ORDER))); ax.set_xticklabels([PRETTY[m] for m in ORDER])
    ax.set_ylabel("Average Precision per fold")
    ax.set_title("Per-fold AP across all 25 folds — the ladder ordering is stable, not noise")
    fig.tight_layout(); fig.savefig(OUT / "fig3_fold_ap_distribution.png"); plt.close(fig)


# ----------------------------------------------------------------------------- 4
def fig_calibration():
    mp = cal["mean_pred"] * 100
    of = cal["obs_freq"] * 100
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    hi = max(mp.max(), of.max()) * 1.08
    ax.plot([0, hi], [0, hi], "k--", lw=1, label="perfect calibration")
    ax.plot(mp, of, "-", color="#c0392b", lw=1.4, zorder=2)
    ax.scatter(mp, of, s=cal["n"] / 90, color="#c0392b", edgecolor="black",
               lw=0.5, zorder=3, label="M3 deciles (size ∝ n)")
    ax.set_xlabel("mean predicted wicket rate (%)")
    ax.set_ylabel("observed wicket frequency (%)")
    ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
    ax.set_title("Calibration — M3 out-of-fold (men's IPL)")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig4_calibration.png"); plt.close(fig)


# ----------------------------------------------------------------------------- 5
def fig_phase():
    g = (sl.groupby(["pace_spin", "phase"], observed=True)[["n", "n_wkt"]].sum()
           .reset_index())
    g["rate"] = 100 * g["n_wkt"] / g["n"]
    phases = ["powerplay", "middle", "death"]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    w = 0.38
    for i, (ps, color) in enumerate([("pace", "#3b6ea5"), ("spin", "#e0a83b")]):
        vals = [g[(g.pace_spin == ps) & (g.phase == ph)]["rate"].iloc[0] for ph in phases]
        xs = np.arange(len(phases)) + (i - 0.5) * w
        ax.bar(xs, vals, width=w, color=color, edgecolor="black", lw=0.5,
               label=ps.capitalize())
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.12, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(base * 100, color="#555", ls="--", lw=1.1,
               label=f"overall {base*100:.2f}%")
    ax.set_xticks(np.arange(len(phases)))
    ax.set_xticklabels([p.capitalize() for p in phases])
    ax.set_ylabel("bowler-wicket rate (%)")
    ax.set_title("Why context wins: wicket rate triples from powerplay to death (men's IPL)")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig5_wicketrate_by_phase.png"); plt.close(fig)


# ----------------------------------------------------------------------------- dashboard
def fig_dashboard():
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    # ladder
    ax = axes[0, 0]; x = np.arange(len(ORDER))
    ax.bar(x, cv["AP_mean"], yerr=cv["AP_std"], capsize=3,
           color=[COL[m] for m in ORDER], edgecolor="black", lw=0.5, width=0.72)
    ax.axhline(base, color="#555", ls="--", lw=1)
    for xi, m in zip(x, ORDER):
        ax.text(xi, cv["AP_mean"][m] + cv["AP_std"][m] + 0.0015,
                f"{cv['AP_over_base'][m]:.2f}×", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=COL[m])
    ax.set_xticks(x); ax.set_xticklabels([PRETTY[m] for m in ORDER], fontsize=9)
    ax.set_ylabel("Average Precision (±sd)"); ax.set_ylim(0, cv["AP_mean"].max() * 1.2)
    ax.set_title("1 — Model ladder: context ≫ location, full is best")
    ax.grid(axis="y", alpha=0.25)
    # hotspot
    ax = axes[0, 1]
    obs = hot["hotspot_obs_rate"].iloc[0] * 100
    lo = hot["hotspot_obs_lo"].iloc[0] * 100; hi = hot["hotspot_obs_hi"].iloc[0] * 100
    models = ["B1_logistic", "B2_gbt", "M1_location", "M2_context", "M3_full"]
    pred = (hot.loc[models, "hotspot_pred_rate"] * 100).values
    ax.axhspan(lo, hi, color="#c0392b", alpha=0.10)
    ax.axhline(obs, color="#c0392b", lw=1.5, label=f"observed {obs:.2f}%")
    ax.axhline(base * 100, color="#555", ls="--", lw=1.2, label=f"base {base*100:.2f}%")
    xx = np.arange(len(models))
    ax.bar(xx, pred, color=[COL[m] for m in models], edgecolor="black", lw=0.5, width=0.6)
    for xi, p in zip(xx, pred):
        ax.text(xi, p + 0.03, f"{p:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels([PRETTY[m] for m in models], fontsize=9)
    ax.set_ylim(3.9, hi + 0.4); ax.set_ylabel("hotspot wicket rate (%)")
    ax.set_title("2 — Hotspot survives: location-aware models recover it")
    ax.legend(fontsize=8.5, loc="upper left"); ax.grid(axis="y", alpha=0.25)
    # calibration
    ax = axes[1, 0]
    mp = cal["mean_pred"] * 100; of = cal["obs_freq"] * 100
    hh = max(mp.max(), of.max()) * 1.08
    ax.plot([0, hh], [0, hh], "k--", lw=1, label="perfect")
    ax.plot(mp, of, "-", color="#c0392b", lw=1.3)
    ax.scatter(mp, of, s=cal["n"] / 110, color="#c0392b", edgecolor="black", lw=0.4)
    ax.set_xlim(0, hh); ax.set_ylim(0, hh); ax.set_aspect("equal")
    ax.set_xlabel("predicted (%)"); ax.set_ylabel("observed (%)")
    ax.set_title("3 — Calibration: M3 tracks the diagonal")
    ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.25)
    # phase
    ax = axes[1, 1]
    g = (sl.groupby(["pace_spin", "phase"], observed=True)[["n", "n_wkt"]].sum().reset_index())
    g["rate"] = 100 * g["n_wkt"] / g["n"]; phases = ["powerplay", "middle", "death"]; w = 0.38
    for i, (ps, color) in enumerate([("pace", "#3b6ea5"), ("spin", "#e0a83b")]):
        vals = [g[(g.pace_spin == ps) & (g.phase == ph)]["rate"].iloc[0] for ph in phases]
        xs = np.arange(len(phases)) + (i - 0.5) * w
        ax.bar(xs, vals, width=w, color=color, edgecolor="black", lw=0.5, label=ps.capitalize())
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.1, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(base * 100, color="#555", ls="--", lw=1.1, label=f"overall {base*100:.2f}%")
    ax.set_xticks(np.arange(len(phases))); ax.set_xticklabels([p.capitalize() for p in phases])
    ax.set_ylabel("bowler-wicket rate (%)")
    ax.set_title("4 — The context signal: phase triples the wicket rate")
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Cricket next-ball wicket model — men's IPL review  (base rate "
                 f"{base*100:.2f}%, 135,174 deliveries, 25-fold match-grouped CV)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT / "summary_dashboard.png"); plt.close(fig)


if __name__ == "__main__":
    fig_ladder(); fig_hotspot(); fig_folds(); fig_calibration(); fig_phase(); fig_dashboard()
    print("wrote:", sorted(p.name for p in OUT.glob("*.png")))
