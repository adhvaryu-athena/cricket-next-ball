"""Coach-facing figures for the prescriptive extension (>=300 dpi).

* fig_recency_value   - does recent ball-by-ball history add predictive skill?
                        (B0/GBT/M3/M4 cross-validated AP, the M4-vs-M3 story).
* fig_where_to_bowl   - the prescriptive map: masked reward surface drawn on the
                        pitch (broadcast view, off LEFT, reusing the paper's
                        _draw_pitch), one panel per phase, with the recommended
                        zone starred. Grey = too few real balls to advise.
* fig_zone_calibration- per length x line zone, OOF observed wicket rate (Wilson)
                        vs predicted — the honesty weld for the surface.

Run after `make model-seq` + `make prescribe`:  python -m src.seq.figures_seq
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import joblib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import CONFIG, get_path, set_global_seed
from ..figures import _draw_pitch                      # reuse the paper's pitch furniture
from .evaluate_seq import zone_calibration
from .features_seq import build_features_seq
from .prescribe import make_grid, recommend, reference_context

DPI = CONFIG["figures"]["dpi"]
PROB = CONFIG["figures"]["prob_label"]
MODELED = [k for k, v in CONFIG["datasets"].items()
           if v["role"] in ("primary", "robustness_format")]
NICE = {"mens_ipl": "Men's IPL (T20)", "mens_odi": "Men's ODI"}
PRETTY = {"B0_constant": "constant", "B2_gbt": "GBT",
          "M3_full": "M3\nloc+ctx", "M4_full": "M4\n+recency"}
PHASES = ["powerplay", "middle", "death"]

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": DPI, "font.size": 11,
                     "axes.titlesize": 12, "axes.labelsize": 10.5, "savefig.bbox": "tight"})


def fig_recency_value(key: str, td, fd) -> None:
    s = pd.read_csv(td / f"cv_summary_seq_{key}.csv").set_index("model")
    order = [m for m in ["B0_constant", "B2_gbt", "M3_full", "M4_full"] if m in s.index]
    s = s.loc[order]
    colors = {"B0_constant": "#999999", "B2_gbt": "#4c72b0",
              "M3_full": "#dd8452", "M4_full": "#c44e52"}
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.bar([PRETTY[m] for m in order], s["AP_mean"], yerr=s["AP_std"], capsize=3,
           color=[colors[m] for m in order], edgecolor="black", lw=0.5)
    ax.axhline(s.loc["B0_constant", "AP_mean"], color="grey", ls="--", lw=1, label="base rate")
    gain = s.loc["M4_full", "AP_mean"] - s.loc["M3_full", "AP_mean"]
    ax.set_ylabel("Average Precision (mean ± sd)")
    ax.set_title(f"Does recent history add? — {NICE.get(key, key)}\n"
                 f"M4−M3 AP gain = {gain:+.4f}")
    ax.legend(fontsize=9)
    fig.savefig(fd / f"fig_recency_value_{key}.png")
    plt.close(fig)


def fig_where_to_bowl(key: str, df, wgam, rgam, fd, pace_spin: str = "pace",
                      hand: str = "RH") -> None:
    grid = make_grid()
    len_axis, line_axis = grid
    px = -line_axis                                     # off side -> negative pitch_x (left)
    order = np.argsort(px)
    rh_code = 1 if hand == "RH" else 0

    surfaces = []
    for ph in PHASES:
        subset = ((df["phase"] == ph) & (df["rh_code"] == rh_code)
                  & (df["pace_spin"] == pace_spin))
        if subset.sum() < CONFIG["prescribe"]["support"]["min_zone_deliveries"]:
            surfaces.append((ph, None, None))
            continue
        ctx = reference_context(df, subset=df.index.isin(df[subset].index))
        rec = recommend(df, wgam, rgam, ctx, grid)
        surfaces.append((ph, rec, subset.sum()))

    vmax = max([np.nanmax(np.where(r["recommendable"], r["reward"], np.nan))
                for _, r, _ in surfaces if r is not None and r["recommended"]] or [1.0])
    vmin = min([np.nanmin(np.where(r["recommendable"], r["reward"], np.nan))
                for _, r, _ in surfaces if r is not None and r["recommended"]] or [0.0])
    cmap = plt.cm.viridis.copy(); cmap.set_bad("#e9e9e9")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), sharey=True)
    for ax, (ph, rec, n) in zip(axes, surfaces):
        ax.set_facecolor("#e9e9e9")
        if rec is None or rec["recommended"] is None:
            _draw_pitch(ax)
            ax.set_title(f"{ph}\n(insufficient data — no advice)", fontsize=10.5)
            continue
        masked = np.where(rec["recommendable"], rec["reward"], np.nan)
        pc = ax.pcolormesh(px[order], len_axis, masked[:, order], cmap=cmap,
                           vmin=vmin, vmax=vmax, shading="auto")
        _draw_pitch(ax)
        r = rec["recommended"]
        ax.plot(-r["line_off_m"], r["length_m"], marker="*", ms=22, color="white",
                mec="black", mew=1.2,
                path_effects=[pe.withStroke(linewidth=3, foreground="black")])
        ax.set_title(f"{ph}  (n={int(n):,})\n"
                     f"rec: {r['length_zone']}/{r['line_zone']}  "
                     f"p={r['p_wkt']:.3f}, runs={r['e_runs']:.2f}", fontsize=10)
        fig.colorbar(pc, ax=ax, label="reward = P(wkt) − λ·E[runs]", fraction=0.05, pad=0.02)
    axes[0].set_ylabel("length: from batter (m)")
    fig.suptitle(f"Where to bowl — {pace_spin}, {hand} batter — {NICE.get(key, key)}\n"
                 "★ = recommended zone;  grey = too few real balls to advise", fontsize=12)
    fig.savefig(fd / f"fig_where_to_bowl_{key}.png")
    plt.close(fig)


def fig_zone_calibration(key: str, ad, fd) -> None:
    oof = pd.read_csv(ad / f"oof_seq_{key}.csv.gz")
    zc = zone_calibration(oof)
    ok = zc[~zc["thin_flag"]]
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    hi = float(max(zc["obs_hi"].max(), zc["pred_rate"].max()))
    ax.plot([0, hi], [0, hi], "k--", lw=1, label="perfect")
    ax.errorbar(ok["pred_rate"], ok["obs_rate"],
                yerr=[ok["obs_rate"] - ok["obs_lo"], ok["obs_hi"] - ok["obs_rate"]],
                fmt="o", color="#c44e52", capsize=3, label="supported zones")
    thin = zc[zc["thin_flag"]]
    ax.scatter(thin["pred_rate"], thin["obs_rate"], facecolors="none",
               edgecolors="grey", label="thin (flagged)")
    ax.set_xlabel(f"predicted {PROB} (M4)")
    ax.set_ylabel("observed wicket rate (Wilson 95%)")
    ax.set_title(f"Per-zone calibration — {NICE.get(key, key)}")
    ax.legend(fontsize=9)
    fig.savefig(fd / f"fig_zone_calibration_{key}.png")
    plt.close(fig)


def main() -> None:
    set_global_seed()
    td, ad, fd = get_path("tables_dir"), get_path("artifacts_dir"), get_path("figures_dir")
    for key in MODELED:
        if not (ad / f"final_M4_full_seq_{key}.pkl").exists():
            print(f"[skip] {key}: seq artifacts missing (run `make model-seq`)")
            continue
        df = build_features_seq(key)
        wgam = joblib.load(ad / f"final_M4_full_seq_{key}.pkl")
        rgam = joblib.load(ad / f"final_runs_seq_{key}.pkl")
        fig_recency_value(key, td, fd)
        fig_where_to_bowl(key, df, wgam, rgam, fd)
        fig_zone_calibration(key, ad, fd)
        print(f"[figures-seq] {key}: recency-value, where-to-bowl, zone-calibration -> {fd}")


if __name__ == "__main__":
    main()
