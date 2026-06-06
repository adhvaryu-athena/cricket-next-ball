"""Coach-facing figures for the prescriptive extension (>=300 dpi).

* fig_recency_value    - does recent ball-by-ball history add predictive skill?
                         (B0/GBT/M3/M4 cross-validated AP, the M4-vs-M3 story).
* fig_wicket_map       - masked P(wicket) surface drawn on the pitch (broadcast
                         view, off LEFT, reusing the paper's _draw_pitch), one
                         panel per phase, with the frontier "attacking" and
                         "defensive" zones marked. Grey = too few real balls.
* fig_tradeoff_frontier- the decision view: per supported zone, P(wicket) vs
                         E[runs], with the Pareto frontier highlighted so a coach
                         picks aggression. One panel per phase.
* fig_zone_calibration - per zone, OOF observed (Wilson) vs predicted wicket rate.

Run after `make model-seq`:  python -m src.seq.figures_seq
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
from .evaluate_seq import LENGTH_LABELS, LINE_LABELS, zone_calibration
from .features_seq import PRESCRIBE_MODEL, build_features_seq
from .prescribe import make_grid, recommend, reference_context

DPI = CONFIG["figures"]["dpi"]
PROB = CONFIG["figures"]["prob_label"]
MODELED = [k for k, v in CONFIG["datasets"].items()
           if v["role"] in ("primary", "robustness_format")]
NICE = {"mens_ipl": "Men's IPL (T20)", "mens_odi": "Men's ODI"}
PRETTY = {"B0_constant": "constant", "B2_gbt": "GBT", "M3_full": "M3\nloc+ctx",
          "M4_full": "M4\n+recency", "M5_phaseloc": "M5\nloc×phase"}
PHASES = ["powerplay", "middle", "death"]
LEN_BOUNDS = [0.0, *CONFIG["zones"]["length_edges_m"], 13.0]
LINE_BOUNDS = [-1.0, *CONFIG["zones"]["line_off_edges_m"], 1.5]

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": DPI, "font.size": 11,
                     "axes.titlesize": 12, "axes.labelsize": 10.5, "savefig.bbox": "tight"})


def _zone_centroid(length_zone: str, line_zone: str):
    i, j = LENGTH_LABELS.index(length_zone), LINE_LABELS.index(line_zone)
    return (LEN_BOUNDS[i] + LEN_BOUNDS[i + 1]) / 2, (LINE_BOUNDS[j] + LINE_BOUNDS[j + 1]) / 2


def _stratum_recs(df, wgam, rgam, grid, pace_spin, hand):
    rh_code = 1 if hand == "RH" else 0
    recs = []
    for ph in PHASES:
        subset = ((df["phase"] == ph) & (df["rh_code"] == rh_code) & (df["pace_spin"] == pace_spin))
        if subset.sum() < CONFIG["prescribe"]["support"]["min_zone_deliveries"]:
            recs.append((ph, None, 0))
            continue
        ctx = reference_context(df, subset=df.index.isin(df[subset].index))
        recs.append((ph, recommend(df, wgam, rgam, ctx, grid), int(subset.sum())))
    return recs


def fig_recency_value(key: str, td, fd) -> None:
    s = pd.read_csv(td / f"cv_summary_seq_{key}.csv").set_index("model")
    order = [m for m in ["B0_constant", "B2_gbt", "M3_full", "M4_full", "M5_phaseloc"] if m in s.index]
    s = s.loc[order]
    colors = {"B0_constant": "#999999", "B2_gbt": "#4c72b0", "M3_full": "#dd8452",
              "M4_full": "#c44e52", "M5_phaseloc": "#8172b3"}
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.bar([PRETTY[m] for m in order], s["AP_mean"], yerr=s["AP_std"], capsize=3,
           color=[colors[m] for m in order], edgecolor="black", lw=0.5)
    ax.axhline(s.loc["B0_constant", "AP_mean"], color="grey", ls="--", lw=1, label="base rate")
    g4 = s.loc["M4_full", "AP_mean"] - s.loc["M3_full", "AP_mean"]
    g5 = s.loc["M5_phaseloc", "AP_mean"] - s.loc["M3_full", "AP_mean"] if "M5_phaseloc" in s.index else float("nan")
    ax.set_ylabel("Average Precision (mean ± sd)")
    ax.set_title(f"Skill ladder — {NICE.get(key, key)}\n"
                 f"M4−M3 (recency) = {g4:+.4f},  M5−M3 (loc×phase) = {g5:+.4f}")
    ax.legend(fontsize=9)
    fig.savefig(fd / f"fig_recency_value_{key}.png")
    plt.close(fig)


def fig_wicket_map(key, df, wgam, rgam, fd, pace_spin="pace", hand="RH") -> None:
    grid = make_grid()
    len_axis, line_axis = grid
    px = -line_axis                                     # off side -> negative pitch_x (left)
    order = np.argsort(px)
    recs = _stratum_recs(df, wgam, rgam, grid, pace_spin, hand)
    vmax = max([np.nanmax(np.where(r["recommendable"], r["p_wkt"], np.nan))
                for _, r, _ in recs if r and not r["refused"]] or [0.06])
    cmap = plt.cm.magma.copy(); cmap.set_bad("#e9e9e9")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), sharey=True)
    for ax, (ph, rec, n) in zip(axes, recs):
        ax.set_facecolor("#e9e9e9")
        if rec is None or rec["refused"]:
            _draw_pitch(ax); ax.set_title(f"{ph}\n(insufficient data)", fontsize=10.5); continue
        masked = np.where(rec["recommendable"], rec["p_wkt"], np.nan)
        pc = ax.pcolormesh(px[order], len_axis, masked[:, order], cmap=cmap,
                           vmin=0, vmax=vmax, shading="auto")
        _draw_pitch(ax)
        for end, color, lab in [("aggressive", "#2ca02c", "attack"), ("economical", "#1f77b4", "save")]:
            z = rec[end]
            cy, cx = _zone_centroid(z["length_zone"], z["line_zone"])
            ax.plot(-cx, cy, marker="*", ms=20, color=color, mec="white", mew=1.3,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="black")], label=lab)
        ax.set_title(f"{ph}  (n={int(n):,})", fontsize=10.5)
        fig.colorbar(pc, ax=ax, label=PROB, fraction=0.05, pad=0.02)
    axes[0].set_ylabel("length: from batter (m)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Wicket-probability map — {pace_spin}, {hand} batter — {NICE.get(key, key)}\n"
                 "★ attack = highest-wicket frontier zone, ★ save = most economical;  "
                 "grey = too few real balls", fontsize=11.5)
    fig.subplots_adjust(top=0.80)
    fig.savefig(fd / f"fig_wicket_map_{key}.png")
    plt.close(fig)


def fig_tradeoff_frontier(key, df, wgam, rgam, fd, pace_spin="pace", hand="RH") -> None:
    recs = _stratum_recs(df, wgam, rgam, make_grid(), pace_spin, hand)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for ax, (ph, rec, n) in zip(axes, recs):
        if rec is None or rec["refused"]:
            ax.set_title(f"{ph}\n(insufficient data)", fontsize=10.5); continue
        t = rec["zone_tradeoff"]
        ax.scatter(t["e_runs"], 100 * t["p_wkt"], s=28, color="#bbbbbb", label="supported zone", zorder=2)
        fr = t[t["on_frontier"]].sort_values("e_runs")
        ax.plot(fr["e_runs"], 100 * fr["p_wkt"], "-o", color="#c44e52", lw=1.5,
                label="Pareto frontier", zorder=3)
        for r in fr.itertuples():
            ax.annotate(f"{r.length_zone}/{r.line_zone}", (r.e_runs, 100 * r.p_wkt),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("E[runs] per ball")
        ax.set_title(f"{ph}  (n={int(n):,})", fontsize=10.5)
    axes[0].set_ylabel(f"model {PROB} (%)")
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle(f"Where to bowl — wicket vs runs trade-off — {pace_spin}, {hand} — "
                 f"{NICE.get(key, key)}\n(coach picks aggression along the frontier; "
                 "no single 'best' is imposed)", fontsize=11.5)
    fig.subplots_adjust(top=0.80)
    fig.savefig(fd / f"fig_tradeoff_frontier_{key}.png")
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
        if not (ad / f"final_{PRESCRIBE_MODEL}_seq_{key}.pkl").exists():
            print(f"[skip] {key}: seq artifacts missing (run `make model-seq`)")
            continue
        df = build_features_seq(key)
        df["hand"] = np.where(df["rh_code"] == 1, "RH", "LH")
        wgam = joblib.load(ad / f"final_{PRESCRIBE_MODEL}_seq_{key}.pkl")
        rgam = joblib.load(ad / f"final_runs_seq_{key}.pkl")
        fig_recency_value(key, td, fd)
        fig_wicket_map(key, df, wgam, rgam, fd)
        fig_tradeoff_frontier(key, df, wgam, rgam, fd)
        fig_zone_calibration(key, ad, fd)
        print(f"[figures-seq] {key}: recency-value, wicket-map, tradeoff-frontier, "
              f"zone-calibration -> {fd}")


if __name__ == "__main__":
    main()
