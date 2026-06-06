"""Phase 3 — publication figures (>=300 dpi), readable by non-cricket readers.

Key figure is the pitch map: the wicket-probability surface drawn as an actual
cricket pitch in the broadcast (bowler's-end) view for a right-handed batter --
batter's stumps + crease drawn, OFF side on the LEFT, length zones labelled
(yorker/full ... short), length increasing downward toward the bowler.

Run after `make model`:  python -m src.figures
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import joblib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .config import CONFIG, get_path, set_global_seed
from .evaluation import wilson
from .features import CAT_FEATURES, CONT_FEATURES, build_features

DPI = CONFIG["figures"]["dpi"]
PROB = CONFIG["figures"]["prob_label"]
MODELED = [k for k, v in CONFIG["datasets"].items()
           if v["role"] in ("primary", "robustness_format")]
NICE = {"mens_ipl": "Men's IPL (T20)", "mens_odi": "Men's ODI"}
PRETTY = {"B0_constant": "constant", "B1_logistic": "logistic", "B2_gbt": "GBT",
          "M1_location": "M1\nlocation", "M2_context": "M2\ncontext", "M3_full": "M3\nfull"}
LENGTH_BANDS = [(0, 2, "yorker/full"), (2, 4, "full"), (4, 7, "good length"),
                (7, 10, "back of length"), (10, 13, "short")]

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": DPI, "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 10.5, "savefig.bbox": "tight",
})


def _reference_row(df: pd.DataFrame) -> np.ndarray:
    ref = [float(df[c].median()) for c in CONT_FEATURES]
    ref += [float(df[c].mode().iloc[0]) for c in CAT_FEATURES]
    return np.array(ref, dtype=float)


# ----------------------------------------------------------- pitch map --------
def _draw_pitch(ax, xlim=(-1.55, 2.85), length_max=13.0) -> None:
    """Cricket-pitch furniture, broadcast (bowler's-end) view, right-handed batter:
    stumps at top, length increasing downward, OFF on the LEFT."""
    ax.set_xlim(*xlim)
    ax.set_ylim(length_max, -0.7)                       # invert -> length 0 (stumps) at TOP
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.add_patch(plt.Rectangle((-1.5, 0), 3.0, length_max, fill=False, ec="black", lw=1.0))
    for lo, hi, lab in LENGTH_BANDS:                    # length-zone bands + labels
        if hi < length_max:
            ax.axhline(hi, color="white", lw=0.5, alpha=0.45)
        ax.text(1.6, (lo + min(hi, length_max)) / 2, lab, ha="left", va="center",
                fontsize=8, color="#333")
    stroke = [pe.withStroke(linewidth=4.5, foreground="black")]
    for sx in (-0.11, 0.0, 0.11):                       # stumps (off / middle / leg)
        ax.plot([sx, sx], [0, -0.5], color="white", lw=3, solid_capstyle="round",
                path_effects=stroke)
    ax.plot([-0.5, 0.5], [1.22, 1.22], color="white", lw=1.1)   # popping crease
    lbl = [pe.withStroke(linewidth=2.5, foreground="black")]
    ax.text(-1.4, 0.7, "OFF", fontsize=9.5, fontweight="bold", color="white",
            ha="left", path_effects=lbl)
    ax.text(1.4, 0.7, "LEG", fontsize=9.5, fontweight="bold", color="white",
            ha="right", path_effects=lbl)
    ax.set_xlabel("line: from middle stump (m)")
    ax.set_ylabel("length: from batter (m)")


def fig_pitch_map(key: str, df: pd.DataFrame, ad) -> None:
    m1 = joblib.load(ad / f"final_M1_location_{key}.pkl")
    m3 = joblib.load(ad / f"final_M3_full_{key}.pkl")
    ref = _reference_row(df)
    ref[len(CONT_FEATURES) + CAT_FEATURES.index("rh_code")] = 1.0      # right-hander
    px = np.linspace(-1.5, 1.5, 100)         # line (pitch_x): OFF negative -> drawn left
    ln = np.linspace(0.0, 13.0, 100)         # length from batter's stumps

    def surface(g):
        YY, XX = np.meshgrid(ln, px, indexing="ij")
        G = np.tile(ref, (YY.size, 1))
        G[:, 0] = YY.ravel()
        G[:, 1] = -XX.ravel()                # right-hander: line_off = -pitch_x
        return g.predict_proba(G).reshape(YY.shape)

    # Mask cells with too few real deliveries so we never display spline
    # extrapolation into empty regions (and so the colour scale spans real data).
    rh = df[df["rh_code"] == 1]
    def _edges(c):
        d = c[1] - c[0]
        return np.r_[c - d / 2, c[-1] + d / 2]
    cnt, _, _ = np.histogram2d(rh["pitch_x"], rh["pitch_y"], bins=[_edges(px), _edges(ln)])
    dens = gaussian_filter(cnt.T, sigma=2.0)              # -> (len(ln), len(px))
    unsupported = dens < 0.01 * dens.max()
    cmap = plt.cm.magma.copy(); cmap.set_bad("#e9e9e9")

    s1 = np.ma.masked_where(unsupported, surface(m1))
    s3 = np.ma.masked_where(unsupported, surface(m3))
    vmax = float(max(s1.max(), s3.max()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    for ax, s, name in [(axes[0], s1, "Pitch location only"),
                        (axes[1], s3, "After match context")]:
        ax.set_facecolor("#e9e9e9")
        pc = ax.pcolormesh(px, ln, s, cmap=cmap, vmin=0, vmax=vmax, shading="auto")
        _draw_pitch(ax)
        ax.set_title(name, fontsize=11)
        fig.colorbar(pc, ax=ax, label=PROB, fraction=0.05, pad=0.02)
    axes[1].set_ylabel("")
    fig.suptitle(f"Where a wicket is most likely — right-handed batter — {NICE.get(key, key)}\n"
                 "grey = too few balls bowled there to estimate", fontsize=11.5)
    fig.savefig(get_path("figures_dir") / f"fig_pitch_map_{key}.png")
    plt.close(fig)


# --------------------------------------------------- other figures ------------
def fig_model_ladder(key: str, td, fd) -> None:
    s = pd.read_csv(td / f"cv_summary_{key}.csv")
    order = ["B0_constant", "B1_logistic", "B2_gbt", "M1_location", "M2_context", "M3_full"]
    s = s.set_index("model").loc[[m for m in order if m in s["model"].values]].reset_index()
    colors = ["#999999", "#4c72b0", "#4c72b0", "#dd8452", "#dd8452", "#c44e52"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar([PRETTY[m] for m in s["model"]], s["AP_mean"], yerr=s["AP_std"], capsize=3,
           color=colors[:len(s)], edgecolor="black", lw=0.5)
    ax.axhline(s.loc[s["model"] == "B0_constant", "AP_mean"].iloc[0],
               color="grey", ls="--", lw=1, label="chance")
    ax.set_ylabel("Average Precision (mean ± sd)")
    ax.set_title(f"Wicket-prediction skill — {NICE.get(key, key)}")
    ax.legend(fontsize=9, loc="upper left")
    fig.savefig(fd / f"fig_model_ladder_{key}.png")
    plt.close(fig)


def fig_reliability(key: str, td, fd) -> None:
    c = pd.read_csv(td / f"calibration_{key}.csv")
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    hi = float(c["mean_pred"].max())
    ax.plot([0, hi], [0, hi], "k--", lw=1, label="perfect")
    ax.plot(c["mean_pred"], c["obs_freq"], "o-", color="#c44e52", label="M3 (out-of-fold)")
    ax.set_xlabel(f"predicted {PROB}")
    ax.set_ylabel("observed wicket rate")
    ax.set_title(f"Calibration — {NICE.get(key, key)}")
    ax.legend(fontsize=9)
    fig.savefig(fd / f"fig_reliability_{key}.png")
    plt.close(fig)


def fig_length_profile(key: str, df: pd.DataFrame, fd) -> None:
    edges = [0, *CONFIG["zones"]["length_edges_m"], 14]
    labels = ["yorker/\nfull", "full", "good\nlength", "back of\na length", "short"]
    df = df.assign(lz=pd.cut(df["pitch_y"], edges, labels=labels))
    rows = []
    for lz, g in df.groupby("lz", observed=True):
        p, lo, hi = wilson(int(g["y"].sum()), len(g))
        rows.append((str(lz), 100 * p, 100 * (p - lo), 100 * (hi - p)))
    r = pd.DataFrame(rows, columns=["zone", "rate", "lo", "hi"])
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.bar(r["zone"], r["rate"], yerr=[r["lo"], r["hi"]], capsize=4,
           color="#55a868", edgecolor="black", lw=0.5)
    ax.axhline(100 * df["y"].mean(), color="grey", ls="--", lw=1, label="overall")
    ax.set_ylabel("wicket rate (%)")
    ax.set_title(f"Wicket rate by length — {NICE.get(key, key)}")
    ax.legend(fontsize=9)
    fig.savefig(fd / f"fig_length_profile_{key}.png")
    plt.close(fig)


def main() -> None:
    set_global_seed()
    td, ad, fd = get_path("tables_dir"), get_path("artifacts_dir"), get_path("figures_dir")
    for key in MODELED:
        if not (ad / f"final_M3_full_{key}.pkl").exists():
            print(f"[skip] {key}: model artifacts missing (run `make model`)")
            continue
        df = build_features(key)
        df["y"] = df["y"].astype(int)
        fig_pitch_map(key, df, ad)
        fig_model_ladder(key, td, fd)
        fig_reliability(key, td, fd)
        fig_length_profile(key, df, fd)
        print(f"[figures] {key}: pitch-map, ladder, reliability, length-profile -> {fd}")


if __name__ == "__main__":
    main()
