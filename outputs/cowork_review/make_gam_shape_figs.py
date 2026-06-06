"""The fitted shape of the GAM, reconstructed from the model's own out-of-fold
predictions (outputs/artifacts/oof_mens_ipl.csv.gz) -- pandas only, no pygam.

M1 is location-only, so its predicted P(wicket) is a deterministic function of
(length, line): binning p_M1 over the pitch recovers the fitted te(length,line)
surface exactly. M3's binned prediction is the same surface after context is in
the model (averaged over the real context mix at each spot). Observed y is the
raw data the GAM smooths."""
from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
OOF = HERE.parent / "artifacts" / "oof_mens_ipl.csv.gz"
OUT = HERE
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 190, "savefig.bbox": "tight",
                     "font.size": 11, "axes.titlesize": 12})

df = pd.read_csv(OOF)
for c in ["p_M1_location", "p_M3_full", "y"]:
    df[c] = df[c].astype(float)
HL, HO = (4.0, 7.0), (0.11, 0.90)     # good length / outside off (config)
base = df["y"].mean() * 100


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return (c-h)*100, (c+h)*100


# ===================================================== Fig 1: fitted surfaces
def fig_surface():
    sub = df[(df.pitch_y.between(0.5, 12)) & (df.line_off.between(-1.05, 1.2))]
    xe = np.linspace(-1.05, 1.2, 29)        # line bins
    ye = np.linspace(0.5, 12, 31)           # length bins
    cnt, _, _ = np.histogram2d(sub.line_off, sub.pitch_y, bins=[xe, ye])
    NMIN = 35

    def grid(col):
        s, _, _ = np.histogram2d(sub.line_off, sub.pitch_y, bins=[xe, ye],
                                 weights=sub[col])
        m = np.divide(s, cnt, out=np.full_like(s, np.nan), where=cnt > 0)
        m[cnt < NMIN] = np.nan
        return m.T * 100                     # rows = length, cols = line

    g1, g3 = grid("p_M1_location"), grid("p_M3_full")
    vmax = np.nanpercentile(np.concatenate([g1.ravel(), g3.ravel()]), 99)
    ycent = 0.5 * (ye[:-1] + ye[1:])
    print("length(m) -> mean M1%% by row:",
          {round(float(l), 1): round(float(np.nanmean(r)), 2) for l, r in zip(ycent, g1)})

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 6.0), sharey=True)
    panels = [(g1, "M1 — location only\nthe fitted te(length, line) surface"),
              (g3, "M3 — location + context\nsame surface once context is in the model")]
    for ax, (g, name) in zip(axes, panels):
        pc = ax.pcolormesh(xe, ye, g, cmap="magma", vmin=0, vmax=vmax, shading="flat")
        ax.add_patch(plt.Rectangle((HO[0], HL[0]), HO[1]-HO[0], HL[1]-HL[0],
                                   fill=False, ec="cyan", lw=2.0, ls="--"))
        ax.axvline(0, color="white", lw=0.8, ls=":")
        ax.set_title(name, fontsize=11.5)
        ax.set_xlabel("line:  off side →   (m, batter-relative)")
        fig.colorbar(pc, ax=ax, label="predicted P(wicket) %", fraction=0.046, pad=0.04)
    axes[0].set_ylabel("length from batter's stumps (m)\n← fuller        shorter →")
    fig.suptitle("The fitted GAM location surface — men's IPL\n"
                 "dashed cyan = conventional good-length / outside-off hotspot;  "
                 "bright = higher wicket probability", fontsize=12.5, y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_gam_surface.png"); plt.close(fig)
    print("surface: M1 peak %.2f%%  M3 peak %.2f%%" % (np.nanmax(g1), np.nanmax(g3)))


# ============================================ Fig 2: 1-D shapes + context effects
def fig_profiles():
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.4))

    # (A) length profile
    ax = axes[0, 0]
    le = np.arange(0.5, 12.01, 0.5)
    d = df[df.pitch_y.between(0.5, 12)].copy()
    d["lb"] = pd.cut(d.pitch_y, le)
    g = d.groupby("lb", observed=True)
    mid = [iv.mid for iv in g.groups.keys()]
    ax.plot(mid, g["p_M1_location"].mean()*100, color="#2a9d8f", lw=2.2, label="M1 predicted")
    ax.plot(mid, g["p_M3_full"].mean()*100, color="#c0392b", lw=2.2, label="M3 predicted")
    obs = g["y"].mean()*100
    ci = [wilson(int(gr.y.sum()), len(gr)) for _, gr in g]
    ax.fill_between(mid, [c[0] for c in ci], [c[1] for c in ci], color="#888", alpha=0.18)
    ax.plot(mid, obs.values, "o", color="#333", ms=3.5, label="observed (95% CI)")
    ax.axvspan(HL[0], HL[1], color="#e0a83b", alpha=0.13)
    ax.set_xlabel("length from stumps (m)"); ax.set_ylabel("P(wicket) %")
    ax.set_title("Length profile — bimodal: good length + very short"); ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # (B) line profile at good length
    ax = axes[0, 1]
    lo = np.arange(-1.0, 1.21, 0.1)
    d = df[df.pitch_y.between(*HL) & df.line_off.between(-1.0, 1.2)].copy()
    d["xb"] = pd.cut(d.line_off, lo)
    g = d.groupby("xb", observed=True)
    mid = [iv.mid for iv in g.groups.keys()]
    ax.plot(mid, g["p_M1_location"].mean()*100, color="#2a9d8f", lw=2.2, label="M1 predicted")
    obs = g["y"].mean()*100
    ax.plot(mid, obs.values, "o", color="#333", ms=3.5, label="observed")
    ax.axvspan(HO[0], HO[1], color="#e0a83b", alpha=0.13)
    ax.axvline(0, color="#555", lw=0.8, ls=":")
    ax.set_xlabel("line (m, off side →)"); ax.set_ylabel("P(wicket) %")
    ax.set_title("Line profile at good length — peak just outside off"); ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # (C) phase effect: model vs observed
    ax = axes[1, 0]
    phases = ["powerplay", "middle", "death"]
    g = df.groupby("phase", observed=True)
    obs = [df[df.phase == p].y.mean()*100 for p in phases]
    pred = [df[df.phase == p].p_M3_full.mean()*100 for p in phases]
    x = np.arange(3); w = 0.38
    ax.bar(x-w/2, obs, w, color="#3b6ea5", edgecolor="black", lw=0.5, label="observed")
    ax.bar(x+w/2, pred, w, color="#c0392b", alpha=0.85, edgecolor="black", lw=0.5, label="M3 predicted")
    ax.axhline(base, color="#555", ls="--", lw=1, label=f"overall {base:.1f}%")
    ax.set_xticks(x); ax.set_xticklabels([p.capitalize() for p in phases])
    ax.set_ylabel("wicket rate %"); ax.set_title("Phase effect — the dominant context signal")
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25)

    # (D) local calibration of the surface
    ax = axes[1, 1]
    sub = df[(df.pitch_y.between(0.5, 12)) & (df.line_off.between(-1.05, 1.2))].copy()
    sub["lb"] = pd.cut(sub.pitch_y, np.linspace(0.5, 12, 17))
    sub["xb"] = pd.cut(sub.line_off, np.linspace(-1.05, 1.2, 17))
    cell = sub.groupby(["lb", "xb"], observed=True).agg(
        pred=("p_M3_full", "mean"), obs=("y", "mean"), n=("y", "size"))
    cell = cell[cell.n >= 40]
    ax.scatter(cell.pred*100, cell.obs*100, s=np.clip(cell.n/12, 5, 80),
               color="#c0392b", alpha=0.5, edgecolor="black", lw=0.3)
    mx = max(cell.pred.max(), cell.obs.max())*100*1.05
    ax.plot([0, mx], [0, mx], "k--", lw=1)
    ax.set_xlim(0, mx); ax.set_ylim(0, mx); ax.set_aspect("equal")
    ax.set_xlabel("M3 predicted % (per pitch cell)"); ax.set_ylabel("observed % (per pitch cell)")
    ax.set_title("The surface is locally honest (size ∝ n)"); ax.grid(alpha=0.25)

    fig.suptitle("The shape of the GAM in 1-D — fitted curves vs the data they smooth (men's IPL)",
                 fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_gam_profiles.png"); plt.close(fig)
    print("profiles done")


if __name__ == "__main__":
    fig_surface(); fig_profiles()
    print("DONE", sorted(p.name for p in OUT.glob("fig_gam_*.png")))
