"""The prescriptive "where should the bowler pitch?" tool — frontier edition.

Rather than collapse wickets and runs into one weight (which forces an arbitrary
"a wicket = N runs" choice), the tool reports the **wicket-vs-runs trade-off** per
pitch zone and the **Pareto frontier** of non-dominated zones, so a coach chooses
aggression: the high-P(wkt) end (attacking, costs runs) through the low-E[runs]
end (defensive). Each zone carries its OBSERVED wicket rate (Wilson 95% CI) and
delivery count, so confidence is visible, not just a point estimate.

Everything is doubly support-gated and REFUSES where data is thin — the guard
against the project's known failure mode (a phantom hotspot from ~16 balls/0
wickets): (1) a kernel-density mask over real deliveries (figures.py recipe) and
(2) a coarse-zone support floor (min deliveries + min wickets).

P(wkt) comes from the wicket GAM (M4_full); E[runs] from the runs GAM; both refit
on all data by models_seq. This is decision-support on observational data, not a
causal guarantee — see evaluate_seq.policy_backtest for the honest (associational)
validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from ..config import CONFIG, get_path, set_global_seed
from ..evaluation import wilson
from .evaluate_seq import LENGTH_LABELS, LINE_LABELS, STRATA, assign_zones
from .features_seq import PRESCRIBE_MODEL, SEQ_CAT, SEQ_CONT, IDX_LOC

MODELED = [k for k, v in CONFIG["datasets"].items()
           if v["role"] in ("primary", "robustness_format")]


# --------------------------------------------------------------- grid ---------
def _axis(spec):
    lo, hi, n = spec
    return np.linspace(lo, hi, int(n))


def make_grid(cfg: dict = CONFIG):
    g = cfg["prescribe"]["grid"]
    return _axis(g["length"]), _axis(g["line_off"])      # (len_axis, line_axis)


def _edges(centers: np.ndarray) -> np.ndarray:
    d = centers[1] - centers[0]
    return np.r_[centers - d / 2, centers[-1] + d / 2]


# --------------------------------------------------- context template ---------
def reference_context(df: pd.DataFrame, subset: np.ndarray | None = None) -> np.ndarray:
    """A realistic feature vector: median of continuous + mode of categorical
    features over the pool (optionally a stratum subset). Location entries are
    placeholders — recommend()/surfaces() overwrite them with the grid."""
    d = df if subset is None else df.loc[subset]
    ref = [float(d[c].median()) for c in SEQ_CONT]
    ref += [float(d[c].mode().iloc[0]) for c in SEQ_CAT]
    return np.asarray(ref, dtype=float)


# ----------------------------------------------------- surfaces & support -----
def surfaces(wgam, rgam, ctx: np.ndarray, grid):
    """Return (p_wkt, e_runs) grids of shape (len(len_axis), len(line_axis))."""
    len_axis, line_axis = grid
    YY, XX = np.meshgrid(len_axis, line_axis, indexing="ij")     # rows=length, cols=line
    G = np.tile(ctx, (YY.size, 1))
    G[:, IDX_LOC[0]] = YY.ravel()                                # pitch_y (length)
    G[:, IDX_LOC[1]] = XX.ravel()                                # line_off (mirrored)
    p = np.clip(np.asarray(wgam.predict_proba(G), float), 1e-6, 1 - 1e-6)
    r = np.clip(np.asarray(rgam.predict(G), float), 0.0, None)   # expected runs >= 0
    return p.reshape(YY.shape), r.reshape(YY.shape)


def density_mask(df: pd.DataFrame, grid, cfg: dict = CONFIG) -> np.ndarray:
    """True where there are too few real deliveries to trust the surface
    (smoothed kernel density < frac * max) — same discipline as figures.py."""
    sup = cfg["prescribe"]["support"]
    len_axis, line_axis = grid
    cnt, _, _ = np.histogram2d(df["pitch_y"], df["line_off"],
                               bins=[_edges(len_axis), _edges(line_axis)])
    dens = gaussian_filter(cnt, sigma=sup["smooth_sigma"])
    return dens < sup["density_floor_frac"] * dens.max()


def zone_support(df: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    """Per coarse length x line zone: real delivery/wicket counts, observed wicket
    rate (Wilson 95%), and whether it clears the support floor for recommendation."""
    sup = cfg["prescribe"]["support"]
    d = assign_zones(df, cfg)
    rows = []
    for (lz, lnz), g in d.groupby(["length_zone", "line_zone"], observed=True):
        n, k = len(g), int(g["y"].sum())
        obs, lo, hi = wilson(k, n)
        rows.append({"length_zone": lz, "line_zone": lnz, "n": n, "n_wkt": k,
                     "obs_rate": obs, "obs_lo": lo, "obs_hi": hi,
                     "mean_runs": float(g["runs_off_ball"].mean()),
                     "supported": (n >= sup["min_zone_deliveries"]) and (k >= sup["min_zone_wickets"])})
    return pd.DataFrame(rows)


def _grid_zone_indices(grid, cfg: dict = CONFIG):
    """Map each grid axis position to its coarse length/line label index."""
    len_axis, line_axis = grid
    z = cfg["zones"]
    return np.digitize(len_axis, z["length_edges_m"]), np.digitize(line_axis, z["line_off_edges_m"])


def _pareto_frontier(tradeoff: pd.DataFrame) -> pd.Series:
    """Skyline (maximize p_wkt, minimize e_runs): a zone is on the frontier iff no
    other zone has both >= p_wkt and <= e_runs."""
    order = tradeoff.sort_values(["p_wkt", "e_runs"], ascending=[False, True])
    on, min_runs = [], np.inf
    for idx, r in order.iterrows():
        if r["e_runs"] < min_runs - 1e-9:
            on.append(idx)
            min_runs = r["e_runs"]
    return tradeoff.index.isin(on)


# --------------------------------------------------------- recommend ----------
def recommend(df, wgam, rgam, ctx, grid=None, cfg: dict = CONFIG) -> dict:
    """Build the wicket-vs-runs trade-off across supported zones for one context.
    Doubly support-gated; refuses when no zone clears the floor. Returns the model
    surfaces, the recommendable mask, the per-zone trade-off (with Pareto frontier
    flag + observed-rate intervals), and the two frontier ends."""
    grid = make_grid(cfg) if grid is None else grid
    len_axis, line_axis = grid
    p, e_runs = surfaces(wgam, rgam, ctx, grid)
    thin = density_mask(df, grid, cfg)
    zsup = zone_support(df, cfg)
    supported = {(z.length_zone, z.line_zone) for z in zsup.itertuples() if z.supported}

    li, xi = _grid_zone_indices(grid, cfg)
    LI = np.broadcast_to(li[:, None], p.shape)
    XI = np.broadcast_to(xi[None, :], p.shape)
    sup_mat = np.zeros((len(LENGTH_LABELS), len(LINE_LABELS)), bool)
    for cl, cn in supported:
        sup_mat[LENGTH_LABELS.index(cl), LINE_LABELS.index(cn)] = True
    recommendable = (~thin) & sup_mat[LI, XI]

    out = {"len_axis": len_axis, "line_axis": line_axis, "p_wkt": p, "e_runs": e_runs,
           "recommendable": recommendable}
    if not recommendable.any():                                 # REFUSE
        out.update(refused=True, reason="insufficient data support",
                   zone_tradeoff=pd.DataFrame(), aggressive=None, economical=None)
        return out

    zlut = {(z.length_zone, z.line_zone): z for z in zsup.itertuples()}
    rows = []
    for cl, cn in supported:
        m = recommendable & (LI == LENGTH_LABELS.index(cl)) & (XI == LINE_LABELS.index(cn))
        if not m.any():
            continue
        z = zlut[(cl, cn)]
        rows.append({"length_zone": cl, "line_zone": cn,
                     "p_wkt": float(np.mean(p[m])), "e_runs": float(np.mean(e_runs[m])),
                     "obs_rate": z.obs_rate, "obs_lo": z.obs_lo, "obs_hi": z.obs_hi,
                     "n": z.n, "n_wkt": z.n_wkt})
    tradeoff = pd.DataFrame(rows)
    tradeoff["on_frontier"] = _pareto_frontier(tradeoff)
    tradeoff = tradeoff.sort_values("p_wkt", ascending=False).reset_index(drop=True)
    front = tradeoff[tradeoff["on_frontier"]]
    out.update(refused=False, reason=None, zone_tradeoff=tradeoff,
               aggressive=front.sort_values("p_wkt", ascending=False).iloc[0].to_dict(),
               economical=front.sort_values("e_runs", ascending=True).iloc[0].to_dict())
    return out


# --------------------------------------------------------------- main ---------
def main() -> None:
    """`make prescribe` — write the per-stratum zone trade-off + frontier table."""
    import joblib
    from .features_seq import build_features_seq
    set_global_seed()
    ad, td = get_path("artifacts_dir"), get_path("tables_dir")
    grid = make_grid()
    for key in MODELED:
        wpath = ad / f"final_{PRESCRIBE_MODEL}_seq_{key}.pkl"
        if not wpath.exists():
            print(f"[skip] {key}: model artifacts missing (run `make model-seq`)")
            continue
        wgam = joblib.load(wpath)
        rgam = joblib.load(ad / f"final_runs_seq_{key}.pkl")
        df = build_features_seq(key)
        df["hand"] = np.where(df["rh_code"] == 1, "RH", "LH")

        rows, refused = [], 0
        for keys, g in df.groupby(STRATA, observed=True):
            if len(g) < CONFIG["prescribe"]["support"]["min_zone_deliveries"]:
                continue
            ctx = reference_context(df, subset=df.index.isin(g.index))
            rec = recommend(df, wgam, rgam, ctx, grid)
            base = dict(zip(STRATA, keys))
            if rec["refused"]:
                refused += 1
                rows.append({**base, "length_zone": "REFUSED", "line_zone": rec["reason"]})
                continue
            agg = (rec["aggressive"]["length_zone"], rec["aggressive"]["line_zone"])
            eco = (rec["economical"]["length_zone"], rec["economical"]["line_zone"])
            for t in rec["zone_tradeoff"].itertuples():
                end = "aggressive" if (t.length_zone, t.line_zone) == agg else \
                      "economical" if (t.length_zone, t.line_zone) == eco else ""
                rows.append({**base, "length_zone": t.length_zone, "line_zone": t.line_zone,
                             "p_wkt": round(t.p_wkt, 4), "e_runs": round(t.e_runs, 3),
                             "obs_rate": round(t.obs_rate, 4), "n": t.n, "n_wkt": t.n_wkt,
                             "on_frontier": t.on_frontier, "end": end})
        pd.DataFrame(rows).to_csv(td / f"recommendations_seq_{key}.csv", index=False)
        n_front = sum(1 for r in rows if r.get("on_frontier"))
        print(f"[prescribe] {key}: {len(rows)} zone-rows across strata, {n_front} on-frontier, "
              f"{refused} strata refused -> recommendations_seq_{key}.csv")


if __name__ == "__main__":
    main()
