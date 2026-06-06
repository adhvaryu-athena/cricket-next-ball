"""The prescriptive "where should the bowler pitch?" tool.

Given a live context (match state + recent ball-by-ball history), it produces a
reward surface over pitch location and recommends where to bowl — but ONLY within
data-supported regions, with per-zone uncertainty, and it REFUSES to advise where
data is thin. This directly addresses the project's known failure mode (a fake
"hotspot" estimated from 16 balls / 0 wickets): recommendations are doubly gated
by (1) a kernel-density mask over real deliveries (same recipe as figures.py) and
(2) a coarse-zone support floor (min deliveries + min wickets).

reward(location | context) = P(wicket | location, context, recency)
                             - lambda * E[runs | location, context, recency]

with P from the wicket GAM (M4_full by default) and E[runs] from the runs GAM,
both refit on all data by models_seq. The recommendation is the argmax reward over
supported cells; we also return a ranked top-k of supported coarse zones, each with
its OBSERVED wicket rate (Wilson 95% CI) and delivery count so a coach sees
confidence, not just a point estimate.

This is decision-support on observational data, not a causal guarantee — see
evaluate_seq.policy_backtest for the honest (associational) validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from ..config import CONFIG, get_path, set_global_seed
from ..evaluation import wilson
from .evaluate_seq import LENGTH_LABELS, LINE_LABELS, STRATA, assign_zones
from .features_seq import SEQ_CAT, SEQ_CONT, IDX_LOC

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
    placeholders — recommend()/reward_surface() overwrite them with the grid."""
    d = df if subset is None else df.loc[subset]
    ref = [float(d[c].median()) for c in SEQ_CONT]
    ref += [float(d[c].mode().iloc[0]) for c in SEQ_CAT]
    return np.asarray(ref, dtype=float)


# ----------------------------------------------------- surfaces & support -----
def reward_surface(wgam, rgam, ctx: np.ndarray, grid, lam: float):
    """Return (p_wkt, e_runs, reward) grids of shape (len(len_axis), len(line_axis))."""
    len_axis, line_axis = grid
    YY, XX = np.meshgrid(len_axis, line_axis, indexing="ij")     # rows=length, cols=line
    G = np.tile(ctx, (YY.size, 1))
    G[:, IDX_LOC[0]] = YY.ravel()                                # pitch_y (length)
    G[:, IDX_LOC[1]] = XX.ravel()                                # line_off (mirrored)
    p = np.clip(np.asarray(wgam.predict_proba(G), float), 1e-6, 1 - 1e-6)
    r = np.clip(np.asarray(rgam.predict(G), float), 0.0, None)   # expected runs >= 0
    p, r = p.reshape(YY.shape), r.reshape(YY.shape)
    return p, r, p - lam * r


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
    """Map each grid cell to its coarse (length_zone, line_zone) label indices."""
    len_axis, line_axis = grid
    z = cfg["zones"]
    li = np.digitize(len_axis, z["length_edges_m"])             # 0..len(LENGTH_LABELS)-1
    xi = np.digitize(line_axis, z["line_off_edges_m"])          # 0..len(LINE_LABELS)-1
    return li, xi


# --------------------------------------------------------- recommend ----------
def recommend(df, wgam, rgam, ctx, grid=None, lam: float | None = None,
              top_k: int | None = None, cfg: dict = CONFIG) -> dict:
    """Recommend where to bowl for one context. Doubly support-gated; refuses when
    no zone clears the support floor. Returns surfaces (masked), the recommended
    point+zone, and a ranked top-k of supported zones with observed-rate intervals."""
    grid = make_grid(cfg) if grid is None else grid
    lam = cfg["prescribe"]["reward_runs_weight"] if lam is None else lam
    top_k = cfg["prescribe"]["top_k"] if top_k is None else top_k
    len_axis, line_axis = grid

    p, r, reward = reward_surface(wgam, rgam, ctx, grid, lam)
    thin = density_mask(df, grid, cfg)                          # density gate
    zsup = zone_support(df, cfg)
    supported_zones = {(z.length_zone, z.line_zone) for z in zsup.itertuples() if z.supported}

    # coarse-zone gate: a grid cell is recommendable only if its zone is supported
    li, xi = _grid_zone_indices(grid, cfg)
    zone_ok = np.zeros_like(reward, dtype=bool)
    for i, a in enumerate(li):
        for j, b in enumerate(xi):
            zone_ok[i, j] = (LENGTH_LABELS[a], LINE_LABELS[b]) in supported_zones
    recommendable = (~thin) & zone_ok

    masked_reward = np.where(recommendable, reward, np.nan)
    out = {"len_axis": len_axis, "line_axis": line_axis,
           "p_wkt": p, "e_runs": r, "reward": reward,
           "recommendable": recommendable, "lam": lam}

    if not recommendable.any():                                 # REFUSE
        out.update(recommended=None, reason="insufficient data support", top_zones=pd.DataFrame())
        return out

    fi, fj = np.unravel_index(np.nanargmax(masked_reward), masked_reward.shape)
    out["recommended"] = {
        "length_m": float(len_axis[fi]), "line_off_m": float(line_axis[fj]),
        "length_zone": LENGTH_LABELS[li[fi]], "line_zone": LINE_LABELS[xi[fj]],
        "p_wkt": float(p[fi, fj]), "e_runs": float(r[fi, fj]), "reward": float(reward[fi, fj])}

    # rank supported coarse zones by mean (recommendable) reward, attach observed CI
    recs = []
    for z in zsup[zsup["supported"]].itertuples():
        cells = np.array([[recommendable[i, j] and LENGTH_LABELS[li[i]] == z.length_zone
                           and LINE_LABELS[xi[j]] == z.line_zone
                           for j in range(len(line_axis))] for i in range(len(len_axis))])
        if cells.any():
            recs.append({"length_zone": z.length_zone, "line_zone": z.line_zone,
                         "mean_reward": float(np.nanmean(np.where(cells, reward, np.nan))),
                         "n": z.n, "n_wkt": z.n_wkt, "obs_rate": z.obs_rate,
                         "obs_lo": z.obs_lo, "obs_hi": z.obs_hi, "mean_runs": z.mean_runs})
    out["top_zones"] = (pd.DataFrame(recs).sort_values("mean_reward", ascending=False)
                        .head(top_k).reset_index(drop=True))
    return out


# --------------------------------------------------------------- main ---------
def main() -> None:
    """`make prescribe` — write recommendation tables per context stratum."""
    import joblib
    from .features_seq import build_features_seq
    set_global_seed()
    ad, td = get_path("artifacts_dir"), get_path("tables_dir")
    grid = make_grid()
    for key in MODELED:
        wpath = ad / f"final_M4_full_seq_{key}.pkl"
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
            if rec["recommended"] is None:
                refused += 1
                rows.append({**base, "recommended": "REFUSED (thin support)"})
                continue
            r = rec["recommended"]
            tz = rec["top_zones"]
            rows.append({**base,
                         "rec_length_zone": r["length_zone"], "rec_line_zone": r["line_zone"],
                         "rec_length_m": round(r["length_m"], 2), "rec_line_off_m": round(r["line_off_m"], 2),
                         "p_wkt": round(r["p_wkt"], 4), "e_runs": round(r["e_runs"], 3),
                         "reward": round(r["reward"], 4),
                         "top_zones": "; ".join(f"{t.length_zone}/{t.line_zone}"
                                                f"(obs={t.obs_rate:.3f},n={t.n})"
                                                for t in tz.itertuples())})
        pd.DataFrame(rows).to_csv(td / f"recommendations_seq_{key}.csv", index=False)
        print(f"[prescribe] {key}: {len(rows)} strata, {refused} refused -> "
              f"recommendations_seq_{key}.csv")


if __name__ == "__main__":
    main()
