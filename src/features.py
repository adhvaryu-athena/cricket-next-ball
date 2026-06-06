"""Phase 2 — feature engineering.

Two layers:
  * situational (no-leakage) match state, built with shift(1)-before-cumsum over
    the FULL delivery sequence per innings, so every feature at ball t sees only
    state up to t-1. Computed before filtering to the modeling pool so that runs
    from wides/no-balls and all dismissals are counted correctly.
  * geometry: reflect left-handers into a batter-relative frame (off = +line_off),
    plus length/line zones and the "good length, outside off" hotspot flag.

`build_features(key)` returns the modeling pool with the target `y`
(bowler-attributable by config) and all model inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CONFIG
from .ingest import load_clean, modeling_pool, wicket_target

FORMAT_BALLS = {"T20": 120, "ODI": 300}
RATE_CAP = float(CONFIG["cleaning"].get("rate_cap_rpo", 36.0))   # runs-per-over cap

# Model input groups (column order matters for the pyGAM term indices in models.py).
CONT_FEATURES = ["pitch_y", "line_off", "ball_speed",
                 "balls_left_frac", "run_rate", "required_run_rate", "wickets_in_hand"]
CAT_FEATURES = ["pace_spin_code", "phase_code", "rh_code", "is_second_innings"]
TE_COLS = ("pitch_y", "line_off")     # the 2D location smooth


def add_situational(df: pd.DataFrame) -> pd.DataFrame:
    """No-leakage match-state features (state strictly before the current ball)."""
    df = df.copy()
    g = df.groupby(["match_id", "innings"], sort=False)
    # cumulative-before-t = shift(1) then cumsum, within innings
    df["balls_bowled"] = g["legal"].transform(lambda s: s.shift(1, fill_value=False).astype(int).cumsum())
    df["runs_so_far"] = g["runs"].transform(lambda s: s.shift(1, fill_value=0).cumsum())
    df["wkts_so_far"] = g["is_wicket"].transform(lambda s: s.shift(1, fill_value=False).astype(int).cumsum())

    total = df["format"].map(FORMAT_BALLS).astype(float)
    df["balls_left"] = (total - df["balls_bowled"]).clip(lower=0)
    df["balls_left_frac"] = df["balls_left"] / total
    df["wickets_in_hand"] = (10 - df["wkts_so_far"]).clip(lower=0)
    df["run_rate"] = np.clip(
        np.where(df["balls_bowled"] > 0, df["runs_so_far"] / df["balls_bowled"] * 6.0, 0.0),
        0.0, RATE_CAP)
    df["is_second_innings"] = (df["innings"] == 2).astype(int)

    # chase target = first-innings total + 1 (no DLS; a documented simplification)
    inn1_total = df[df["innings"] == 1].groupby("match_id")["runs"].sum()
    df["target"] = df["match_id"].map(inn1_total + 1)
    runs_needed = df["target"] - df["runs_so_far"]
    rrr = np.where((df["is_second_innings"] == 1) & (df["balls_left"] > 0),
                   runs_needed / df["balls_left"] * 6.0, 0.0)
    df["required_run_rate"] = pd.Series(rrr, index=df.index).clip(lower=0, upper=RATE_CAP).fillna(0.0)
    return df


def add_geometry(df: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    """Reflect left-handers (off = +line_off) and assign length/line zones."""
    df = df.copy()
    z = cfg["zones"]
    rh = df["right_handed_bat"].astype(bool)
    df["line_off"] = np.where(rh, -df["pitch_x"], df["pitch_x"]) if z["mirror_left_handers"] \
        else df["pitch_x"]

    df["length_zone"] = pd.cut(df["pitch_y"], [-np.inf, *z["length_edges_m"], np.inf],
                               labels=["yorker_full", "full", "good", "back_of_length", "short"])
    df["line_zone"] = pd.cut(df["line_off"], [-np.inf, *z["line_off_edges_m"], np.inf],
                             labels=["leg", "stumps", "outside_off", "wide_off"])
    hl, hlo = z["hotspot_length_m"], z["hotspot_line_off_m"]
    df["in_hotspot"] = df["pitch_y"].between(*hl) & df["line_off"].between(*hlo)
    return df


def add_encodings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pace_spin_code"] = (df["pace_spin"] == "spin").astype(int)     # 0 pace, 1 spin
    df["phase_code"] = df["phase"].map({"powerplay": 0, "middle": 1, "death": 2}).astype(int)
    df["rh_code"] = df["right_handed_bat"].astype(int)
    return df


def build_features(dataset_key: str, cfg: dict = CONFIG) -> pd.DataFrame:
    """Clean -> situational (full sequence) -> filter to pool -> geometry/encodings -> y."""
    clean = load_clean(dataset_key, cfg)
    clean = add_situational(clean)
    pool = modeling_pool(clean, cfg)
    pool = add_geometry(pool, cfg)
    pool = add_encodings(pool)
    pool["y"] = wicket_target(pool, cfg).astype(int)
    return pool.reset_index(drop=True)


def feature_matrix(df: pd.DataFrame):
    """Return (X ndarray in CONT+CAT order, y, groups) for modeling."""
    cols = CONT_FEATURES + CAT_FEATURES
    X = df[cols].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=int)
    groups = df["match_id"].to_numpy()
    return X, y, groups, cols


def main() -> None:
    """`make features` — build and summarize the modeling pool per dataset."""
    from .config import set_global_seed
    set_global_seed()
    modeled = [k for k, v in CONFIG["datasets"].items()
               if v["role"] in ("primary", "robustness_format")]
    for key in modeled:
        df = build_features(key)
        print(f"[features] {key}: pool={len(df):,} pos={int(df['y'].sum())} "
              f"feat_cols={len(CONT_FEATURES + CAT_FEATURES)}")


if __name__ == "__main__":
    main()
