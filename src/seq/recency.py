"""Recent-balls ("previous-context") feature layer for the prescriptive extension.

This is the NEW contribution on top of ``src.features.add_situational``: it
encodes the ball-by-ball history *leading into* the current delivery. Like the
situational state, every feature at ball ``t`` is built to use ONLY balls
strictly before ``t`` (the no-leakage discipline), and is computed on the FULL
clean delivery sequence BEFORE the modelling-pool filter, so the window/aggregates
count wides, no-balls and untracked balls correctly.

Four families (all toggleable via ``config.yaml: sequence.families``):

* **outcomes**  — over the last ``W`` *legal* balls: runs, dots, boundaries,
  wickets. Illegal balls (wides/no-balls) do not consume a window slot.
* **locations** — over the last ``W`` legal balls, aggregated across the *tracked*
  subset: mean & sd of length (``pitch_y``) and mirrored line (``line_off``),
  plus how many of the window were tracked. ``line_off`` is mirrored per the
  batter on each ball exactly like ``add_geometry`` (off = positive).
* **matchup**  — cumulative bowler-vs-batter history this innings (balls, runs,
  dot-rate), grouped by ``sequence.matchup_group``. A DIFFERENT grouping from the
  innings-level state, so it gets its own brute-force leakage test.
* **momentum** — dot/boundary streaks immediately before ``t``, legal balls since
  the last wicket, previous-over runs and the over-to-over run delta.

The window length and which families/aggregates are active are config-driven.
Correctness is guaranteed by ``tests/test_no_leakage_recency.py``, which recomputes
every column by brute force from the strictly-earlier balls and asserts equality.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import CONFIG

WINDOW = int(CONFIG["sequence"]["window_legal_balls"])
FAMILIES = CONFIG["sequence"]["families"]
PREV_OVER = bool(CONFIG["sequence"].get("prev_over_aggregates", True))
MATCHUP_GROUP = list(CONFIG["sequence"]["matchup_group"])

# Column groups, exposed so features_seq.py can assemble the model matrix.
OUTCOME_COLS = ["rec_runs", "rec_dots", "rec_fours_plus", "rec_wkts"]
LOCATION_COLS = ["rec_len_mean", "rec_line_off_mean", "rec_len_std",
                 "rec_line_off_std", "rec_tracked_n"]
MATCHUP_COLS = ["mu_balls", "mu_runs", "mu_dot_rate"]
MOMENTUM_COLS = ["mom_dot_streak", "mom_four_streak", "mom_balls_since_wkt"]
PREV_OVER_COLS = ["mom_prev_over_runs", "mom_over_delta"]
# Location means can be undefined (no tracked ball in the window); features_seq
# imputes them and adds a missingness flag. This column is informative on its own.
LOC_MISSING_COL = "rec_loc_missing"


def recency_columns(cfg: dict = CONFIG) -> list[str]:
    """The recency feature columns that are active under the current config."""
    fam = cfg["sequence"]["families"]
    cols: list[str] = []
    if fam.get("outcomes"):
        cols += OUTCOME_COLS
    if fam.get("locations"):
        cols += LOCATION_COLS + [LOC_MISSING_COL]
    if fam.get("matchup"):
        cols += MATCHUP_COLS
    if fam.get("momentum"):
        cols += MOMENTUM_COLS
        if cfg["sequence"].get("prev_over_aggregates", True):
            cols += PREV_OVER_COLS
    return cols


# --------------------------------------------------------------------------- #
# Per-innings helpers (operate on numpy arrays in delivery order).            #
# --------------------------------------------------------------------------- #
def _trailing_streak(cond_legal: np.ndarray) -> np.ndarray:
    """S[m] = length of the consecutive-True run of ``cond_legal`` ending at the
    m-th legal ball; S[0] = 0. Used for dot / boundary streaks 'before t'."""
    n = len(cond_legal)
    S = np.zeros(n + 1)
    for k in range(1, n + 1):
        S[k] = S[k - 1] + 1 if cond_legal[k - 1] else 0.0
    return S


def _balls_since_wicket(wk_legal: np.ndarray) -> np.ndarray:
    """D[m] = legal balls since the last wicket, considering the first m legal
    balls (D[0]=0; resets to 0 on a wicket; counts up otherwise)."""
    n = len(wk_legal)
    D = np.zeros(n + 1)
    for k in range(1, n + 1):
        D[k] = 0.0 if wk_legal[k - 1] else D[k - 1] + 1.0
    return D


def _innings_recency(g: pd.DataFrame, window: int) -> pd.DataFrame:
    """Compute innings-level recency features for one (match, innings) group.

    Rows are assumed to be in delivery order (as loaded from the raw feed); the
    situational layer relies on the same assumption.
    """
    legal = g["legal"].to_numpy(dtype=bool)
    runs = g["runs"].to_numpy(dtype=float)
    iswkt = g["is_wicket"].to_numpy(dtype=bool)
    n = len(g)

    # legal balls STRICTLY before each row (== add_situational's balls_bowled)
    b = (np.cumsum(legal) - legal.astype(int)).astype(int)

    def _window_sum(vals_full: np.ndarray) -> np.ndarray:
        """Sum of ``vals_full`` over the last ``window`` legal balls before each
        row. ``vals_full`` is aligned to all rows; only legal rows contribute."""
        prefix = np.concatenate([[0.0], np.cumsum(vals_full[legal])])  # P[m]
        lo = np.maximum(0, b - window)
        return prefix[b] - prefix[lo]

    out: dict[str, np.ndarray] = {}

    # ---- outcomes (last `window` legal balls) ----
    if FAMILIES.get("outcomes"):
        out["rec_runs"] = _window_sum(np.where(legal, runs, 0.0))
        out["rec_dots"] = _window_sum((legal & (runs == 0)).astype(float))
        out["rec_fours_plus"] = _window_sum((legal & (runs >= 4)).astype(float))
        out["rec_wkts"] = _window_sum((legal & iswkt).astype(float))

    # ---- locations (last `window` legal balls, tracked subset) ----
    if FAMILIES.get("locations"):
        px = g["pitch_x"].to_numpy(dtype=float)
        py = g["pitch_y"].to_numpy(dtype=float)
        tracked = g["tracked"].to_numpy(dtype=bool)
        rh = (g["right_handed_bat"] == True).fillna(False).to_numpy(dtype=bool)  # noqa: E712
        hand_ok = g["right_handed_bat"].notna().to_numpy()
        # mirror per ball's own batter (off = positive), exactly like add_geometry
        line_off = np.where(rh, -px, px)
        loc_ok = legal & tracked & hand_ok & ~np.isnan(px)

        cnt = _window_sum(loc_ok.astype(float))
        s_py = _window_sum(np.where(loc_ok, py, 0.0))
        s_lo = _window_sum(np.where(loc_ok, line_off, 0.0))
        s_py2 = _window_sum(np.where(loc_ok, np.where(loc_ok, py, 0.0) ** 2, 0.0))
        s_lo2 = _window_sum(np.where(loc_ok, np.where(loc_ok, line_off, 0.0) ** 2, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_py = np.where(cnt > 0, s_py / cnt, np.nan)
            mean_lo = np.where(cnt > 0, s_lo / cnt, np.nan)
            var_py = np.where(cnt >= 2, s_py2 / cnt - (s_py / cnt) ** 2, np.nan)
            var_lo = np.where(cnt >= 2, s_lo2 / cnt - (s_lo / cnt) ** 2, np.nan)
        out["rec_len_mean"] = mean_py
        out["rec_line_off_mean"] = mean_lo
        out["rec_len_std"] = np.sqrt(np.clip(var_py, 0.0, None))
        out["rec_line_off_std"] = np.sqrt(np.clip(var_lo, 0.0, None))
        out["rec_tracked_n"] = cnt
        out[LOC_MISSING_COL] = (cnt == 0).astype(float)

    # ---- momentum / streaks ----
    if FAMILIES.get("momentum"):
        dot_legal = (runs[legal] == 0)
        four_legal = (runs[legal] >= 4)
        out["mom_dot_streak"] = _trailing_streak(dot_legal)[b]
        out["mom_four_streak"] = _trailing_streak(four_legal)[b]
        out["mom_balls_since_wkt"] = _balls_since_wicket(iswkt[legal])[b]

        if PREV_OVER:
            over = g["over"].to_numpy()
            ov_runs = pd.Series(runs).groupby(pd.Series(over)).sum()
            prev1 = pd.Series(over - 1).map(ov_runs).fillna(0.0).to_numpy()
            prev2 = pd.Series(over - 2).map(ov_runs).fillna(0.0).to_numpy()
            out["mom_prev_over_runs"] = prev1
            out["mom_over_delta"] = prev1 - prev2

    return pd.DataFrame(out, index=g.index)


# --------------------------------------------------------------------------- #
# Matchup (cumulative, grouped by sequence.matchup_group) — vectorised.       #
# --------------------------------------------------------------------------- #
def _add_matchup(df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative bowler-vs-batter history (strictly before t) via shift(1)->cumsum,
    grouped by [match, innings, batter, bowler] — the same discipline as
    add_situational but on a different grouping."""
    g = df.groupby(MATCHUP_GROUP, sort=False)
    balls = g["legal"].transform(lambda s: s.shift(1, fill_value=False).astype(int).cumsum())
    runs = g["runs"].transform(lambda s: s.shift(1, fill_value=0).cumsum())
    dot_flag = (df["legal"] & (df["runs"] == 0)).astype(int)
    dots = dot_flag.groupby([df[c] for c in MATCHUP_GROUP], sort=False) \
                   .transform(lambda s: s.shift(1, fill_value=0).cumsum())
    with np.errstate(invalid="ignore", divide="ignore"):
        dot_rate = np.where(balls > 0, dots / balls, 0.0)
    out = pd.DataFrame(index=df.index)
    out["mu_balls"] = balls.astype(float)
    out["mu_runs"] = runs.astype(float)
    out["mu_dot_rate"] = dot_rate
    return out


# --------------------------------------------------------------------------- #
# Public entry point.                                                         #
# --------------------------------------------------------------------------- #
def add_recency(df: pd.DataFrame, window: int = WINDOW, cfg: dict = CONFIG) -> pd.DataFrame:
    """Append the active recency families to ``df`` (the full clean+situational
    frame, in delivery order, BEFORE pool filtering). No-leakage by construction;
    asserted by tests/test_no_leakage_recency.py."""
    df = df.copy()
    pieces = []

    if FAMILIES.get("outcomes") or FAMILIES.get("locations") or FAMILIES.get("momentum"):
        # Explicit group loop (not groupby.apply) to stay robust across the
        # pandas 3.0 include_groups change and to keep index alignment obvious.
        parts = [_innings_recency(g, window)
                 for _, g in df.groupby(["match_id", "innings"], sort=False)]
        pieces.append(pd.concat(parts).reindex(df.index))

    if FAMILIES.get("matchup"):
        pieces.append(_add_matchup(df))

    if pieces:
        df = pd.concat([df, *pieces], axis=1)
    return df


def main() -> None:
    """Sanity check: build recency features for the primary dataset and report."""
    from ..config import set_global_seed
    from ..features import add_situational
    from ..ingest import load_clean
    set_global_seed()
    clean = add_situational(load_clean("mens_ipl"))
    out = add_recency(clean)
    cols = recency_columns()
    print(f"[recency] mens_ipl rows={len(out):,}  recency_cols={len(cols)}")
    print(out[cols].describe().T[["mean", "std", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
