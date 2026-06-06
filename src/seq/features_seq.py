"""Recency-augmented feature assembly for the extension.

Composes the EXISTING pipeline stages (so ingest/situational/geometry/encoding
are reused verbatim) and splices the recency layer in at the right point:

    load_clean -> add_situational -> add_recency      # all on the FULL sequence
               -> modeling_pool                       # then filter (pool unchanged)
               -> add_geometry -> add_encodings -> impute -> y, runs target

Crucially this does NOT mutate ``src.features.CONT_FEATURES`` / ``CAT_FEATURES``
(whose order is load-bearing for ``src.models.make_terms``). Instead it defines a
SEPARATE feature spec, ``SEQ_CONT`` / ``SEQ_CAT`` = base columns first, recency
columns appended, with explicit term-index groups for the recency-aware GAM in
``models_seq.py``. Because recency only appends columns (never changes pooling),
the seq pool is row-identical to the paper pool, so M3-vs-M4 is a clean nested
comparison on the same rows and folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import CONFIG, set_global_seed
from ..features import (CAT_FEATURES, CONT_FEATURES, add_encodings,
                        add_geometry, add_situational)
from ..ingest import load_clean, modeling_pool, wicket_target
from .recency import LOC_MISSING_COL, add_recency, recency_columns

# --- feature spec (base first, recency appended) --------------------------- #
_REC_ALL = recency_columns()
REC_CAT = [c for c in _REC_ALL if c == LOC_MISSING_COL]          # 0/1 -> factor term
REC_CONT = [c for c in _REC_ALL if c != LOC_MISSING_COL]         # everything else -> spline
SEQ_CONT = list(CONT_FEATURES) + REC_CONT
SEQ_CAT = list(CAT_FEATURES) + REC_CAT

# Location means/sd are undefined when the window had no tracked ball; impute
# with a pool-constant median and let LOC_MISSING_COL flag it to the model.
_IMPUTE_COLS = ["rec_len_mean", "rec_line_off_mean", "rec_len_std", "rec_line_off_std"]

# --- term-index groups for pyGAM (positions in SEQ_CONT + SEQ_CAT) --------- #
_N_BASE_CONT = len(CONT_FEATURES)
IDX_LOC = (0, 1)                                                  # te(pitch_y, line_off)
IDX_CTX_CONT = list(range(2, _N_BASE_CONT))                       # ball_speed..wickets_in_hand
IDX_REC_CONT = list(range(_N_BASE_CONT, len(SEQ_CONT)))           # recency continuous
IDX_BASE_CAT = list(range(len(SEQ_CONT), len(SEQ_CONT) + len(CAT_FEATURES)))
IDX_REC_CAT = list(range(len(SEQ_CONT) + len(CAT_FEATURES), len(SEQ_CONT) + len(SEQ_CAT)))
PHASE_IDX = IDX_BASE_CAT[CAT_FEATURES.index("phase_code")]   # for the location x phase tensor

# The wicket model the prescriptive tool uses (location x phase interaction so the
# recommended zone can vary by phase). M3/M4 remain for the recency comparison.
PRESCRIBE_MODEL = "M5_phaseloc"


def _impute_recency(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in _IMPUTE_COLS:
        if c in df.columns and df[c].isna().any():
            df[c] = df[c].fillna(float(df[c].median()))
    return df


def build_features_seq(dataset_key: str, cfg: dict = CONFIG) -> pd.DataFrame:
    """Clean -> situational -> recency (full seq) -> pool -> geometry/encodings ->
    impute -> targets. Returns the modelling pool with recency columns, the wicket
    target ``y`` and the runs-conceded target ``runs_off_ball`` (for the reward)."""
    clean = load_clean(dataset_key, cfg)
    clean = add_situational(clean)
    clean = add_recency(clean, cfg=cfg)               # appends recency, pre-pool
    pool = modeling_pool(clean, cfg)                  # pool == paper pool (rows unchanged)
    pool = add_geometry(pool, cfg)
    pool = add_encodings(pool)
    pool = _impute_recency(pool)
    pool["y"] = wicket_target(pool, cfg).astype(int)
    # runs conceded on the (legal) delivery — target for the E[runs] reward model
    pool["runs_off_ball"] = pool["runs"].astype(float)
    return pool.reset_index(drop=True)


def feature_matrix_seq(df: pd.DataFrame):
    """Return (X in SEQ_CONT+SEQ_CAT order, y, groups, cols) for the GAM."""
    cols = SEQ_CONT + SEQ_CAT
    X = df[cols].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=int)
    groups = df["match_id"].to_numpy()
    return X, y, groups, cols


def main() -> None:
    """`make features-seq` — build and summarize the recency-augmented pool."""
    set_global_seed()
    modeled = [k for k, v in CONFIG["datasets"].items()
               if v["role"] in ("primary", "robustness_format")]
    for key in modeled:
        df = build_features_seq(key)
        X, y, groups, cols = feature_matrix_seq(df)
        nan_cols = [c for c in cols if df[c].isna().any()]
        assert not nan_cols, f"NaN remains in feature columns: {nan_cols}"
        print(f"[features-seq] {key}: pool={len(df):,} pos={int(y.sum())} "
              f"base=({len(CONT_FEATURES)}+{len(CAT_FEATURES)}) "
              f"recency=({len(REC_CONT)}+{len(REC_CAT)}) total_feat={X.shape[1]} "
              f"loc_missing={int(df[LOC_MISSING_COL].sum()) if LOC_MISSING_COL in df else 0}")


if __name__ == "__main__":
    main()
