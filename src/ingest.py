"""Load and standardize the raw Hawkeye CSVs into one clean per-delivery frame.

The raw schema is camelCase and has several traps that the Phase-1 audit
uncovered; this module is the single place they are handled:

* ``dismissalDetails`` is the wicket field (95% missing). It contains run-outs
  and other non-bowler dismissals that are NOT caused by the delivery's line and
  length, so we classify the dismissal type and expose both ``is_wicket`` (any
  dismissal) and ``is_bowler_wicket`` (delivery-attributable only).
* ``ballSpeed`` encodes missing speed as a sentinel (-1 / implausibly small);
  values below ``cleaning.speed_floor_mps`` become NaN.
* ``pitchX/pitchY`` contain out-of-range garbage (e.g. 242 m) alongside the real
  +-1 m / 0-13 m values, and in some files load as strings; we coerce to numeric
  and null out anything outside the plausibility box -> ``tracked``.
* ``fieldX/fieldY`` are post-outcome (where the ball ended up) and are NEVER
  loaded as features (leakage).
* ``delivery`` is ``innings.over.ball``; super-overs (innings > 2) are flagged.

Nothing is dropped here; rows are *flagged* (``legal``, ``tracked``,
``ball_speed_missing``, ``innings``) so the audit can count them. Filtering to a
modeling pool happens downstream.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CONFIG, raw_csv_path

# Dismissal types credited to the bowler / caused by the delivery itself.
BOWLER_WICKETS = {"bowled", "lbw", "caught", "stumped", "caught_and_bowled", "hit_wicket"}

# Columns that must never become predictors (post-outcome).
LEAKAGE_COLS = ["fieldX", "fieldY"]


def classify_dismissal(value) -> str | None:
    """Map a free-text dismissalDetails string to a coarse type.

    Robust to the inconsistent forms seen across files ("c X b Y" vs
    "caught b Y", the "reitred"/"runout" typos, stray names, etc.).
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    t = str(value).strip().lower()
    if not t:
        return None
    # non-bowler / not-location-attributable first
    if "run out" in t or "runout" in t or "run-out" in t:
        return "run_out"
    if "retired" in t or "reitred" in t:
        return "retired"
    if "absent" in t:
        return "absent"
    if "obstruct" in t:
        return "obstructing"
    if "timed out" in t:
        return "timed_out"
    if "handled" in t:
        return "handled_ball"
    # bowler-credited
    if "hit wicket" in t:
        return "hit_wicket"
    if t.startswith("lbw"):
        return "lbw"
    if t.startswith("st ") or t.startswith("stumped"):
        return "stumped"
    if ("c and b" in t) or ("c & b" in t) or ("c&b" in t) \
            or ("caught and bowled" in t) or ("caught & bowled" in t):
        return "caught_and_bowled"
    if t.startswith("c ") or t.startswith("caught"):
        return "caught"
    if t.startswith("b ") or t.startswith("bowled"):
        return "bowled"
    return "other"


def _assign_phase(over: pd.Series, phase_cfg: dict) -> pd.Series:
    out = pd.Series(pd.NA, index=over.index, dtype="string")
    for name in ("powerplay", "middle", "death"):
        lo, hi = phase_cfg[name]
        out = out.mask(over.between(lo, hi), name)
    return out


def load_raw(dataset_key: str) -> pd.DataFrame:
    """Read the raw CSV, coercing every should-be-numeric column to numeric.

    Several columns load as strings in the ODI files (e.g. ``runs`` and
    ``pitchX``) because of stray non-numeric tokens; coercion with
    ``errors='coerce'`` turns those into NaN so downstream arithmetic is safe.
    """
    df = pd.read_csv(raw_csv_path(dataset_key), low_memory=False)
    numeric_cols = ("ball", "runs", "batterRuns", "bowlerRuns", "ballSpeed",
                    "pitchX", "pitchY", "stumpsX", "stumpsY", "fieldX", "fieldY")
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def standardize(raw: pd.DataFrame, fmt: str, cfg: dict = CONFIG) -> pd.DataFrame:
    """Return a clean per-delivery frame with canonical names + analysis flags."""
    clean_cfg = cfg["cleaning"]
    parts = raw["delivery"].astype(str).str.split(".", expand=True)
    over = pd.to_numeric(parts[1], errors="coerce").astype("Int64")

    df = pd.DataFrame(index=raw.index)
    df["match_id"] = raw["matchId"]
    df["innings"] = pd.to_numeric(parts[0], errors="coerce").astype("Int64")
    df["over"] = over
    df["ball_in_over"] = pd.to_numeric(raw["ball"], errors="coerce").astype("Int64")
    df["delivery"] = raw["delivery"]

    # players / handedness / bowler type
    df["batter_id"] = raw["batterId"]
    df["right_handed_bat"] = raw["rightHandedBat"].astype("boolean")
    df["bowler_id"] = raw["bowlerId"]
    df["right_arm_bowl"] = raw["rightArmedBowl"].astype("boolean")
    df["bowling_style"] = raw["bowlingStyle"].astype("string")
    df["pace_spin"] = df["bowling_style"].map(cfg["pace_spin_map"]).astype("string")

    # ball speed: sentinel -> NaN
    floor = clean_cfg["speed_floor_mps"]
    df["ball_speed"] = raw["ballSpeed"].where(raw["ballSpeed"] >= floor)
    df["ball_speed_missing"] = df["ball_speed"].isna()

    # location: coerce + plausibility box -> NaN; tracked := usable location
    xb, yb = clean_cfg["pitch_x_box_m"], clean_cfg["pitch_y_box_m"]
    px, py = raw["pitchX"], raw["pitchY"]
    inbox = px.between(*xb) & py.between(*yb)
    df["pitch_x"] = px.where(inbox)
    df["pitch_y"] = py.where(inbox)
    df["tracked"] = df["pitch_x"].notna() & df["pitch_y"].notna()

    # legality: wides (Wd) and no-balls (Nb*) are not legal deliveries
    extras = raw["extras"].astype("string")
    illegal = extras.notna() & extras.str.contains("Wd|Nb", regex=True, na=False)
    df["extras"] = extras
    df["legal"] = ~illegal

    df["runs"] = raw["runs"].fillna(0)        # rare non-numeric run tokens -> 0

    # dismissals
    df["dismissal_details"] = raw["dismissalDetails"].astype("string")
    df["dismissal_type"] = raw["dismissalDetails"].map(classify_dismissal).astype("string")
    df["is_wicket"] = raw["dismissalDetails"].notna()
    df["is_bowler_wicket"] = df["dismissal_type"].isin(BOWLER_WICKETS)

    df["phase"] = _assign_phase(over, cfg["phases"][fmt])
    df["format"] = fmt
    return df


def load_clean(dataset_key: str, cfg: dict = CONFIG) -> pd.DataFrame:
    fmt = cfg["datasets"][dataset_key]["format"]
    return standardize(load_raw(dataset_key), fmt, cfg)


def wicket_target(df: pd.DataFrame, cfg: dict = CONFIG) -> pd.Series:
    """The configured modeling target (bowler_attributable | any_dismissal)."""
    if cfg.get("wicket_definition", "bowler_attributable") == "any_dismissal":
        return df["is_wicket"].astype(int)
    return df["is_bowler_wicket"].astype(int)


def modeling_pool(df: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    """Rows eligible for modeling: legal, tracked, in-format innings, speed and
    handedness present. (Location-bearing universe; conditional on tracking.)"""
    max_inn = cfg["cleaning"]["max_innings"]
    mask = (
        df["legal"]
        & df["tracked"]
        & (df["innings"].fillna(0) <= max_inn)
        & df["ball_speed"].notna()
        & df["right_handed_bat"].notna()
        & df["pace_spin"].notna()            # drop rows whose bowling_style is unmapped/missing
    )
    return df.loc[mask.fillna(False)].copy()
