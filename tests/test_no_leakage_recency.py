"""No-leakage guarantee for the recency layer: every recency feature at ball t
uses ONLY balls strictly before t (within the correct grouping).

Mirrors tests/test_no_leakage.py: build a synthetic innings (with a wide,
untracked balls, boundaries, a wicket, multiple batters, a left-hander, and >W
legal balls across several overs), run add_recency, and compare every column
against an independent brute-force recomputation from the strictly-earlier rows.
"""
import numpy as np
import pandas as pd

from src.seq.recency import WINDOW, add_recency, recency_columns

# columns the toy must provide for add_recency
_COLS = ["match_id", "innings", "over", "ball_in_over", "batter_id", "bowler_id",
         "legal", "runs", "is_wicket", "pitch_x", "pitch_y", "tracked",
         "right_handed_bat"]


def _toy() -> pd.DataFrame:
    n = np.nan
    # match 1, innings 1: one bowler B1; batters Ba(RH), Bb(LH), Bc(RH).
    # over, ball, batter, bowler, legal, runs, wkt, px, py, tracked, rh
    rows = [
        (1, 1, "Ba", "B1", True,  0, False, -0.30, 6.0, True,  True),   # dot, tracked
        (1, 2, "Ba", "B1", True,  4, False, -0.50, 5.0, True,  True),   # four
        (1, 3, "Ba", "B1", False, 1, False,  n,    n,   False, True),   # WIDE (illegal)
        (1, 3, "Ba", "B1", True,  0, False,  n,    n,   False, True),   # legal but UNTRACKED
        (1, 4, "Ba", "B1", True,  1, False,  0.20, 7.0, True,  True),   # single -> strike rotates
        (1, 5, "Bb", "B1", True,  0, False,  0.40, 6.5, True,  False),  # LH dot (mirror +px)
        (1, 6, "Bb", "B1", True,  6, False, -0.10, 3.0, True,  False),  # six
        (2, 1, "Bb", "B1", True,  0, False, -0.20, 8.0, True,  False),  # dot
        (2, 2, "Bb", "B1", True,  0, False, -0.30, 8.5, True,  False),  # dot
        (2, 3, "Bb", "B1", True,  0, True,   0.00, 5.5, True,  False),  # WICKET (Bb out)
        (2, 4, "Bc", "B1", True,  0, False,  0.10, 6.0, True,  True),   # new batter Bc
        (2, 5, "Bc", "B1", True,  2, False, -0.40, 7.5, True,  True),
        (2, 6, "Bc", "B1", True,  0, False, -0.20, 9.0, True,  True),
        (3, 1, "Bc", "B1", True,  4, False, -0.35, 5.5, True,  True),
        (3, 2, "Bc", "B1", True,  0, False,  0.05, 6.2, True,  True),
        # match 1, innings 2: window/state must RESET per innings
        (1, 1, "Bd", "B2", True,  4, False, -0.40, 5.0, True,  True),
        (1, 2, "Bd", "B2", True,  0, False, -0.20, 6.0, True,  True),
    ]
    inns = [1] * 15 + [2] * 2
    df = pd.DataFrame(
        [(1, inn, *r) for inn, r in zip(inns, rows)],
        columns=["match_id", "innings", "over", "ball_in_over", "batter_id", "bowler_id",
                 "legal", "runs", "is_wicket", "pitch_x", "pitch_y", "tracked", "right_handed_bat"],
    )
    df["right_handed_bat"] = df["right_handed_bat"].astype("boolean")
    return df


def _brute(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Independent recomputation: for each row, aggregate only strictly-earlier rows."""
    df = df.reset_index(drop=True)
    exp = {c: [] for c in recency_columns()}
    for i in range(len(df)):
        cur = df.iloc[i]
        same_inn = df[(df["match_id"] == cur["match_id"]) & (df["innings"] == cur["innings"])]
        prev = same_inn[same_inn.index < i]                       # strictly earlier, this innings
        legal_prev = prev[prev["legal"]]
        last = legal_prev.tail(window)

        # ---- outcomes ----
        if "rec_runs" in exp:
            exp["rec_runs"].append(float(last["runs"].sum()))
            exp["rec_dots"].append(float((last["runs"] == 0).sum()))
            exp["rec_fours_plus"].append(float((last["runs"] >= 4).sum()))
            exp["rec_wkts"].append(float(last["is_wicket"].sum()))

        # ---- locations (tracked subset of the window) ----
        if "rec_len_mean" in exp:
            lo = last.copy()
            lo["line_off"] = np.where(lo["right_handed_bat"] == True, -lo["pitch_x"], lo["pitch_x"])
            ok = lo[lo["tracked"] & lo["right_handed_bat"].notna() & lo["pitch_x"].notna()]
            cnt = len(ok)
            exp["rec_tracked_n"].append(float(cnt))
            exp["rec_loc_missing"].append(1.0 if cnt == 0 else 0.0)
            exp["rec_len_mean"].append(ok["pitch_y"].mean() if cnt else np.nan)
            exp["rec_line_off_mean"].append(ok["line_off"].mean() if cnt else np.nan)
            exp["rec_len_std"].append(ok["pitch_y"].std(ddof=0) if cnt >= 2 else np.nan)
            exp["rec_line_off_std"].append(ok["line_off"].std(ddof=0) if cnt >= 2 else np.nan)

        # ---- matchup (cumulative, same match/innings/batter/bowler) ----
        if "mu_balls" in exp:
            pm = prev[(prev["batter_id"] == cur["batter_id"]) & (prev["bowler_id"] == cur["bowler_id"])]
            mb = int(pm["legal"].sum())
            exp["mu_balls"].append(float(mb))
            exp["mu_runs"].append(float(pm["runs"].sum()))
            md = int((pm["legal"] & (pm["runs"] == 0)).sum())
            exp["mu_dot_rate"].append(md / mb if mb else 0.0)

        # ---- momentum / streaks ----
        if "mom_dot_streak" in exp:
            def _trail(mask: pd.Series) -> float:
                s = 0
                for v in reversed(list(mask)):
                    if v:
                        s += 1
                    else:
                        break
                return float(s)
            exp["mom_dot_streak"].append(_trail(legal_prev["runs"] == 0))
            exp["mom_four_streak"].append(_trail(legal_prev["runs"] >= 4))
            wk = list(legal_prev["is_wicket"])
            since = 0
            for v in reversed(wk):
                if v:
                    break
                since += 1
            exp["mom_balls_since_wkt"].append(float(since))

        if "mom_prev_over_runs" in exp:
            o = cur["over"]
            r1 = float(same_inn[same_inn["over"] == o - 1]["runs"].sum())
            r2 = float(same_inn[same_inn["over"] == o - 2]["runs"].sum())
            exp["mom_prev_over_runs"].append(r1)
            exp["mom_over_delta"].append(r1 - r2)

    return pd.DataFrame(exp)


def test_recency_features_have_no_leakage():
    df = _toy()
    got = add_recency(df)
    exp = _brute(df, WINDOW)
    for col in recency_columns():
        a = got[col].to_numpy(dtype=float)
        b = exp[col].to_numpy(dtype=float)
        assert np.allclose(a, b, equal_nan=True), (
            f"{col}\n got={np.round(a, 4)}\n exp={np.round(b, 4)}")


def test_first_ball_of_each_innings_sees_empty_past():
    df = _toy()
    got = add_recency(df)
    firsts = got.groupby(["match_id", "innings"], sort=False).head(1)
    # every cumulative/window count is zero on the first ball of an innings
    for col in ["rec_runs", "rec_dots", "rec_wkts", "rec_tracked_n",
                "mu_balls", "mu_runs", "mom_dot_streak", "mom_balls_since_wkt",
                "mom_prev_over_runs"]:
        if col in got.columns:
            assert (firsts[col].fillna(0) == 0).all(), col
    # ...and recent-location means are undefined (no tracked ball yet)
    assert firsts["rec_loc_missing"].eq(1.0).all()


def test_matchup_resets_per_new_batter():
    """Bc's first delivery must see an empty matchup even though the innings is
    well underway — matchup is grouped by (match, innings, batter, bowler)."""
    df = _toy()
    got = add_recency(df)
    first_bc = got[(got["batter_id"] == "Bc")].iloc[0]
    assert first_bc["mu_balls"] == 0
    assert first_bc["mu_runs"] == 0
    # but the innings-level window is NOT empty by then (Bc came in mid-innings)
    assert first_bc["rec_tracked_n"] > 0


def test_window_never_exceeds_W_legal_balls():
    df = _toy()
    got = add_recency(df)
    assert (got["rec_tracked_n"] <= WINDOW).all()
    # rec_dots + (non-dot legal) cannot exceed the window count of legal balls
    assert (got["rec_dots"] <= WINDOW).all()
