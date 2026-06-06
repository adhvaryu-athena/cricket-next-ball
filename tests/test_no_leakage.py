"""The central correctness guarantee: situational features at ball t use only
information from balls strictly before t (within the same match-innings).

We build a small synthetic innings sequence (including a wide and dismissals),
run `add_situational`, and compare against a brute-force recomputation that, for
each row, aggregates ONLY the strictly-earlier rows of that innings.
"""
import numpy as np
import pandas as pd

from src.features import add_situational


def _toy() -> pd.DataFrame:
    # one match, two innings; col `legal` False on the wide; runs/dismissals vary.
    rows = [
        # match, inn, over, ball, legal, runs, is_wicket, fmt
        (1, 1, 1, 1, False, 1, False),   # wide (illegal): +1 run, no legal ball
        (1, 1, 1, 1, True,  0, False),
        (1, 1, 1, 2, True,  4, False),
        (1, 1, 1, 3, True,  0, True),    # wicket
        (1, 1, 1, 4, True,  2, False),
        (1, 2, 1, 1, True,  6, False),   # new innings resets state
        (1, 2, 1, 2, True,  0, True),    # run-out-style dismissal still reduces wickets-in-hand
        (1, 2, 1, 3, True,  1, False),
    ]
    df = pd.DataFrame(rows, columns=["match_id", "innings", "over", "ball_in_over",
                                     "legal", "runs", "is_wicket"])
    df["format"] = "T20"
    return df


def _brute_force(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (_, _), grp in df.groupby(["match_id", "innings"], sort=False):
        grp = grp.reset_index(drop=True)
        for i in range(len(grp)):
            prev = grp.iloc[:i]                       # STRICTLY earlier balls only
            out.append({
                "balls_bowled": int(prev["legal"].sum()),
                "runs_so_far": int(prev["runs"].sum()),
                "wkts_so_far": int(prev["is_wicket"].sum()),
            })
    return pd.DataFrame(out)


def test_situational_features_have_no_leakage():
    df = add_situational(_toy())
    exp = _brute_force(_toy())
    for col in ["balls_bowled", "runs_so_far", "wkts_so_far"]:
        assert np.array_equal(df[col].to_numpy(), exp[col].to_numpy()), col


def test_derived_state_is_consistent():
    df = add_situational(_toy())
    assert (df["wickets_in_hand"] == 10 - df["wkts_so_far"]).all()
    assert (df["balls_left"] == 120 - df["balls_bowled"]).all()
    # first ball of each innings sees an empty past
    firsts = df.groupby(["match_id", "innings"], sort=False).head(1)
    assert (firsts["balls_bowled"] == 0).all()
    assert (firsts["runs_so_far"] == 0).all()
    assert (firsts["wickets_in_hand"] == 10).all()


def test_run_rate_never_uses_current_ball():
    # over-1 ball-1 (first legal ball) must have run_rate 0 regardless of its own runs
    df = add_situational(_toy())
    first_legal = df[(df["innings"] == 1)].iloc[1]   # the 0-run legal ball after the wide
    assert first_legal["run_rate"] == 0.0
