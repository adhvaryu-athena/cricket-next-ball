"""The prescriptive tool must REFUSE to recommend data-thin locations — the
project's known failure mode (a phantom wicket "hotspot" estimated from ~16 balls
and 0 wickets ~1.5 m outside off). We hand the recommender stub models that
actively prefer that thin region and assert it is never recommended, and that an
all-thin pool yields an explicit refusal.
"""
import numpy as np
import pandas as pd

from src.seq.features_seq import IDX_LOC
from src.seq.prescribe import make_grid, recommend, zone_support


class _StubWicket:
    """High predicted wicket prob ONLY in the far-outside-off thin region."""
    def predict_proba(self, G):
        line_off = G[:, IDX_LOC[1]]
        return np.where(line_off > 1.1, 0.60, 0.02)


class _StubRuns:
    def predict(self, G):
        return np.ones(len(G))


def _realistic_pool(seed: int = 0) -> pd.DataFrame:
    """~3000 real deliveries clustered at sensible lines/lengths (with wickets),
    plus a 16-ball / 0-wicket cluster at ~1.35 m outside off (the fake hotspot)."""
    rng = np.random.default_rng(seed)
    n = 3000
    line = np.clip(rng.normal(0.15, 0.22, n), -0.9, 0.9)
    length = np.clip(rng.normal(6.0, 1.4, n), 1.0, 12.0)
    y = rng.binomial(1, 0.05, n)
    runs = rng.integers(0, 7, n)
    main = pd.DataFrame({"pitch_y": length, "line_off": line, "y": y, "runs_off_ball": runs})
    fake = pd.DataFrame({"pitch_y": rng.normal(5.5, 0.2, 16),
                         "line_off": rng.normal(1.35, 0.05, 16),
                         "y": np.zeros(16, int), "runs_off_ball": rng.integers(0, 7, 16)})
    return pd.concat([main, fake], ignore_index=True)


def test_thin_hotspot_is_never_recommended():
    df = _realistic_pool()
    rec = recommend(df, _StubWicket(), _StubRuns(), ctx=np.zeros(29))
    # there ARE supported zones, so it should NOT refuse...
    assert not rec["refused"]
    # ...but the thin far-outside-off region the stub prefers must never be offered:
    # no recommendable grid cell there, and no zone in the trade-off is wide_off.
    line_axis = rec["line_axis"]
    assert not rec["recommendable"][:, line_axis > 1.1].any()
    assert "wide_off" not in set(rec["zone_tradeoff"]["line_zone"])
    # the high-P stub region cannot appear on the Pareto frontier either
    assert rec["aggressive"]["line_zone"] != "wide_off"


def test_fake_hotspot_zone_is_unsupported():
    df = _realistic_pool()
    zs = zone_support(df)
    wide = zs[zs["line_zone"] == "wide_off"]
    # the only wide-off deliveries are the 16 fake ones with 0 wickets -> unsupported
    assert (~wide["supported"]).all()


def test_all_thin_pool_refuses():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"pitch_y": rng.normal(6, 0.1, 12), "line_off": rng.normal(0.2, 0.05, 12),
                       "y": np.zeros(12, int), "runs_off_ball": rng.integers(0, 7, 12)})
    rec = recommend(df, _StubWicket(), _StubRuns(), ctx=np.zeros(29))
    assert rec["refused"] is True
    assert "support" in rec["reason"]
    assert rec["zone_tradeoff"].empty
