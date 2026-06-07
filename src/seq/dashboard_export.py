"""Export the M5 wicket model(s) as a compact additive-component JSON that drives
the self-contained coach dashboard (no server; runs in-browser).

Multi-dataset: includes every dataset that already has a trained M5 artifact
(men's IPL now; men's ODI is picked up automatically once its run finishes and you
re-run this). The dashboard gets a dataset toggle.

Why additive export works: M5 is a logistic GAM additive on the logit scale except
a location x phase interaction (and a null recency block held at reference), so

    logit p(zone, context) = L[phase][zone] + Sigma_control delta_control[value]

with each control's delta = 0 at the reference. The browser sums lookups and
applies the logistic, reproducing the model exactly (verified per dataset).

Run:  python -m src.seq.dashboard_export   (writes outputs/dashboard/index.html)
"""
from __future__ import annotations

import json

import joblib
import numpy as np

from ..config import REPO_ROOT, get_path, set_global_seed
from .features_seq import SEQ_CAT, SEQ_CONT, build_features_seq
from .prescribe import reference_context, zone_support

LENGTH_LABELS = ["yorker_full", "full", "good", "back_of_length", "short"]
LINE_LABELS = ["leg", "stumps", "outside_off", "wide_off"]
DISPLAY_LENGTH = ["Yorker / full", "Full", "Good length", "Back of length", "Short"]
DISPLAY_LINE = ["Leg", "Stumps", "Outside off", "Wide"]
PHASES = ["powerplay", "middle", "death"]
PHASE_CODE = {"powerplay": 0, "middle": 1, "death": 2}
NICE = {"mens_ipl": ("Men's IPL", "T20"), "mens_odi": ("Men's ODI", "ODI")}

WIH_VALUES = list(range(0, 11))
RR_VALUES = [round(x * 0.5, 1) for x in range(0, 41)]    # 0..20
RRR_VALUES = [round(x * 0.5, 1) for x in range(0, 49)]   # 0..24


def _idx(name: str) -> int:
    return SEQ_CONT.index(name) if name in SEQ_CONT else len(SEQ_CONT) + SEQ_CAT.index(name)


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _decompose(predict_val, ref, I, centroid, blf_by_phase, speed_by_bowler):
    """Additive decomposition of a model that's additive (except location x phase):
    per-(phase,zone) base value + per-control deltas (0 at reference). Works for the
    wicket model on the logit scale and the E[runs] model on the identity scale."""
    ref_v = float(predict_val(ref))

    def base(ph, li, xi):
        c = centroid[(li, xi)]
        if c is None:
            return None
        row = ref.copy()
        row[I["phase_code"]] = PHASE_CODE[ph]; row[I["balls_left_frac"]] = blf_by_phase[ph]
        row[I["pitch_y"]], row[I["line_off"]] = c
        return float(predict_val(row))

    L = {ph: [[base(ph, li, xi) for xi in range(4)] for li in range(5)] for ph in PHASES}

    def d(setter) -> float:
        row = ref.copy(); setter(row)
        return float(predict_val(row)) - ref_v

    deltas = {
        "delta_bowler": {0: d(lambda r: (r.__setitem__(I["pace_spin_code"], 0), r.__setitem__(I["ball_speed"], speed_by_bowler[0]))),
                         1: d(lambda r: (r.__setitem__(I["pace_spin_code"], 1), r.__setitem__(I["ball_speed"], speed_by_bowler[1])))},
        "delta_innings": {0: d(lambda r: r.__setitem__(I["is_second_innings"], 0)),
                          1: d(lambda r: r.__setitem__(I["is_second_innings"], 1))},
        "delta_hand": {0: d(lambda r: r.__setitem__(I["rh_code"], 0)),
                       1: d(lambda r: r.__setitem__(I["rh_code"], 1))},
        "delta_wih": {"values": WIH_VALUES, "delta": [d(lambda r, w=w: r.__setitem__(I["wickets_in_hand"], w)) for w in WIH_VALUES]},
        "delta_run_rate": {"values": RR_VALUES, "delta": [d(lambda r, v=v: r.__setitem__(I["run_rate"], v)) for v in RR_VALUES]},
        "delta_required_run_rate": {"values": RRR_VALUES, "delta": [d(lambda r, v=v: r.__setitem__(I["required_run_rate"], v)) for v in RRR_VALUES]},
    }
    return ref_v, L, deltas


def _check(predict_val, ref, I, centroid, blf, speed, L, deltas):
    rng = np.random.default_rng(0); err = 0.0
    dl = lambda nm, k: deltas[nm]["delta"][k] if "values" in deltas[nm] else deltas[nm][k]
    for _ in range(200):
        ph = PHASES[rng.integers(3)]; b = int(rng.integers(2)); inn = int(rng.integers(2)); h = int(rng.integers(2))
        li = int(rng.integers(5)); xi = int(rng.integers(4))
        if centroid[(li, xi)] is None or L[ph][li][xi] is None:
            continue
        wi = int(rng.integers(len(WIH_VALUES))); ri = int(rng.integers(len(RR_VALUES))); xri = int(rng.integers(len(RRR_VALUES)))
        recon = (L[ph][li][xi] + deltas["delta_bowler"][b] + deltas["delta_innings"][inn] + deltas["delta_hand"][h]
                 + dl("delta_wih", wi) + dl("delta_run_rate", ri) + dl("delta_required_run_rate", xri))
        row = ref.copy()
        row[I["phase_code"]] = PHASE_CODE[ph]; row[I["balls_left_frac"]] = blf[ph]
        row[I["pace_spin_code"]] = b; row[I["ball_speed"]] = speed[b]
        row[I["is_second_innings"]] = inn; row[I["rh_code"]] = h
        row[I["wickets_in_hand"]] = WIH_VALUES[wi]; row[I["run_rate"]] = RR_VALUES[ri]
        row[I["required_run_rate"]] = RRR_VALUES[xri]
        row[I["pitch_y"]], row[I["line_off"]] = centroid[(li, xi)]
        err = max(err, abs(float(predict_val(row)) - recon))
    return err


def export_one(key: str) -> dict | None:
    pkl = get_path("artifacts_dir") / f"final_M5_phaseloc_seq_{key}.pkl"
    if not pkl.exists():
        print(f"[dashboard-export] {key}: M5 artifact not ready yet — skipping")
        return None
    df = build_features_seq(key)
    wgam = joblib.load(pkl)
    rpkl = get_path("artifacts_dir") / f"final_runs_seq_{key}.pkl"
    rgam = joblib.load(rpkl) if rpkl.exists() else None
    ref = reference_context(df)
    I = {n: _idx(n) for n in ["pitch_y", "line_off", "ball_speed", "balls_left_frac",
                              "run_rate", "required_run_rate", "wickets_in_hand",
                              "pace_spin_code", "phase_code", "rh_code", "is_second_innings"]}
    blf_by_phase = {ph: float(df.loc[df.phase == ph, "balls_left_frac"].median()) for ph in PHASES}
    speed_by_bowler = {0: float(df.loc[df.pace_spin == "pace", "ball_speed"].median()),
                       1: float(df.loc[df.pace_spin == "spin", "ball_speed"].median())}
    centroid = {}
    for li, lz in enumerate(LENGTH_LABELS):
        for xi, xz in enumerate(LINE_LABELS):
            sub = df[(df.length_zone == lz) & (df.line_zone == xz)]
            centroid[(li, xi)] = (float(sub.pitch_y.mean()), float(sub.line_off.mean())) if len(sub) else None

    wval = lambda row: float(_logit(wgam.predict_proba(np.atleast_2d(row)))[0])
    _, wL, wD = _decompose(wval, ref, I, centroid, blf_by_phase, speed_by_bowler)
    werr = _check(wval, ref, I, centroid, blf_by_phase, speed_by_bowler, wL, wD)

    runs_block, rerr = None, None
    if rgam is not None:
        rval = lambda row: float(rgam.predict(np.atleast_2d(row))[0])  # raw additive; JS clamps >=0
        _, rL, rD = _decompose(rval, ref, I, centroid, blf_by_phase, speed_by_bowler)
        rerr = _check(rval, ref, I, centroid, blf_by_phase, speed_by_bowler, rL, rD)
        runs_block = {"L": rL, **rD}

    weights = {}
    for ph in PHASES:
        weights[ph] = {}
        for bcode, bname in [(0, "pace"), (1, "spin")]:
            sub = df[(df.phase == ph) & (df.pace_spin == bname)]
            w = np.zeros((5, 4))
            for li, lz in enumerate(LENGTH_LABELS):
                for xi, xz in enumerate(LINE_LABELS):
                    w[li, xi] = ((sub.length_zone == lz) & (sub.line_zone == xz)).sum()
            weights[ph][bcode] = (w / w.sum()).round(5).tolist() if w.sum() else w.tolist()

    zs = {(z.length_zone, z.line_zone): z for z in zone_support(df).itertuples()}
    support = [[None] * 4 for _ in range(5)]
    for li, lz in enumerate(LENGTH_LABELS):
        for xi, xz in enumerate(LINE_LABELS):
            z = zs.get((lz, xz))
            support[li][xi] = ({"n": int(z.n), "n_wkt": int(z.n_wkt),
                                "obs": round(float(z.obs_rate), 4),
                                "lo": round(float(z.obs_lo), 4), "hi": round(float(z.obs_hi), 4),
                                "ok": bool(z.supported)}
                               if z is not None else
                               {"n": 0, "n_wkt": 0, "obs": None, "lo": None, "hi": None, "ok": False})

    name, fmt = NICE.get(key, (key, ""))
    print(f"[dashboard-export] {key}: pool={len(df):,} wkt_check={werr:.1e}"
          + (f" runs_check={rerr:.1e}" if rerr is not None else " (no runs model)"))

    out = {"key": key, "name": name, "format": fmt, "base_rate": round(float(df["y"].mean()), 5),
           "display": {"length": DISPLAY_LENGTH, "line": DISPLAY_LINE},
           "phases": PHASES, "weights": weights, "support": support,
           "L": wL, **wD}
    if runs_block is not None:
        out["runs"] = runs_block
    return out


def main() -> None:
    set_global_seed()
    datasets = {}
    for key in ["mens_ipl", "mens_odi"]:
        comp = export_one(key)
        if comp is not None:
            datasets[key] = comp
    if not datasets:
        raise SystemExit("No M5 artifacts found — run `make model-seq` first.")

    payload = {"order": list(datasets), "datasets": datasets}
    dest = REPO_ROOT / "outputs" / "dashboard"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "components.json").write_text(json.dumps(payload))
    tmpl = (REPO_ROOT / "src" / "seq" / "dashboard_template.html").read_text()
    html = tmpl.replace("__DATA__", json.dumps(payload))
    assert "__DATA__" not in html, "template placeholder left unfilled"
    (dest / "index.html").write_text(html)
    print(f"[dashboard-export] datasets={list(datasets)} -> {dest/'index.html'} "
          f"({(dest/'index.html').stat().st_size/1024:.1f} KB, self-contained)")


if __name__ == "__main__":
    main()
