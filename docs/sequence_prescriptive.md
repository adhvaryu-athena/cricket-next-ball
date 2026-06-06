# Recent-sequence context & a prescriptive "where to bowl" tool

_Extension to the icSPORTS 2026 hotspot study (branch `feat/seq-prescribe`,
subpackage `src/seq/`). Builds on the paper pipeline without modifying it. All
numbers below are men's IPL (T20); the men's ODI replication is noted inline. Reproduce with `make seq`._

## Question

Beyond **where** a ball pitches (location) and the **match context** (the
situational state already in the paper's M3 model), does the **recent
ball-by-ball history** leading into a delivery help predict the next-ball
bowler-wicket? And can the wicket-probability surface be turned into an honest,
support-constrained tool that suggests *where a bowler should pitch*?

## What we built (reused vs new)

* **Reused verbatim:** ingest, situational state, geometry/mirroring, the
  StratifiedGroupKFold(match_id) CV, λ-by-AP selection, AP/Brier/Wilson metrics,
  the density-mask discipline, and the pinned env/seed. The recency-augmented pool
  is **row-identical** to the paper pool (135,174 deliveries, 6,334 wickets).
* **New (`src/seq/`):** a no-leakage **recency feature layer** (`recency.py`), the
  **M4** model (M3 + recency), an **E[runs]** model for the runs trade-off, the
  **prescriptive frontier tool** (`prescribe.py`), and **honest validation**
  (`evaluate_seq.py`).

### Recency features (no-leakage, `shift(1)` on the full pre-pool sequence)
Four families, window = last 6 legal balls + previous-over aggregates:
**outcomes** (runs/dots/boundaries/wickets), **locations** (mean/sd of recent
length & mirrored line, tracked subset), **matchup** (cumulative bowler-vs-batter
this innings), **momentum** (dot/boundary streaks, balls-since-wicket, over-to-over
delta). Every column is verified against a brute-force recomputation from the
strictly-earlier balls (`tests/test_no_leakage_recency.py`).

## Result 1 — recent context is a predictive *null*

Match-grouped 5×5 cross-validated Average Precision (base rate AP = 0.0469):

| Model | AP (±sd) | ×base |
|---|---|---|
| M3 — location + match-state (paper) | 0.0807 ±0.0031 | 1.72 |
| **M4 — + recency** | **0.0808 ±0.0032** | 1.72 |
| **M5 — + location×phase interaction** | **0.0808 ±0.0030** | 1.72 |
| GBT — all features + recency (nonlinear) | 0.0791 | 1.69 |

**M4 − M3 = +0.0001 AP.** The recent ball-by-ball sequence adds essentially
nothing over location + match-state. The clincher: a gradient-boosted tree with
*every* recency feature *and* full nonlinearity/interactions still scores **below**
M3, which has no recency at all — so this is not a linear-terms artifact, and the
no-leakage tests rule out a leak masking signal. The same holds for the
location×phase interaction (**M5 − M3 = +0.0001**): it does not improve
*prediction* either — its value is *prescription* (Result 2).

### Why such a large null? (`src/seq/diagnose_recency.py`)
The intuition that "recent wickets / recent boundaries / a fresh batter" raise
next-ball risk is **testable**, and the data is sobering:

| Signal | low | high | note |
|---|---|---|---|
| recent wicket (≥1 in last 6) | 4.73% | 4.57% | no elevation — even slightly down |
| recent boundaries (≥2 in last 6) | 4.52% | 4.84% | small, and M3 already predicts it |
| balls since wicket (≤6 vs 19+) | 4.30% | 4.93% | just after a wicket is *quieter* |
| **striker set-ness** (0–2 vs 20+ balls faced) | **3.93%** | **5.28%** | *set* batters fall more (risk-taking), not fresh |

Two lessons: (1) the largest real effect — batter set-ness — runs **opposite** to
the "new batter is vulnerable" intuition (in T20, set batters accelerate and take
risks); (2) a conditional logit `y ~ logit(p_M3) + recency` leaves only tiny,
mostly-negative recency coefficients, and in-sample AP barely moves
(0.0805 → 0.0806; adding even striker set-ness → 0.0802). **Match-state already
encodes these gradients** (via phase, run-rate, wickets-in-hand), and at the
single-ball resolution the rare wicket event is too noisy for sequence "momentum,"
which lives at over/innings timescales. **Next-ball wicket risk is spatial +
situational, not sequential.**

## Result 2 — location-based prescription *does* work (honestly validated)

The wicket surface, in contrast, carries a real and actionable signal.

* **Per-zone calibration** (out-of-fold observed vs predicted, Wilson 95%): all 20
  length×line zones are supported (none thin), and observed ≈ predicted
  (e.g. good/stumps obs 4.89% vs pred 5.02%). See `fig_zone_calibration`.
* **Policy backtest** (associational, support-constrained, λ-free — ranks zones by
  predicted P(wkt)): deliveries bowlers actually sent to the model's top-wicket
  zone show an observed **7.0%** wicket rate vs **4.9%** elsewhere — a ~1.4× lift.
  This is *not* causal (skilled bowlers aim well; "balls that landed there" differ
  from a random ball), which is why we report it stratified with intervals.

### The tool: a wicket-vs-runs frontier, not a single answer
Rather than impose "a wicket = N runs," `prescribe.py` returns the **Pareto
frontier** of supported zones (P(wkt) vs E[runs]) so a coach picks aggression
(`fig_tradeoff_frontier`, `fig_wicket_map`, `tab_frontier`).

**Phase-specific (M5).** Because the prescriptive model carries a location×phase
interaction, the recommended zone varies by phase, as cricket sense demands — for
pace to a RH batter the attacking end is **short / leg** in the powerplay (the
bouncer trap), shifting to **good-length / outside-off** through the middle and
death (where the frontier also offers the **yorker / stumps**). The additive
M3/M4 could not express this: their zone *ranking* was phase-invariant
(good/outside-off in every phase, only rescaled up or down). M5 fixes it — and,
notably, without changing predictive AP.

**Refuse-when-thin.** Recommendations are doubly gated — a kernel-density mask over
real deliveries *and* a coarse-zone support floor (≥50 balls, ≥5 wickets) — so the
tool never advises a data-thin location. This is unit-tested against the project's
known failure mode (a phantom hotspot from 16 balls / 0 wickets ~1.5 m outside
off): `tests/test_prescribe_support.py` confirms it is refused.

## Replication — men's ODI (50-over)

Both findings hold at 50-over tempo (pool 213,078, base rate 2.60%):

* **Recency null replicates:** M4 − M3 = +0.0001 AP (M3 = 0.050, 1.91× base; GBT
  0.048). The location×phase interaction gives M5 − M3 = +0.0007 — a touch more
  than IPL but still negligible for prediction.
* **Prescription replicates:** the policy backtest gives an observed 4.5% vs 3.0%
  wicket rate in recommended vs other zones (~1.5× lift), and recommendations are
  phase-specific in their own ODI way (pace/RH: full/stumps in the powerplay → a
  short/stumps middle → good/stumps at the death — new-ball swing then
  back-of-a-length, distinct from T20's short-ball powerplay).

## Honest limitations specific to the extension

* **Interactions help prescription, not skill.** The prescriptive model (M5) adds
  a location×phase tensor so the recommended zone varies by phase (short/leg in
  the powerplay → good-length/outside-off later), matching the empirical backtest
  and cricket sense. It does **not** move cross-validated AP (M5−M3 = +0.0001):
  interactions matter for *where to bowl*, not for *predicting* the next wicket.
  Remaining: only phase interacts with location; finer interactions
  (location×match-state, per-bowler effects) are future work.
* **Observational, not causal.** The prescriptive lift is an association under the
  deliveries bowlers chose to bowl; we make a decision-support claim, not a causal
  one.
* **Conditional on tracking.** Results are for the tracked, modelled pool; men's
  IPL is primary and men's ODI replicates (above). Women's data remain too sparse
  (9–23 matches) to model.

## Reproduce

```bash
make features-seq    # recency-augmented pool (no-leakage)
make model-seq       # M3 vs M4 + E[runs]  (HEAVY — run under nice/chrt --idle in tmux)
make prescribe       # frontier recommendations per context stratum
make figures-seq tables-seq
make test            # incl. recency no-leakage + refuse-when-thin
```
Artifacts: `outputs/artifacts/*_seq_*.pkl|csv.gz`, tables `outputs/tables/*_seq_*`,
figures `outputs/figures/fig_{recency_value,wicket_map,tradeoff_frontier,zone_calibration}_*`.
