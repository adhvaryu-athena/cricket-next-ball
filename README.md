# Does the "good length outside off" T20 wicket hotspot survive match context?

Reproducible analysis code for an icSPORTS 2026 submission. We ask whether the
conventional good-length-outside-off wicket hotspot in T20 cricket persists once
match context is controlled for, using a probabilistic ball-tracking
(Hawk-Eye) model.

## Research question

Marginally, wickets cluster at a "good length, outside off" region of the pitch.
But deliveries to that region are not thrown at random — they coincide with
particular bowlers, phases, and match situations. **Does the hotspot survive once
we condition on match context?** We answer this with a nested model ladder
(location-only vs. context-only vs. full) scored under match-grouped
cross-validation, welded to a descriptive pitch-map layer.

## Reproduce

```bash
make env      # create .venv and install pinned deps (see requirements.txt)
make data     # download the 3 Hawkeye CSVs into gitignored data/raw/
make audit    # Phase 1: data audit & limitations evidence
make all      # everything end-to-end (figures, tables, paper)
make test     # unit tests, including the no-leakage property
```

`make paper` builds the anonymized PDF with [tectonic](https://tectonic-typesetting.github.io)
(a single-binary LaTeX engine): install via `conda install -c conda-forge tectonic`.
It copies `outputs/figures/*.png` into `paper/figures/` and compiles `paper/main.tex`;
the body lives in `paper/sections/` and is class-agnostic, so the official
SciTePress `SCITEPRESS.cls` can replace the fallback preamble for final submission.

## Datasets (robustness by design)

| Key          | File                        | Role                                   |
|--------------|-----------------------------|----------------------------------------|
| `mens_ipl`   | `mensIPLHawkeyeStats.csv`   | primary (T20)                          |
| `womens_ipl` | `womensIPLHawkeyeStats.csv` | population robustness (T20)            |
| `mens_odi`   | `mensODIHawkeyeStats.csv`   | format robustness (50-over)            |

Data are an official ICC pulselive Hawk-Eye feed, tidied by the
[`alittlefitness/HawkeyeStats`](https://github.com/alittlefitness/HawkeyeStats)
repository. **The raw CSVs are never committed** (see `data/README.md` for the
licensing rationale) — reproducers fetch them with `make data`.

## Layout

```
config/      config.yaml — seed, paths, CV, phase/zone/style maps (single source of truth)
data/        download.py + provenance README (raw/ is gitignored)
src/         ingest, audit, features, models, evaluation, figures, tables
outputs/     figures/ (>=300 dpi), tables/ (CSV+LaTeX), artifacts/  — derived only
tests/       no-leakage property + reproducibility checks
paper/       SciTePress LaTeX (anonymized, double-blind)
docs/        generated data_audit.md
```

## Reproducibility

Fixed global seed (`config.yaml: seed`), pinned dependencies, match-grouped CV,
and a deterministic pipeline driven by `make all`. The submission and repo are
**anonymized for double-blind review** — no author names, acknowledgements, or
deanonymizing links.
