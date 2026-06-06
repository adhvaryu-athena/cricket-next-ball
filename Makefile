# icSPORTS 2026 — does the "good length outside off" T20 wicket hotspot survive
# controlling for match context? One-command reproduction: `make all`.
#
# Phases land incrementally; `make audit` is runnable now (Phase 1). Targets for
# later phases are wired and become live as those phases are implemented.

PYTHON := .venv/bin/python
PIP    := .venv/bin/pip

.PHONY: all env data audit features model figures tables paper test clean help \
        features-seq model-seq prescribe figures-seq tables-seq seq

all: data audit features model figures tables paper  ## reproduce everything end-to-end

env:       ## create the venv and install pinned dependencies
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

data:      ## download the 3 Hawkeye CSVs into gitignored data/raw/
	$(PYTHON) data/download.py

audit:     ## Phase 1 — data audit & limitations evidence
	$(PYTHON) -m src.audit

features:  ## Phase 2 — build no-leakage feature matrices
	$(PYTHON) -m src.features

model:     ## Phase 2 — baselines + GAM under repeated GroupKFold
	$(PYTHON) -m src.models

figures:   ## Phase 3 — publication figures (>=300 dpi)
	$(PYTHON) -m src.figures

tables:    ## Phase 3 — results tables (CSV + LaTeX)
	$(PYTHON) -m src.tables

paper:     ## Phase 4 — build the anonymized PDF (tectonic, single binary)
	mkdir -p paper/figures && cp -f outputs/figures/*.png paper/figures/ 2>/dev/null || true
	cd paper && tectonic main.tex

# --- Sequence + prescriptive extension (branch feat/seq-prescribe) ----------
# Separate from `all`; opt-in. `model-seq` is heavy — run it under
# `nice`/`chrt --idle` in tmux on the shared Rig (see README_seq.md).
seq: features-seq model-seq prescribe figures-seq tables-seq  ## extension end-to-end

features-seq:  ## Extension — build recency-augmented (no-leakage) feature matrices
	$(PYTHON) -m src.seq.features_seq

model-seq:     ## Extension — wicket ladder M3 vs M4(+recency) + E[runs], repeated GroupKFold
	$(PYTHON) -m src.seq.models_seq

prescribe:     ## Extension — where-to-bowl recommendation surfaces + prescriptive validation
	$(PYTHON) -m src.seq.prescribe

figures-seq:   ## Extension — coach-facing figures (masked heatmap / zone / top-k / panels)
	$(PYTHON) -m src.seq.figures_seq

tables-seq:    ## Extension — results + validation tables (CSV + LaTeX)
	$(PYTHON) -m src.seq.tables_seq

test:      ## run unit tests (incl. the no-leakage property)
	$(PYTHON) -m pytest -q

clean:     ## remove generated outputs (keeps raw data & code)
	rm -rf outputs/figures/* outputs/tables/* outputs/artifacts/* docs/data_audit.md

help:      ## list targets
	@grep -E '^[a-z]+:.*?##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'
