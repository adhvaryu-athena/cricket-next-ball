# Data

**The raw data is never committed to this repository** (see `.gitignore`). This
directory ships a download script only; running it populates `data/raw/`.

## Source & provenance

- **Repository:** `alittlefitness/HawkeyeStats` — <https://github.com/alittlefitness/HawkeyeStats>
- **Files used:**
  - `mensIPLHawkeyeStats.csv` — men's IPL (T20), *primary* dataset
  - `womensIPLHawkeyeStats.csv` — women's IPL (T20), population-robustness replication
  - `mensODIHawkeyeStats.csv` — men's ODI (50-over), format-robustness replication
- **Origin:** a tidied copy of the official **ICC pulselive** ball-tracking
  (Hawk-Eye) feed. Both the repository and the ICC pulselive origin must be
  cited in the paper.

## Licensing — do not redeposit

The source repository has **no LICENSE** (default: all-rights-reserved), and the
ICC feed carries its own terms. Therefore:

- We **do not** commit or otherwise redeposit the raw CSVs.
- The reproducibility package ships **code + this download script + derived /
  aggregated outputs only**.
- Reproducers fetch the data themselves with `python data/download.py`.

## Reproducing

```bash
python data/download.py            # all three datasets
python data/download.py --datasets mens_ipl
```

The script writes `data/raw/download_manifest.json` recording, per file, the
download date, byte size, SHA-256, row count, and wicket count — the numbers
quoted in the paper's Methods/Data section. Because the repo is unmaintained and
stable, no version pinning is used; the manifest's download date is the
provenance anchor.
