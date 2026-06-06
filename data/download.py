#!/usr/bin/env python3
"""Download the HawkeyeStats CSVs into the gitignored data/raw/ directory.

Records a manifest (download date, size, SHA-256, row count, wicket count) so the
exact data state can be reported in the paper without ever redepositing the raw
files. The repo is unmaintained/stable, so we read from /main/ with no version
pin; the manifest's download date is the provenance anchor.

Usage:
    python data/download.py                      # all datasets in config
    python data/download.py --datasets mens_ipl  # a subset
    python data/download.py --force              # re-download even if present
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
from pathlib import Path

import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
WICKET_COL = "dismissalDetails"   # is_wicket := dismissalDetails.notna() (real column name)


def _load_config() -> dict:
    with open(CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _counts(path: Path) -> dict:
    """Row count and wicket count without assuming pandas is importable elsewhere."""
    import pandas as pd

    df = pd.read_csv(path, low_memory=False)
    out = {"n_rows": int(len(df)), "n_columns": int(df.shape[1])}
    if WICKET_COL in df.columns:
        out["n_wickets"] = int(df[WICKET_COL].notna().sum())
    else:
        out["n_wickets"] = None
        out["warning"] = f"column '{WICKET_COL}' not found; columns={list(df.columns)[:40]}"
    return out


def download(keys: list[str], force: bool) -> dict:
    cfg = _load_config()
    base = cfg["data_base_url"]
    raw_dir = REPO_ROOT / cfg["paths"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "downloaded_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "base_url": base,
        "files": {},
    }
    for key in keys:
        spec = cfg["datasets"][key]
        fname = spec["filename"]
        url = base + fname
        dest = raw_dir / fname

        if dest.exists() and not force:
            print(f"[skip] {fname} already present ({dest.stat().st_size:,} bytes)")
        else:
            print(f"[get ] {url}")
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            print(f"       -> {dest} ({dest.stat().st_size:,} bytes)")

        entry = {
            "key": key,
            "filename": fname,
            "url": url,
            "format": spec.get("format"),
            "role": spec.get("role"),
            "bytes": int(dest.stat().st_size),
            "sha256": _sha256(dest),
        }
        entry.update(_counts(dest))
        wr = (entry["n_wickets"] / entry["n_rows"]) if entry.get("n_wickets") else None
        entry["raw_wicket_rate"] = round(wr, 5) if wr is not None else None
        manifest["files"][key] = entry
        print(f"       rows={entry['n_rows']:,}  wickets={entry['n_wickets']}  "
              f"raw_wicket_rate={entry['raw_wicket_rate']}")

    out = raw_dir / "download_manifest.json"
    out.write_text(json.dumps(manifest, indent=2))
    print(f"\n[manifest] {out}")
    return manifest


def main() -> None:
    cfg = _load_config()
    all_keys = list(cfg["datasets"].keys())
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", choices=all_keys, default=all_keys,
                    help="subset of dataset keys to download (default: all)")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()
    download(args.datasets, args.force)


if __name__ == "__main__":
    main()
