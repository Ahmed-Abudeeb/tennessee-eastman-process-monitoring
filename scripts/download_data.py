"""Download the extended Tennessee Eastman Process dataset (Rieth et al., 2017).

Source: Harvard Dataverse, doi:10.7910/DVN/6C3JR1
    Rieth, C. A., Amsel, B. D., Tran, R., & Cook, M. B. (2017).
    "Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation."

The four .RData files (~1.4 GB total) are saved to data/raw/ and are NOT tracked by git.

Usage:
    python scripts/download_data.py            # all four files
    python scripts/download_data.py --only FaultFree_Training Faulty_Training
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

DOI = "doi:10.7910/DVN/6C3JR1"
API = "https://dataverse.harvard.edu/api"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
HEADERS = {"User-Agent": "tep-process-monitoring-downloader/1.0"}  # default Python UA is rejected


def _open(url: str, timeout: int):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout)


def list_files() -> list[dict]:
    url = f"{API}/datasets/:persistentId/?persistentId={DOI}"
    with _open(url, 60) as r:
        meta = json.load(r)
    return [f["dataFile"] for f in meta["data"]["latestVersion"]["files"]]


def download(file_id: int, dest: Path, size: int) -> None:
    if dest.exists() and dest.stat().st_size == size:
        print(f"[skip] {dest.name} already downloaded")
        return
    url = f"{API}/access/datafile/{file_id}"
    tmp = dest.with_suffix(".part")
    with _open(url, 120) as r, open(tmp, "wb") as f:
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            print(f"\r{dest.name}: {done / 1e6:8.1f} / {size / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.rename(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="substrings of file names to download")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        files = list_files()
    except Exception as e:  # network policy / proxy errors end up here
        print(f"Could not reach dataverse.harvard.edu: {e}", file=sys.stderr)
        return 1
    for f in files:
        if args.only and not any(s in f["filename"] for s in args.only):
            continue
        download(f["id"], RAW_DIR / f["filename"], f["filesize"])
    print(f"Done. Files in {RAW_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
