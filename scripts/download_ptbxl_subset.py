"""
Download a real, patient-disjoint stratified subset of PTB-XL v1.0.3 (open access,
no PhysioNet credentialing required) directly to `datasets/raw/ptbxl/`.

Files fetched:
  - `ptbxl_database.csv` (real patient metadata + official `strat_fold` 1..10)
  - `scp_statements.csv` (diagnostic superclass mapping: NORM / MI / STTC / CD / HYP)
  - `records100/<subdir>/<record>_lr.{hea,dat}` (real 10s 100Hz 12-lead ECG waveforms)

Preserves the exact real pairing between patient metadata (`age`, `sex`, `height`, `weight`,
`heart_axis`, etc.) and that patient's real 12-lead ECG waveform — zero synthetic data!
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import urllib.request
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
PTBXL_DIR = REPO_ROOT / "datasets" / "raw" / "ptbxl"
BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3"


def _download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ADME-CDSS-Research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return True


def _download_record_pair(rel_path: str, out_dir: Path) -> Tuple[str, bool, str]:
    try:
        for ext in (".hea", ".dat"):
            rel_file = f"{rel_path}{ext}"
            _download_file(f"{BASE_URL}/{rel_file}", out_dir / rel_file, timeout=30)
        return rel_path, True, ""
    except Exception as exc:
        return rel_path, False, str(exc)


def download_ptbxl_subset(
    max_records: int = 2000,
    positive_superclasses: Tuple[str, ...] = ("MI", "STTC"),
    workers: int = 12,
    seed: int = 42,
) -> Path:
    PTBXL_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Fetching PTB-XL metadata tables (ptbxl_database.csv, scp_statements.csv)...", flush=True)
    _download_file(f"{BASE_URL}/ptbxl_database.csv", PTBXL_DIR / "ptbxl_database.csv")
    _download_file(f"{BASE_URL}/scp_statements.csv", PTBXL_DIR / "scp_statements.csv")

    df = pd.read_csv(PTBXL_DIR / "ptbxl_database.csv")
    scp_df = pd.read_csv(PTBXL_DIR / "scp_statements.csv", index_col=0)
    scp_df = scp_df[scp_df.diagnostic == 1]

    pos_set = set(positive_superclasses)

    def _agg(raw: str) -> List[str]:
        parsed = ast.literal_eval(raw)
        return sorted({scp_df.loc[k].diagnostic_class for k in parsed.keys() if k in scp_df.index})

    df["superclasses"] = df["scp_codes"].apply(_agg)
    df["target"] = df["superclasses"].apply(
        lambda sc: 1 if any(c in pos_set for c in sc) else (0 if "NORM" in sc else -1)
    )
    elig = df[df["target"] >= 0].copy()

    # Keep official `strat_fold` proportions AND patient-level grouping (one ecg per sampled patient when subsampling)
    if max_records > 0 and max_records < len(elig):
        # First deduplicate by patient_id so train/val/test stay strictly patient-disjoint
        rng = np.random.RandomState(seed)
        elig_dedup = elig.sample(frac=1.0, random_state=seed).drop_duplicates(subset=["patient_id"]).copy()
        selected_parts = []
        # Stratified by (strat_fold, target)
        total_avail = len(elig_dedup)
        for (fold, tgt), grp in elig_dedup.groupby(["strat_fold", "target"]):
            k = max(1, int(round(len(grp) / total_avail * max_records)))
            k = min(k, len(grp))
            selected_parts.append(grp.sample(n=k, random_state=int(rng.randint(0, 1_000_000))))
        sel_df = pd.concat(selected_parts, ignore_index=True)
        # Trim/pad minimally if rounding drifted slightly
        if len(sel_df) > max_records:
            sel_df = sel_df.sample(n=max_records, random_state=seed).reset_index(drop=True)
    else:
        sel_df = elig.reset_index(drop=True)

    # Save exact subset manifest CSV so `load_ptbxl_cohort` only parses downloaded rows cleanly
    manifest_cols = [c for c in df.columns if c not in ("superclasses", "target")]
    sel_df[manifest_cols].to_csv(PTBXL_DIR / "ptbxl_database_subset.csv", index=False)

    rel_paths = sel_df["filename_lr"].astype(str).tolist()
    print(
        f"2) Downloading {len(rel_paths)} real 100Hz 12-lead ECGs "
        f"(pos={int((sel_df['target']==1).sum())}, neg={int((sel_df['target']==0).sum())}, "
        f"unique_patients={sel_df['patient_id'].nunique()}) with {workers} workers...",
        flush=True,
    )

    ok = 0
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_download_record_pair, rp, PTBXL_DIR) for rp in rel_paths]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            _, success, _ = fut.result()
            if success:
                ok += 1
            else:
                failed += 1
            if idx % 250 == 0 or idx == len(rel_paths):
                print(f"   Progress: {idx}/{len(rel_paths)} (ok={ok}, failed={failed})", flush=True)

    # Compute actual folder size on disk
    total_bytes = sum(p.stat().st_size for p in PTBXL_DIR.rglob("*") if p.is_file())
    print(
        f"Done! Saved {ok} real 12-lead ECG records ({total_bytes/1048576:.1f} MB) to {PTBXL_DIR}",
        flush=True,
    )
    return PTBXL_DIR


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download stratified PTB-XL 100Hz 12-lead ECG subset.")
    parser.add_argument("--max-records", type=int, default=1500, help="Number of ECG records to fetch (0=all).")
    parser.add_argument("--workers", type=int, default=12, help="Parallel HTTP download workers.")
    args = parser.parse_args()
    download_ptbxl_subset(max_records=args.max_records, workers=args.workers)
