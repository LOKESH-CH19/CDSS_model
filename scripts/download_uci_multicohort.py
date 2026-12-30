"""
Fetch and cache the full 4-cohort UCI Heart Disease dataset (~920 real patients):
  - Cleveland (303 patients)
  - Hungarian (294 patients)
  - Switzerland (123 patients)
  - VA Long Beach (200 patients)

Source: UCI Machine Learning Repository (ID 45, DOI: 10.24432/C52P4X)
Preserves the `cohort` column so downstream scripts can perform honest
cross-hospital external validation (e.g., train Cleveland+Hungarian, test Switzerland+VA).
Never overwrites the existing Cleveland-only `uci_heart.csv`.
"""
from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "datasets" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = DATA_DIR / "uci_heart_multicohort.csv"

COLUMNS: List[str] = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]

COHORT_URLS = {
    "cleveland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "hungarian": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.hungarian.data",
    "switzerland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.switzerland.data",
    "va": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.va.data",
}


def download_multicohort() -> pd.DataFrame:
    frames = []
    for cohort, url in COHORT_URLS.items():
        print(f"Fetching {cohort} from {url} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "ADME-CDSS-Research/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")

        df_c = pd.read_csv(
            io.StringIO(raw_text),
            header=None,
            names=COLUMNS,
            na_values=["?", "-9", "-9.0"],
        )
        # Note: in Switzerland & VA, chol==0 is a documented missing-value sentinel, not real 0 mg/dL cholesterol.
        if "chol" in df_c.columns:
            df_c["chol"] = pd.to_numeric(df_c["chol"], errors="coerce")
            df_c.loc[df_c["chol"] <= 0, "chol"] = np.nan
        if "trestbps" in df_c.columns:
            df_c["trestbps"] = pd.to_numeric(df_c["trestbps"], errors="coerce")
            df_c.loc[df_c["trestbps"] <= 0, "trestbps"] = np.nan

        df_c["cohort"] = cohort
        df_c["patient_id"] = [f"{cohort}_{i:04d}" for i in range(len(df_c))]
        frames.append(df_c)
        print(f"  -> {len(df_c)} rows loaded ({(df_c['target'] > 0).sum()} positive)", flush=True)

    full_df = pd.concat(frames, ignore_index=True)
    # Reorder columns: identifiers first
    ordered_cols = ["patient_id", "cohort"] + COLUMNS
    full_df = full_df[ordered_cols]

    # Save cohort-level summary stats
    full_df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(full_df)} total real patients to {OUT_PATH}")
    print("\nCohort summary (missingness & target prevalence):")
    for cohort, g in full_df.groupby("cohort"):
        pos = int((pd.to_numeric(g["target"], errors="coerce") > 0).sum())
        miss_pct = round(float(g[COLUMNS[:-1]].isna().mean().mean() * 100.0), 1)
        print(f"  {cohort:<12} n={len(g):3d} | pos={pos:3d} ({pos/len(g)*100:4.1f}%) | avg_missing={miss_pct:4.1f}%")
    return full_df


if __name__ == "__main__":
    download_multicohort()
