"""
Script to fetch and cache the UCI Heart Disease (Cleveland) dataset.
DOI: 10.24432/C52P4X (UCI ID 45)
"""
from pathlib import Path
import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo

DATA_DIR = Path(__file__).resolve().parent.parent / "datasets" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = DATA_DIR / "uci_heart.csv"

def download_uci():
    print("Fetching UCI Heart Disease dataset (ID=45)...")
    heart_disease = fetch_ucirepo(id=45)
    
    features = heart_disease.data.features.copy()
    targets = heart_disease.data.targets.copy()
    
    df = pd.concat([features, targets], axis=1)
    # Rename target column to 'target' if named 'num'
    if "num" in df.columns:
        df = df.rename(columns={"num": "target"})
        
    df.to_csv(OUT_PATH, index=False)
    print(f"Successfully saved {len(df)} rows to {OUT_PATH}")
    print("Columns:", list(df.columns))
    print("Target distribution:\n", df["target"].value_counts().to_dict())

if __name__ == "__main__":
    download_uci()
