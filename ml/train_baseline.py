"""
XGBoost Baseline Model on UCI Heart Disease Dataset.
Establishes a rigorous comparator before neural fusion.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    brier_score_loss,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from ml.pipelines.patient_pipeline import load_and_clean, build_features

DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "raw" / "uci_heart.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "models" / "artifacts"
METADATA_DIR = Path(__file__).resolve().parent.parent / "models" / "metadata"


def train_baseline():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run scripts/download_uci.py first.")
        
    df = load_and_clean(DATA_PATH)
    # Binary endpoint: target > 0 (angiographic disease presence proxy)
    y = (pd.to_numeric(df["target"], errors="coerce") > 0).astype(int).values
    
    # 70% train, 15% val, 15% test
    train_idx, temp_idx = train_test_split(
        np.arange(len(y)), test_size=0.30, stratify=y, random_state=42
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=y[temp_idx], random_state=42
    )
    
    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)
    
    # Fit scaler ONLY on train data
    X_train, scaler, feature_names = build_features(df_train, fit=True)
    X_val, _, _ = build_features(df_val, scaler=scaler, fit=False)
    X_test, _, _ = build_features(df_test, scaler=scaler, fit=False)
    
    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]
    
    pos_count = max(int(y_train.sum()), 1)
    neg_count = len(y_train) - pos_count
    pos_weight = neg_count / pos_count
    
    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        reg_lambda=2.0,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    auroc = float(roc_auc_score(y_test, probs))
    sens = float(tp / max(tp + fn, 1))
    spec = float(tn / max(tn + fp, 1))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    acc = float(accuracy_score(y_test, preds))
    brier = float(brier_score_loss(y_test, probs))
    
    metrics = {
        "model_name": "XGBoost Tabular Baseline",
        "endpoint": "uci_angiographic_disease_presence_proxy",
        "n_train": len(y_train),
        "n_val": len(y_val),
        "n_test": len(y_test),
        "accuracy": round(acc, 4),
        "auroc": round(auroc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "f1_score": round(f1, 4),
        "brier_score": round(brier, 4),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
    }
    
    print("\n--- BASELINE EVALUATION METRICS ---")
    print(json.dumps(metrics, indent=2))
    
    # Save artifacts
    model.save_model(ARTIFACTS_DIR / "baseline_xgb.json")
    joblib.dump(scaler, ARTIFACTS_DIR / "patient_scaler.joblib")
    (METADATA_DIR / "uci-baseline.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved baseline artifacts to {ARTIFACTS_DIR}")
    return metrics


if __name__ == "__main__":
    train_baseline()
