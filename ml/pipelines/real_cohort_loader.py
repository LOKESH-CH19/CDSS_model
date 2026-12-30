"""
Real Patient-Linked Multimodal Cohort Loader (Path A / Path B #2).

Replaces synthetic label-conditioned pairing (`generate_paired_multimodal_data`)
with real patient-level loaders that preserve genuine missingness masks:
  - `a_m = 0` reflects a test that was genuinely NOT present/ordered for that patient.
  - Zero blood/ECG values are ever synthesized from the label `y`.

Supported cohorts:
  1. UCI 4-Cohort Multi-Hospital Heart Disease (`load_uci_multicohort`):
     ~920 real patients from Cleveland (303), Hungarian (294), Switzerland (123),
     and VA Long Beach (200). Honest 1-modality real tabular benchmark (mask `[1,0,0]`)
     with hospital-level missingness indicators and cross-hospital external validation.
  2. PTB-XL Open 2-Modality Benchmark (`load_ptbxl_cohort`):
     ~21,800 real 10s 100Hz 12-lead ECGs paired with real patient metadata via
     `ecg_id`/`patient_id` and `wfdb`. Honest 2-modality benchmark (`[1,0,1]` / `[1,0,0]`),
     no fake blood modality, official `strat_fold` patient-disjoint splits.
  3. MIMIC-IV + MIMIC-IV-ECG 3-Modality Loader (`load_mimic_iv_cohort`):
     Joins real demographics/vitals, real blood lab panels (lipid panel, glucose, HbA1c,
     CRP, troponin, creatinine), ICD cardiovascular endpoint, and 12-lead ECG waveforms
     by exact `subject_id` / `hadm_id` with natural availability masks `[a_P, a_B, a_E]`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ml.pipelines.blood_pipeline import BLOOD_ANALYTES, build_blood_vector
from ml.pipelines.ecg_pipeline import SAMPLING_RATE, TARGET_LENGTH, preprocess_ecg
from ml.pipelines.patient_pipeline import (
    CATEGORICAL,
    DEFAULT_CATEGORICAL_IMPUTE,
    DEFAULT_NUMERIC_IMPUTE,
    KNOWN_CATEGORICAL_VALUES,
    NUMERIC,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
UCI_MULTICOHORT_PATH = REPO_ROOT / "datasets" / "raw" / "uci_heart_multicohort.csv"

# Standard MIMIC-IV `d_labitems` itemids (commonly used in cardiovascular risk panels).
# Verify against your local `hosp/d_labitems.csv.gz` when running on credentialed MIMIC-IV.
MIMIC_DEFAULT_LAB_ITEMIDS: Dict[str, List[int]] = {
    "total_cholesterol": [50907],
    "ldl": [50905, 50906],
    "hdl": [50904],
    "triglycerides": [51000],
    "glucose": [50931, 50809],
    "hba1c": [50852],
    "crp": [50889],
    "troponin_t": [51003, 52642],
    "creatinine": [50912],
}

# ICD-9 / ICD-10 prefixes for ischemic / coronary heart disease endpoint (configurable).
DEFAULT_CAD_ICD_PREFIXES: Tuple[str, ...] = (
    "410", "411", "412", "413", "414",  # ICD-9 ischemic heart disease
    "I20", "I21", "I22", "I23", "I24", "I25",  # ICD-10 ischemic heart disease
)


@dataclass
class RealCohortBundle:
    """Unified container for real patient-linked datasets with natural missingness masks."""
    patient_ids: np.ndarray
    cohorts: np.ndarray
    raw_df: pd.DataFrame
    labels: np.ndarray  # (N,) int64 in {0, 1}
    availability_mask: np.ndarray  # (N, 3) float32 [patient, blood, ecg]
    blood_features: np.ndarray  # (N, blood_dim) float32
    ecg_signals: Optional[np.ndarray]  # (N, n_leads, 1000) float32 or None
    data_mode: str
    available_modalities: List[str]
    strat_folds: Optional[np.ndarray] = None  # e.g., PTB-XL official folds 1..10
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.labels)

    def summary(self) -> Dict[str, Any]:
        mask_counts: Dict[str, int] = {}
        for m in self.availability_mask:
            key = f"{int(m[0])},{int(m[1])},{int(m[2])}"
            mask_counts[key] = mask_counts.get(key, 0) + 1
        cohort_counts = pd.Series(self.cohorts).value_counts().to_dict()
        return {
            "data_mode": self.data_mode,
            "n_patients": int(len(self.labels)),
            "n_positive": int((self.labels == 1).sum()),
            "prevalence": round(float(self.labels.mean()), 4) if len(self.labels) else 0.0,
            "available_modalities": self.available_modalities,
            "natural_mask_counts": mask_counts,
            "cohort_counts": {str(k): int(v) for k, v in cohort_counts.items()},
            "has_ecg_array": self.ecg_signals is not None,
            "ecg_shape": list(self.ecg_signals.shape) if self.ecg_signals is not None else None,
            **self.metadata,
        }


def build_tabular_splits_no_leak(
    raw_df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    numeric_cols: Sequence[str] = NUMERIC,
    categorical_cols: Sequence[str] = CATEGORICAL,
    add_missing_indicators: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    """
    Build standardized tabular matrices strictly fitting imputers & scaler on `train_idx`.
    When `add_missing_indicators=True`, appends binary `*_missing` flags for columns that
    have real hospital missingness in the training set so the encoder can learn informative
    missingness (e.g., `ca` and `thal` are frequently unordered in Hungarian/Switzerland/VA).
    """
    df = raw_df.copy().replace(["?", "-9", "-9.0"], np.nan)
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in categorical_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    num_medians: Dict[str, float] = {}
    cat_modes: Dict[str, float] = {}
    miss_cols: List[str] = []

    train_df = df.iloc[train_idx]
    for col in numeric_cols:
        if col not in df.columns:
            continue
        if add_missing_indicators and (df[col].isna().any()):
            miss_cols.append(col)
        s = train_df[col].dropna()
        num_medians[col] = float(s.median()) if not s.empty else float(DEFAULT_NUMERIC_IMPUTE.get(col, 0.0))

    for col in categorical_cols:
        if col not in df.columns:
            continue
        if add_missing_indicators and (df[col].isna().any()):
            miss_cols.append(col)
        s = train_df[col].dropna()
        cat_modes[col] = float(s.mode().iloc[0]) if not s.empty else float(DEFAULT_CATEGORICAL_IMPUTE.get(col, 0.0))

    def _transform_subset(indices: np.ndarray, fit_scaler: Optional[StandardScaler] = None):
        sub = df.iloc[indices]
        feats: List[np.ndarray] = []
        names: List[str] = []

        # Missingness indicators BEFORE imputation (natural hospital unordered-test mask)
        miss_arrays = []
        for col in miss_cols:
            miss_arrays.append(sub[col].isna().astype(np.float32).values.reshape(-1, 1))
            names.append(f"{col}_missing")

        # Numeric block
        num_present = [c for c in numeric_cols if c in df.columns]
        num_mat = np.column_stack([
            sub[c].fillna(num_medians[c]).values.astype(np.float32) for c in num_present
        ])
        if fit_scaler is None:
            fit_scaler = StandardScaler().fit(num_mat)
        num_scaled = fit_scaler.transform(num_mat).astype(np.float32)
        feats.append(num_scaled)
        names_num = list(num_present)

        # Categorical one-hot block (drop first level for reference coding)
        cat_arrays = []
        names_cat = []
        for col in categorical_cols:
            if col not in df.columns:
                continue
            filled = sub[col].fillna(cat_modes[col]).values.astype(np.float32)
            levels = KNOWN_CATEGORICAL_VALUES.get(col)
            if levels is None:
                unique_lvls = sorted(train_df[col].dropna().unique().tolist())
                levels = [str(v) for v in unique_lvls]
            for lvl in levels[1:]:
                cat_arrays.append((filled == float(lvl)).astype(np.float32).reshape(-1, 1))
                names_cat.append(f"{col}_{lvl}")

        parts = [num_scaled] + cat_arrays + miss_arrays
        feature_names = names_num + names_cat + names
        return np.hstack(parts).astype(np.float32), fit_scaler, feature_names

    X_train, scaler, feature_names = _transform_subset(train_idx, fit_scaler=None)
    X_val, _, _ = _transform_subset(val_idx, fit_scaler=scaler)
    X_test, _, _ = _transform_subset(test_idx, fit_scaler=scaler)

    prep_state = {
        "scaler": scaler,
        "num_medians": num_medians,
        "cat_modes": cat_modes,
        "missing_indicator_cols": miss_cols,
        "feature_names": feature_names,
    }
    return X_train, X_val, X_test, feature_names, prep_state


def load_uci_multicohort(
    csv_path: Path | str = UCI_MULTICOHORT_PATH,
    cohorts: Optional[Sequence[str]] = None,
) -> RealCohortBundle:
    """
    Load the real 4-cohort UCI Heart Disease dataset (~920 patients across 4 hospitals).
    Honesty guarantee:
      - `availability_mask` is `[1, 0, 0]` (patient tabular only).
      - No synthetic blood or ECG data is generated.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Multi-cohort UCI file not found at {path}. Run `python scripts/download_uci_multicohort.py` first."
        )
    df = pd.read_csv(path)
    df = df.replace(["?", "-9", "-9.0"], np.nan)
    if "chol" in df.columns:
        df["chol"] = pd.to_numeric(df["chol"], errors="coerce")
        df.loc[df["chol"] <= 0, "chol"] = np.nan
    if "trestbps" in df.columns:
        df["trestbps"] = pd.to_numeric(df["trestbps"], errors="coerce")
        df.loc[df["trestbps"] <= 0, "trestbps"] = np.nan

    if "cohort" not in df.columns:
        df["cohort"] = "cleveland"
    if "patient_id" not in df.columns:
        df["patient_id"] = [f"{c}_{i:04d}" for i, c in enumerate(df["cohort"])]

    if cohorts is not None:
        wanted = {c.lower() for c in cohorts}
        df = df[df["cohort"].str.lower().isin(wanted)].reset_index(drop=True)

    y = (pd.to_numeric(df["target"], errors="coerce").fillna(0) > 0).astype(np.int64).values
    n = len(df)

    # Natural missingness mask: only tabular patient data exists in UCI Heart Disease.
    avail_mask = np.zeros((n, 3), dtype=np.float32)
    avail_mask[:, 0] = 1.0

    # Zero placeholders for genuinely absent modalities (never synthesized from y).
    blood_zeros = np.zeros((n, len(BLOOD_ANALYTES)), dtype=np.float32)

    missing_by_col = {
        col: round(float(df[col].isna().mean() * 100.0), 2)
        for col in NUMERIC + CATEGORICAL
        if col in df.columns
    }
    missing_by_cohort = {
        str(coh): round(float(g[NUMERIC + CATEGORICAL].isna().mean().mean() * 100.0), 2)
        for coh, g in df.groupby("cohort")
    }

    return RealCohortBundle(
        patient_ids=df["patient_id"].astype(str).values,
        cohorts=df["cohort"].astype(str).values,
        raw_df=df.reset_index(drop=True),
        labels=y,
        availability_mask=avail_mask,
        blood_features=blood_zeros,
        ecg_signals=None,
        data_mode="uci_multicohort_real_tabular",
        available_modalities=["patient"],
        metadata={
            "missing_pct_by_col": missing_by_col,
            "avg_missing_pct_by_cohort": missing_by_cohort,
            "caveat": (
                "100% real patient records across 4 hospitals (Cleveland, Hungarian, "
                "Switzerland, VA Long Beach). No synthetic blood/ECG modalities generated."
            ),
        },
    )


def _resample_or_pad_multilead(sig: np.ndarray, orig_fs: int, target_fs: int = SAMPLING_RATE, target_len: int = TARGET_LENGTH) -> np.ndarray:
    """Standardize multi-lead ECG to shape (12, target_len) float32 with per-lead z-score."""
    arr = np.asarray(sig, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    # WFDB commonly returns (samples, leads); transpose if time axis is dim 0
    if arr.shape[0] > arr.shape[1] and arr.shape[1] <= 16:
        arr = arr.T

    if orig_fs != target_fs and orig_fs > 0:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(target_fs), int(orig_fs))
        arr = resample_poly(arr, int(target_fs) // g, int(orig_fs) // g, axis=1).astype(np.float32)

    n_leads, n_samples = arr.shape
    out = np.zeros((12, target_len), dtype=np.float32)
    leads_to_copy = min(n_leads, 12)
    for l_idx in range(leads_to_copy):
        lead = np.nan_to_num(arr[l_idx], nan=0.0, posinf=0.0, neginf=0.0)
        if len(lead) >= target_len:
            lead = lead[:target_len]
        else:
            lead = np.pad(lead, (0, target_len - len(lead)), mode="constant")
        std = float(lead.std())
        out[l_idx] = (lead - float(lead.mean())) / std if std > 1e-6 else (lead - float(lead.mean()))
    return out


def load_ptbxl_cohort(
    ptbxl_dir: Path | str,
    use_high_res: bool = False,
    positive_superclasses: Sequence[str] = ("MI", "STTC"),
    max_records: Optional[int] = None,
    db_filename: Optional[str] = None,
) -> RealCohortBundle:
    """
    Load real 2-modality PTB-XL dataset (Patient Metadata + Real 12-Lead ECG).
    Requires PhysioNet open-access download (no credentialing needed):
      https://physionet.org/content/ptb-xl/1.0.3/

    Expected files inside `ptbxl_dir`:
      - `ptbxl_database.csv` (or `ptbxl_database_subset.csv` if downloaded via subset script)
      - `scp_statements.csv`
      - `records100/...` (or `records500/...` when `use_high_res=True`)

    Honesty guarantee:
      - Blood modality is NOT fabricated; mask is `[1, 0, 1]` when ECG loads cleanly,
        or `[1, 0, 0]` if the waveform file is missing/unreadable.
    """
    import ast
    import wfdb

    root = Path(ptbxl_dir)
    if db_filename is not None:
        db_path = root / db_filename
    elif (root / "ptbxl_database_subset.csv").exists():
        db_path = root / "ptbxl_database_subset.csv"
    else:
        db_path = root / "ptbxl_database.csv"
    scp_path = root / "scp_statements.csv"
    if not db_path.exists() or not scp_path.exists():
        raise FileNotFoundError(
            f"PTB-XL metadata files missing under {root}. Expected {db_path.name} and scp_statements.csv."
        )

    df = pd.read_csv(db_path)
    scp_df = pd.read_csv(scp_path, index_col=0)
    scp_df = scp_df[scp_df.diagnostic == 1]

    def _agg_superclasses(raw_dict: str) -> List[str]:
        parsed = ast.literal_eval(raw_dict)
        return sorted({scp_df.loc[k].diagnostic_class for k in parsed.keys() if k in scp_df.index})

    df["superclasses"] = df["scp_codes"].apply(_agg_superclasses)
    pos_set = set(positive_superclasses)
    df["target"] = df["superclasses"].apply(
        lambda sc: 1 if any(c in pos_set for c in sc) else (0 if "NORM" in sc else -1)
    )
    # Keep unambiguous NORM (0) vs positive_superclasses (1)
    df = df[df["target"] >= 0].reset_index(drop=True)
    if max_records is not None:
        df = df.iloc[:max_records].reset_index(drop=True)

    # Normalize metadata column names for downstream fairness reporting
    df["age"] = pd.to_numeric(df["age"], errors="coerce").clip(upper=95.0)
    df["sex"] = pd.to_numeric(df["sex"], errors="coerce")  # PTB-XL: 0=male, 1=female -> remap to UCI (1=male, 0=female)
    df["sex"] = df["sex"].map({0.0: 1.0, 1.0: 0.0})
    df["height"] = pd.to_numeric(df.get("height"), errors="coerce")
    df["weight"] = pd.to_numeric(df.get("weight"), errors="coerce")

    n = len(df)
    ecg_col = "filename_hr" if use_high_res else "filename_lr"
    fs = 500 if use_high_res else 100
    ecgs = np.zeros((n, 12, TARGET_LENGTH), dtype=np.float32)
    avail_mask = np.zeros((n, 3), dtype=np.float32)
    avail_mask[:, 0] = 1.0  # Patient metadata present

    loaded_ecg = 0
    for i, rel_path in enumerate(df[ecg_col].astype(str)):
        rec_path = root / rel_path
        try:
            sig, fields = wfdb.rdsamp(str(rec_path))
            orig_fs = int(fields.get("fs", fs))
            ecgs[i] = _resample_or_pad_multilead(sig, orig_fs=orig_fs, target_fs=SAMPLING_RATE, target_len=TARGET_LENGTH)
            avail_mask[i, 2] = 1.0
            loaded_ecg += 1
        except Exception:
            avail_mask[i, 2] = 0.0

    return RealCohortBundle(
        patient_ids=df["patient_id"].astype(str).values,
        cohorts=np.full(n, "ptbxl", dtype=object),
        raw_df=df,
        labels=df["target"].astype(np.int64).values,
        availability_mask=avail_mask,
        blood_features=np.zeros((n, len(BLOOD_ANALYTES)), dtype=np.float32),
        ecg_signals=ecgs,
        data_mode="ptbxl_real_2modality",
        available_modalities=["patient", "ecg"],
        strat_folds=df["strat_fold"].astype(np.int64).values if "strat_fold" in df.columns else None,
        metadata={
            "positive_superclasses": list(positive_superclasses),
            "loaded_ecg_count": int(loaded_ecg),
            "caveat": "Real 2-modality benchmark (Patient metadata + 12-lead ECG). No blood labs fabricated.",
        },
    )


def load_mimic_iv_cohort(
    mimic_hosp_dir: Path | str,
    mimic_ecg_dir: Optional[Path | str] = None,
    lab_itemids: Optional[Dict[str, List[int]]] = None,
    icd_prefixes: Sequence[str] = DEFAULT_CAD_ICD_PREFIXES,
    ecg_window_hours: int = 48,
    max_admissions: Optional[int] = None,
) -> RealCohortBundle:
    """
    Join real patient-matched MIMIC-IV tables (+ optional MIMIC-IV-ECG waveforms)
    strictly by `subject_id` / `hadm_id` with natural missingness masks `[a_P, a_B, a_E]`.

    Expected files inside `mimic_hosp_dir`:
      - `patients.csv` or `patients.csv.gz`
      - `admissions.csv` or `admissions.csv.gz`
      - `diagnoses_icd.csv` or `diagnoses_icd.csv.gz`
      - `labevents.csv` or `labevents.csv.gz` (optional; if missing, blood mask = 0)
    Optional `mimic_ecg_dir`:
      - `record_list.csv` (from MIMIC-IV-ECG) + WFDB waveform paths.
    """
    hosp = Path(mimic_hosp_dir)
    itemids_map = lab_itemids or MIMIC_DEFAULT_LAB_ITEMIDS

    def _read_table(stem: str, usecols: Optional[List[str]] = None) -> pd.DataFrame:
        for ext in (".csv.gz", ".csv"):
            p = hosp / f"{stem}{ext}"
            if p.exists():
                return pd.read_csv(p, usecols=usecols, low_memory=False)
        raise FileNotFoundError(f"Expected {stem}.csv(.gz) in {hosp}")

    patients = _read_table("patients", usecols=["subject_id", "gender", "anchor_age"])
    admissions = _read_table("admissions", usecols=["subject_id", "hadm_id", "admittime", "dischtime"])
    diagnoses = _read_table("diagnoses_icd", usecols=["subject_id", "hadm_id", "icd_code"])

    admissions["admittime"] = pd.to_datetime(admissions["admittime"], errors="coerce")
    if max_admissions is not None:
        admissions = admissions.iloc[:max_admissions].copy()

    # Endpoint: 1 if admission carries any ischemic/coronary ICD prefix
    icd_upper = diagnoses["icd_code"].astype(str).str.upper()
    pos_mask = np.zeros(len(diagnoses), dtype=bool)
    for pref in icd_prefixes:
        pos_mask |= icd_upper.str.startswith(pref.upper())
    pos_hadms = set(diagnoses.loc[pos_mask, "hadm_id"].dropna().unique())

    cohort_df = admissions.merge(patients, on="subject_id", how="inner")
    cohort_df["age"] = pd.to_numeric(cohort_df["anchor_age"], errors="coerce")
    cohort_df["sex"] = cohort_df["gender"].astype(str).str.upper().map({"M": 1.0, "F": 0.0})
    cohort_df["target"] = cohort_df["hadm_id"].isin(pos_hadms).astype(np.int64)
    cohort_df["patient_id"] = cohort_df["subject_id"].astype(str)
    cohort_df = cohort_df.reset_index(drop=True)

    n = len(cohort_df)
    avail_mask = np.zeros((n, 3), dtype=np.float32)
    avail_mask[:, 0] = 1.0  # Demographics/admission always present

    # --- Blood Lab Join (natural missingness: only set a_B=1 when >=1 analyte exists) ---
    blood_dim = len(BLOOD_ANALYTES)
    blood_mat = np.zeros((n, blood_dim), dtype=np.float32)
    has_labs = any((hosp / f"labevents{ext}").exists() for ext in (".csv.gz", ".csv"))
    if has_labs:
        itemid_to_analyte: Dict[int, str] = {}
        for analyte, ids in itemids_map.items():
            if analyte in BLOOD_ANALYTES:
                for iid in ids:
                    itemid_to_analyte[int(iid)] = analyte

        hadm_set = set(cohort_df["hadm_id"].dropna().unique())
        # Chunked read keeps memory bounded on full MIMIC-IV labevents.csv.gz
        lab_records: Dict[Any, Dict[str, float]] = {}
        for ext in (".csv.gz", ".csv"):
            p = hosp / f"labevents{ext}"
            if p.exists():
                for chunk in pd.read_csv(p, usecols=["hadm_id", "itemid", "valuenum"], chunksize=250_000):
                    sub = chunk[chunk["hadm_id"].isin(hadm_set) & chunk["itemid"].isin(itemid_to_analyte.keys())]
                    sub = sub.dropna(subset=["valuenum"])
                    for row in sub.itertuples(index=False):
                        analyte = itemid_to_analyte[int(row.itemid)]
                        d = lab_records.setdefault(row.hadm_id, {})
                        d.setdefault(analyte, float(row.valuenum))
                break

        for i, hadm in enumerate(cohort_df["hadm_id"]):
            panel = lab_records.get(hadm)
            if panel:
                vec, b_avail = build_blood_vector(panel)
                blood_mat[i] = vec[0]
                avail_mask[i, 1] = 1.0 if b_avail else 0.0

    # --- Optional MIMIC-IV-ECG Join (strictly within `ecg_window_hours` of admittime) ---
    ecgs: Optional[np.ndarray] = None
    if mimic_ecg_dir is not None:
        import wfdb

        ecg_root = Path(mimic_ecg_dir)
        rec_list_path = ecg_root / "record_list.csv"
        if rec_list_path.exists():
            rec_df = pd.read_csv(rec_list_path, usecols=["subject_id", "ecg_time", "path"])
            rec_df["ecg_time"] = pd.to_datetime(rec_df["ecg_time"], errors="coerce")
            rec_by_subj = {sid: g for sid, g in rec_df.groupby("subject_id")}
            ecgs = np.zeros((n, 12, TARGET_LENGTH), dtype=np.float32)

            for i, row in cohort_df.iterrows():
                cand = rec_by_subj.get(row["subject_id"])
                if cand is None or pd.isna(row["admittime"]):
                    continue
                delta_h = (cand["ecg_time"] - row["admittime"]).abs().dt.total_seconds() / 3600.0
                within = cand.loc[delta_h <= ecg_window_hours]
                if within.empty:
                    continue
                best_path = ecg_root / str(within.iloc[delta_h.loc[within.index].argmin()]["path"])
                try:
                    sig, fields = wfdb.rdsamp(str(best_path))
                    ecgs[i] = _resample_or_pad_multilead(sig, orig_fs=int(fields.get("fs", 500)))
                    avail_mask[i, 2] = 1.0
                except Exception:
                    continue

    avail_names = ["patient"]
    if (avail_mask[:, 1] > 0).any():
        avail_names.append("blood")
    if (avail_mask[:, 2] > 0).any():
        avail_names.append("ecg")

    return RealCohortBundle(
        patient_ids=cohort_df["patient_id"].values,
        cohorts=np.full(n, "mimic-iv", dtype=object),
        raw_df=cohort_df,
        labels=cohort_df["target"].values,
        availability_mask=avail_mask,
        blood_features=blood_mat,
        ecg_signals=ecgs,
        data_mode="mimic_iv_real_3modality" if len(avail_names) == 3 else f"mimic_iv_real_{len(avail_names)}modality",
        available_modalities=avail_names,
        metadata={
            "icd_prefixes": list(icd_prefixes),
            "ecg_window_hours": ecg_window_hours,
            "caveat": "Joined strictly by subject_id/hadm_id with natural unordered-test missingness masks.",
        },
    )


def get_cross_hospital_splits(
    cohorts: np.ndarray,
    train_cohorts: Sequence[str],
    test_cohorts: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return integer index arrays for cross-hospital external validation."""
    coh_lower = np.array([str(c).lower() for c in cohorts])
    tr_set = {c.lower() for c in train_cohorts}
    te_set = {c.lower() for c in test_cohorts}
    overlap = tr_set & te_set
    if overlap:
        raise ValueError(f"Train and test cohorts overlap: {sorted(overlap)}")
    train_idx = np.where(np.isin(coh_lower, list(tr_set)))[0]
    test_idx = np.where(np.isin(coh_lower, list(te_set)))[0]
    return train_idx, test_idx
