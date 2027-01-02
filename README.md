# Adaptive Multimodal Clinical Decision Support Framework for Cardiovascular Risk Assessment

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-EE4C2C.svg)](https://pytorch.org/)
[![React + Vite](https://img.shields.io/badge/React-19-61DAFB.svg)](https://vitejs.dev/)
[![Tests](https://img.shields.io/badge/pytest-34%20passed-brightgreen.svg)]()

> **Final-Year B.Tech Implementation Project**  
> **Safety Boundary:** Educational research prototype only. It is not an FDA/CE-cleared medical device, clinical risk calculator, or autonomous diagnostic system.

---

## 1. Project Overview & Core Contribution

Traditional cardiovascular decision support systems strictly require complete, single-modality patient data and crash or fabricate false values when modalities are absent. 

The core research contribution of this framework is an **Adaptive Multimodal Fusion Mechanism** with an explicit availability mask and attention weighting:

$$F = \frac{\sum_{m} a_m \cdot w_m \cdot E_m}{\sum_{m} a_m \cdot w_m}$$

Where:
- $E_m \in \mathbb{R}^{32}$ is the latent feature embedding from modality encoder $m$ (Patient Demographics/Vitals MLP, Blood Report OCR MLP, 1D-CNN ECG Waveform).
- $a_m \in \{0, 1\}$ is the dynamic modality availability mask.
- $w_m$ is the learned attention weight computed over available modalities.
- When an input modality (e.g. raw ECG) is absent ($a_{\text{ECG}} = 0$), its contribution to both numerator and denominator is mathematically zero, allowing the single model to **degrade gracefully** without retraining, failing, or requiring biased zero-imputation.

---

## 2. System Architecture

```text
Patient / Doctor
       │
Web Dashboard (React + TypeScript + Vite + Recharts)
       │ HTTPS / REST (JWT Bearer)
FastAPI Backend (Pydantic v2 + SQLAlchemy 2.0 Async)
       │
Input Validation & Modality Router
       ├─► Patient Pipeline (Standard Scaling, Median/Mode Impute) ──► Patient Encoder (MLP 20→64→32)  ──┐
       ├─► Blood OCR Pipeline (PDF text + OCR fallback, regex)      ──► Blood Encoder (MLP 7→32→32)     ──┼─► Availability Mask [a_P, a_B, a_E]
       └─► ECG Pipeline (100Hz Bandpass, 10s Window, R-peaks)       ──► ECG Encoder (1D-CNN 1→64→32)    ──┘
                                                                                                          │
                                                                    Adaptive Masked Attention Fusion  ◄───┘
                                                                                  │
                                                                    Cardiovascular Risk Head (32→16→1)
                                                                                  │
                                                                    Per-Mask Temperature Scaling (T = 0.76–0.93)
                                                                                  │
                                                ┌─────────────────────────────────┴─────────────────────────────────┐
                                                ▼                                                                   ▼
                                  Calibrated Risk & Dynamic Confidence                            Rule-Based Recommendation Engine
                                                │                                                                   │
                                                └─────────────────────────────────┬─────────────────────────────────┘
                                                                                  ▼
                                                                PostgreSQL / SQLite Database
                                                    (patients, visits, blood_reports, ecg_records, predictions)
```

---

## 3. Modality Availability Matrix (Live Prototype — Synthetic-Paired Demo, Held-out Test `N = 46`)

> **Data Caveat:** `data_mode = synthetic_paired_demo`. Real tabular records come from UCI Cleveland, while paired blood/ECG fixtures are synthesized for end-to-end UI workflow demonstration. For real-patient validation metrics, see **Section 8** below.

| Modality Combination | Availability Mask $[a_P, a_B, a_E]$ | AUROC | AUPRC | Sensitivity | Specificity | F1 Score | Brier | ECE | Val Thresh | Val Temp $T$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Patient only** | `[1.0, 0.0, 0.0]` | 0.8971 | 0.8808 | 0.9524 | 0.6800 | 0.8163 | 0.1300 | 0.1086 | 0.3391 | 0.9327 |
| **Patient + Blood** | `[1.0, 1.0, 0.0]` | 0.9086 | 0.8918 | 0.9524 | 0.6800 | 0.8163 | 0.1267 | 0.1086 | 0.3365 | 0.8794 |
| **Patient + ECG** | `[1.0, 0.0, 1.0]` | 0.9467 | 0.9512 | 0.8571 | 0.8800 | 0.8571 | 0.1159 | 0.1108 | 0.6523 | 0.8003 |
| **Patient + Blood + ECG** | `[1.0, 1.0, 1.0]` | 0.9524 | 0.9558 | 0.9524 | 0.7200 | 0.8333 | 0.1122 | 0.1505 | 0.3884 | 0.7593 |

- **Tabular Baseline (XGBoost, UCI real data):** `AUROC = 0.9333`, `Sensitivity = 0.8095`, `Specificity = 0.8000`, `F1 = 0.7907`, `Brier = 0.1077`.
- **Global Fallback Temperature:** $T = 0.8439$, **Validation ECE:** $0.0908$ (per-mask $T$ and thresholds fitted strictly on validation).
- **5-Fold Stratified CV (mean ± std):** All-3 `AUROC = 0.8965 ± 0.0206`, `F1 = 0.7812 ± 0.0461`, `ECE = 0.1135 ± 0.0327` (see [docs/experiment_results.md](docs/experiment_results.md)).

### 3.1 Multi-Doctor Authentication & Panel Isolation

- **Strict JWT Bearer Auth:** Protected API endpoints require a valid Bearer token (`401 Unauthorized` if missing or expired — no anonymous auto-login fallback).
- **Per-Doctor Workspaces:** Self-registered accounts (`POST /auth/register`) are forced to `role="doctor"` and isolated strictly to their own patient panel (`Patient.created_by == current_user.id`). Cross-doctor record access returns `403 Forbidden`.
- **Demo Onboarding:** Sign in with the pre-seeded account (`doctor@hospital.org` / `doctor123`) **or** register a new doctor account and click **Load 3 Demo Cases** (`POST /patients/seed-demo`) inside your empty panel.
- **Upload & CORS Hardening:** Uploaded files are basename-sanitized and capped at `10 MB`; CORS uses explicit origins from `CORS_ORIGINS` (compatible with credentialed JWT requests).

---

## 4. Repository Structure

```text
cvd-risk-cdss/
├── frontend/                  # React + TypeScript + Vite Dashboard
│   ├── src/views/             # Dashboard, Assessment, RiskResult, Explainability, History, ModelInfo
│   ├── src/components/        # Navbar, badges, charts, modal components
│   ├── src/api.ts             # Typed REST API Client
│   └── package.json
├── backend/                   # FastAPI Backend
│   ├── app/
│   │   ├── routers/           # auth, patients, assessments, blood_report, ecg, risk, model_info
│   │   ├── services/          # inference.py (model manager & prediction orchestrator)
│   │   ├── core/              # security.py (JWT + bcrypt), config.py
│   │   ├── models.py          # SQLAlchemy 2.0 async database models
│   │   ├── schemas.py         # Pydantic v2 validation contracts
│   │   ├── db.py              # SQLite/PostgreSQL engine setup
│   │   └── main.py            # FastAPI entry point
│   ├── requirements.txt
│   └── Dockerfile
├── ml/                        # ML Pipelines & Neural Architectures
│   ├── pipelines/             # patient_pipeline.py, blood_pipeline.py, ecg_pipeline.py
│   ├── models/                # patient_encoder.py, blood_encoder.py, ecg_encoder.py, fusion.py, risk_head.py
│   ├── rules/                 # recommend.py (deterministic clinical suggestions)
│   ├── calibration/           # temp_scale.py (temperature scaling & dynamic confidence)
│   ├── train_baseline.py      # XGBoost tabular comparator training
│   ├── train_fusion.py        # Multimodal training with modality dropout
│   └── evaluate.py            # Evaluation matrix generator
├── models/
│   ├── artifacts/             # baseline_xgb.json, fusion_model.pt, temperature_scaler.pt
│   └── metadata/              # uci-baseline.json, evaluation_matrix.json, fusion_metrics.json
├── datasets/
│   ├── raw/                   # UCI Heart Disease CSV
│   └── synthetic/             # Synthetic blood report PDFs and ECG waveform CSVs
├── tests/
│   ├── unit/                  # test_fusion, test_patient_pipeline, test_blood_pipeline, test_ecg_pipeline, test_recommend
│   └── integration/           # test_api
├── scripts/                   # download_uci.py, gen_sample_reports.py, seed_db.py
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

---

## 5. Quick Start & Setup

### Prerequisites
- Python 3.11+
- Node.js v18+ & npm

### 1. Install Backend & ML Dependencies
```bash
pip install -r backend/requirements.txt
```

### 2. Download UCI Dataset & Train Models
```bash
python scripts/download_uci.py
python ml/train_baseline.py
python ml/train_fusion.py
python ml/evaluate.py
```

### 3. Generate Sample Diagnostic Files & Seed Database
```bash
python scripts/gen_sample_reports.py
python scripts/seed_db.py
```
*Creates default doctor user `doctor@hospital.org` / `doctor123` and pre-configures demo patients.*

### 4. Run Test Suite
```bash
# Run all unit tests (16 tests)
pytest tests/unit -v

# Run backend integration tests (5 tests)
pytest tests/integration -v
```

### 5. Launch Local Dev Servers

**Terminal 1 — Backend:**
```bash
uvicorn backend.app.main:app --reload --port 8000
```
*API interactive documentation available at: `http://localhost:8000/docs`*

**Terminal 2 — Frontend:**
```bash
cd frontend
npm install
npm run dev
```
*Web dashboard available at: `http://localhost:5173`*

---

## 6. Demonstration Walkthrough (Section 28 of Manual)

1. Open `http://localhost:5173`.
2. Observe the **Dashboard Directory** with seeded patients:
   - **Patient A (Robert Chen):** Complete Multimodal Benchmark ($[1, 1, 1]$).
   - **Patient B (Sarah Jenkins):** **The Primary Showcase.** Clinical vitals and blood report present; **ECG is deliberately omitted ($[1, 1, 0]$)**.
3. Click **"Demonstrate Missing-ECG Adaptation"** for Sarah Jenkins.
4. Note the dynamic availability tracker:
   - `Modality 1: Vitals [Active]`
   - `Modality 2: Blood [Extracted]`
   - `Modality 3: ECG [Skipped / Absent]`
5. Click **"Execute Multimodal Prediction (2/3 Modalities)"**.
6. On the **Risk Result Page**, observe:
   - Modalities Row: `Patient ✓`, `Blood ✓`, `ECG ✗`.
   - The model computes calibrated risk and confidence without crashing.
   - Attention weight allocation shows weights redistributed between Patient and Blood.
   - Clinical recommendations explicitly flag: *"ECG not available — ordering a 12-lead ECG may resolve morphological uncertainties."*
7. Return to assessment, click **"1-Click Simulate Synthetic ECG"**, re-run prediction, and verify that all 3 modalities are now combined with updated attention weights!

---

## 7. Ethical, Privacy, and Safety Statement

- **De-identified Data:** This project uses public open-access benchmarks (UCI Cleveland) and synthetic fixtures. No Protected Health Information (PHI) is processed or committed.
- **Educational Prototype:** This tool provides research decision support only. Clinical diagnostic and therapeutic decisions must always be made by a licensed healthcare professional.

---

## 8. Real-Data Research Benchmarks (Path A + Path B Upgrades)

Alongside the live prototype backend (`models/artifacts/fusion_model.pt`), isolated research artifacts under `models/research/` address the synthetic-pairing limitation with **100% real patient data** and **6 engineering upgrades** (`ECGEncoderV2` 12-lead GroupNorm, real patient-linked loaders, 4-way fusion comparison, 5-head ensemble + MC-Dropout & Split Conformal uncertainty, pure-PyTorch Integrated Gradients, and subgroup fairness / external validation):

- **Real 4-Cohort UCI Multi-Hospital (`N = 920`):** [docs/research_real_cohort_results.md](docs/research_real_cohort_results.md)
  - 5 seeds × 5-fold CV, cross-hospital external validation (`Cleveland+Hungarian → Switzerland+VA`), Leave-One-Hospital-Out, subgroup fairness (`sex` & `age`), nested calibration, conformal coverage (`91.6%`), and Integrated Gradients.
- **Real 2-Modality PTB-XL (`N = 1,485` real 12-lead ECGs + patient metadata, zero fake blood):** [docs/ptbxl_real_2modality_results.md](docs/ptbxl_real_2modality_results.md)
  - Official patient-disjoint `strat_fold` split (1–8 train / 9 val / 10 test), `ECGEncoderV2` (`in_channels=12, GroupNorm`):
    - **Metadata only:** `AUROC 0.7607 ± 0.0020`
    - **Adaptive Attention (Meta + 12-Lead ECG):** **`AUROC 0.9753 ± 0.0068`** (learned `0.22 / 0.78` weighting — outperforming Uniform Avg `0.9679`, Zero-Fill Concat `0.9676`, and Quality-Gated `0.9664`), Split Conformal coverage **`93.0%`** (`4.3%` uncertain).
    - **Lead-Dropout Ablation:** [docs/ptbxl_lead_dropout_results.md](docs/ptbxl_lead_dropout_results.md) — adding 25% 1-lead / 15% partial-lead dropout improved **1-lead wearable fallback AUROC from `0.7078` → `0.8872` (`+0.1794`)** and reduced **ECE from `0.4533` → `0.0890`**, while improving 12-lead calibration (`ECE 0.0555`).
- **Full-Scale Clinical PTB-XL v1.0.3 (`N = 18,845` real 12-lead ECGs, `16,519` unique patients, 0 split overlap):** [docs/ptbxl_full_clinical_results.md](docs/ptbxl_full_clinical_results.md)
  - Held-out Fold 10 (`n = 1,891`): **Adaptive Attention Meta + 12-Lead ECG `AUROC 0.9578 ± 0.0012` (95% CI `[0.9479, 0.9642]`)**, **`F1 0.8863 ± 0.0040`**, **`ECE 0.0185 ± 0.0031`** (best val epoch `23/25`, train−val AUROC gap `-0.0275`).
  - **1-Lead wearable fallback:** **`AUROC 0.9105`**, **`ECE 0.0334`**; high-power subgroup fairness (`n = 475–965` per bracket, **ECE `< 0.043` in every sex & age group**); Split Conformal coverage **`89.6%`** (`1.7%` uncertain).
- **Ready-to-Run 3-Modality MIMIC-IV + MIMIC-IV-ECG CLI:** `ml/train_mimic_3modality.py` (joins `subject_id`/`hadm_id` with natural missingness masks once PhysioNet credentialed files are placed locally).

---

## 9. Observed Performance Gaps (from Research Figures) & How to Improve Them

1. **Age `< 50` Sensitivity Dip (`fig4_fairness_leads.png`, PTB-XL `n = 1,891`):**
   - *Observed:* Sensitivity drops to **`0.662`** (Specificity `0.965`) vs. **`0.930`** for Age `≥ 65` — a **26.7 pp sensitivity gap** under a single global threshold (`0.413`), driven by strong prevalence shift (`16.2%` positive in `< 50` vs. `72.6%` in `≥ 65`).
   - *How to improve:* Apply **age-stratified / Equalized-Odds operating thresholds** tuned on validation, or train with **focal / prevalence-balanced loss** when screening younger adults.
2. **Cross-Hospital External Drop (`fig5_uci_loho.png`, UCI Leave-One-Hospital-Out):**
   - *Observed:* `Cleveland` (`AUROC 0.84, ECE 0.06`) and `Hungarian` (`AUROC 0.88, ECE 0.07`) generalize well, but **`Switzerland`** drops to **`AUROC 0.67, ECE 0.29`** and **`VA Long Beach`** to **`AUROC 0.73, ECE 0.12`**.
   - *How to improve:* Add **prior-shift / prevalence recalibration** (EM prior adjustment or target-site temperature scaling), since Switzerland has `93.5%` disease prevalence and severe missingness (`24.8%` overall; `chol` largely absent), and VA has `30.5%` missing View B. Pair with Split Conformal triage so out-of-distribution cases defer to clinician review.
3. **12-Lead vs. 1-Lead Wearable Gap (`fig3_lead_dropout.png`):**
   - *Observed:* Lead-dropout already closed most of the collapse (`AUROC 0.71 → 0.91`, `ECE 0.45 → 0.03` on full PTB-XL), leaving a `~0.05` AUROC gap vs. 12-lead (`0.96`) because inferior/lateral leads (`AVF` 12.2%, `V6` 9.7%, `V5` 8.5%) are absent in single-lead recordings.
   - *How to improve:* Fine-tune with **3-lead / patch-ECG configurations** (I + II + V2/V5) or self-supervised masked lead reconstruction.
4. **Learning Curve Note (`fig2_learning_curve.png`):**
   - `Val AUROC` (`0.9625`) remains above `Train AUROC` (`0.9350`) with `Val Loss` below `Train Loss` — expected because training applies stochastic modality dropout, lead dropout, and encoder dropout while validation evaluates clean 12-lead inputs.
5. **Ablation Parity on Large/Clean Splits:**
   - On full PTB-XL, **Uniform Average** (`0.9587`) slightly edges **Adaptive Attention** (`0.9578`), and on UCI `N = 920` tabular data, **Logistic Regression** (`0.9005`) beats deep fusion (`0.8848`). Frame this transparently: learned attention adds interpretable per-patient weighting and flexible missing-modality routing without retraining.

