# Real Multi-Cohort Evaluation (Path A + Path B Upgrades)

> **Data Integrity:** `data_mode = uci_multicohort_real_tabular` — **100% real patient records** across 4 hospitals (**N = 920**, prevalence `55.3%`). **Zero synthetic blood/ECG labels** are generated. Existing production artifacts (`models/artifacts/fusion_model.pt`) and the live backend API remain untouched.

## 1. Real 4-Cohort Dataset Summary
| Cohort | Patients | Avg Missingness (%) |
| :--- | :---: | :---: |
| **cleveland** | 303 | 0.1% |
| **hungarian** | 294 | 20.5% |
| **switzerland** | 123 | 24.8% |
| **va** | 200 | 28.8% |

To evaluate all 4 fusion architectures honestly under **natural hospital missingness** (without fabricating blood/ECG), real features are split into two non-overlapping clinical views:
- **View A (Intake/History — always available):** `age`, `sex`, `cp`, `trestbps`, `fbs`, `exang`
- **View B (Diagnostic/Lab Workup — genuinely missing across hospitals):** `chol`, `thalach`, `oldpeak`, `restecg`, `slope`, `ca`, `thal` (`a_B = 1` recorded in **835/920** patients = `90.8%`)

## 2. Multi-Seed × 5-Fold Stratified CV (25 runs/model)
| Model / Fusion Mechanism | AUROC | AUPRC | Sensitivity | Specificity | F1 | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ADME V2 — Adaptive Attention** | 0.8848 ± 0.0244 | 0.8901 ± 0.0283 | 0.8290 ± 0.0589 | 0.7926 ± 0.0573 | 0.8298 ± 0.0304 | 0.1375 ± 0.0184 | 0.0738 ± 0.0164 |
| **ADME V2 — Quality-Gated / Entropy** | 0.8828 ± 0.0268 | 0.8822 ± 0.0379 | 0.8349 ± 0.0574 | 0.7897 ± 0.0547 | 0.8323 ± 0.0322 | 0.1367 ± 0.0190 | 0.0681 ± 0.0189 |
| **ADME V2 — Uniform Average** | 0.8867 ± 0.0235 | 0.8900 ± 0.0282 | 0.8314 ± 0.0523 | 0.8034 ± 0.0431 | 0.8349 ± 0.0306 | 0.1354 ± 0.0166 | 0.0701 ± 0.0207 |
| **ADME V2 — Zero-Fill Concat** | 0.8841 ± 0.0262 | 0.8833 ± 0.0315 | 0.8369 ± 0.0611 | 0.7942 ± 0.0521 | 0.8348 ± 0.0314 | 0.1377 ± 0.0183 | 0.0715 ± 0.0161 |
| **XGBoost Baseline (full tabular)** | 0.8857 ± 0.0214 | 0.8904 ± 0.0243 | 0.8157 ± 0.0624 | 0.8039 ± 0.0547 | 0.8255 ± 0.0289 | 0.1345 ± 0.0150 | 0.0678 ± 0.0174 |
| **Logistic Regression (full tabular)** | 0.9005 ± 0.0197 | 0.9077 ± 0.0240 | 0.8188 ± 0.0612 | 0.8190 ± 0.0551 | 0.8326 ± 0.0288 | 0.1254 ± 0.0144 | 0.0601 ± 0.0146 |

## 3. Calibration, Threshold Stability & Conformal Uncertainty
### Nested Calibration Comparison (ADME V2 Adaptive)
| Method | AUROC | Brier | ECE | F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Temperature Scaling** | 0.8848 ± 0.0244 | 0.1375 ± 0.0184 | 0.0738 ± 0.0164 | 0.8298 ± 0.0304 |
| **Isotonic Regression** | 0.8757 ± 0.0247 | 0.1383 ± 0.0182 | 0.0662 ± 0.0219 | 0.8248 ± 0.0347 |
| **Platt Scaling** | 0.8848 ± 0.0244 | 0.1369 ± 0.0181 | 0.0720 ± 0.0186 | 0.8302 ± 0.0307 |

- **Threshold Stability (ADME V2 Adaptive):** Bootstrap-shrunk Youden std = `0.0926` (range `[0.3587, 0.6618]`) vs. naive Youden std = `0.1134` (range `[0.3082, 0.693]`).
- **Split Conformal Prediction (`α = 0.10`, target coverage ≥ 90%):**
  - Empirical coverage: `0.9159 ± 0.0230`
  - Uncertain set rate (`{0,1}` → clinician review): `28.0%`
  - Singleton accuracy (confident `Low`/`High` calls): `0.8832 ± 0.0272`
  - Mean set size: `1.2804`
- **Epistemic Certainty vs. Legacy Heuristic Entropy (`r` with prediction correctness):**
  - 5-head Deep Ensemble + MC-Dropout (`-std`): `+0.3242 ± 0.0712`
  - Legacy heuristic `0.50 + 0.48(1 - H(p))`: `+0.3258 ± 0.0774`

## 4. Cross-Hospital External Validation
### Cleveland + Hungarian (n=597) → Switzerland + VA Long Beach (n=323)
| Model | AUROC | AUPRC | Sensitivity | Specificity | F1 | Brier | ECE | Thresh |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ADME V2 Adaptive** | 0.7074 | 0.9056 | 0.7348 | 0.5593 | 0.8017 | 0.1970 | 0.1887 | 0.558 |
| **XGBoost Baseline** | 0.7173 | 0.9037 | 0.7045 | 0.5932 | 0.7848 | 0.2240 | 0.2537 | 0.421 |

### Leave-One-Hospital-Out (LOHO) — ADME V2 Adaptive
| Held-Out Hospital | n | Prevalence | View B Avail (%) | AUROC | Sens | Spec | F1 | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **cleveland** | 303 | 45.9% | 100.0% | 0.8382 | 0.7626 | 0.7439 | 0.7387 | 0.0608 |
| **hungarian** | 294 | 36.0% | 94.2% | 0.8802 | 0.6792 | 0.8830 | 0.7200 | 0.0683 |
| **switzerland** | 123 | 93.5% | 94.3% | 0.6728 | 0.6261 | 0.6250 | 0.7579 | 0.2882 |
| **va** | 200 | 74.5% | 69.5% | 0.7340 | 0.7517 | 0.6275 | 0.8000 | 0.1180 |

## 5. Subgroup Fairness Audit (Out-of-Fold, N=920, Threshold = `0.443`)
| Subgroup | n | Prevalence | AUROC | Sensitivity | Specificity | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sex: Female** | 194 | 25.8% | 0.8808 | 0.72 | 0.8819 | 0.0832 |
| **Sex: Male** | 726 | 63.2% | 0.8522 | 0.8693 | 0.6966 | 0.0643 |
| **Age: <50** | 292 | 38.0% | 0.8967 | 0.7297 | 0.9116 | 0.0811 |
| **Age: 50-64** | 525 | 62.1% | 0.8479 | 0.8773 | 0.6633 | 0.0534 |
| **Age: >=65** | 103 | 69.9% | 0.8723 | 0.9444 | 0.5161 | 0.1162 |

- **Sex Gaps:** AUROC `0.0286` | Sens `0.1493` | Spec `0.1853` | ECE `0.0189`
- **Age Gaps:** AUROC `0.0488` | Sens `0.2147` | Spec `0.3955` | ECE `0.0628`

## 6. Direct Neural Explainability — Integrated Gradients on ADME V2
*Pure-PyTorch Integrated Gradients (`n_steps = 32`) run directly on ADME's own neural encoders.*

- **View A (`PatientEncoder`)** — mean completeness delta/sample: `0.00046`
  - Top drivers: `sex_1` (1.531), `exang_1` (0.739), `cp_4` (0.661), `fbs_missing` (0.438), `trestbps` (0.223)
- **View B (`BloodEncoder` / Workup)** — mean completeness delta/sample: `0.00415`
  - Top drivers: `thalach` (0.741), `thal_7.0` (0.630), `oldpeak` (0.502), `ca_missing` (0.328), `thal_missing` (0.294)

## 7. Next Step for True 3-Modality Clinical Validation
Use the ready-to-run loaders in `ml/pipelines/real_cohort_loader.py`:
- **Open-access 2-modality (no credentialing):** Download PTB-XL (`1.0.3`) and call `load_ptbxl_cohort(ptbxl_dir)` → real patient metadata + real 12-lead ECG `(N, 12, 1000)` fed directly into `ECGEncoderV2`.
- **Full 3-modality (PhysioNet credentialed):** Place MIMIC-IV `hosp/` + MIMIC-IV-ECG files locally and call `load_mimic_iv_cohort(hosp_dir, ecg_dir)` → real patient-matched demographics, real blood labs, and real 12-lead ECGs with natural missingness masks `[a_P, a_B, a_E]`.
