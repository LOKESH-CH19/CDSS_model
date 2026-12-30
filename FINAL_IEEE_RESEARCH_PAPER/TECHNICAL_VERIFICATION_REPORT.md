# Technical Verification Report (Updated with TPC Upgrade Suite)

## 1. Environment & Verification Commands Executed
- **Python Runtime:** `C:\Users\lokesh\AppData\Local\Programs\Python\Python311\python.exe` (PyTorch 2.6.0+cu124, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6, matplotlib 3.11.2, python-docx 1.2.0, pypdfium2, pytest 9.1.1).
- **Verified Saved Results:** `FINAL_IEEE_RESEARCH_PAPER/tpc_upgrades_results.json` plus all JSONs under `models/research/` and `models/metadata/`.

## 2. Independent Dataset Audit (Verified via pandas)
| Dataset | Rows × Cols | Duplicates | Class Balance | Split Sizes | Patient Overlap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `uci_heart.csv` | 303 × 14 | 0 | 139 pos / 164 neg (45.87%) | 212 / 45 / 46 (seed 42) | N/A |
| `uci_heart_multicohort.csv` | 920 × 16 | — | 509 pos (55.33%) | Clev=303, Hung=294, VA=200, Switz=123 | Distinct cohorts |
| `ptbxl_database.csv` (MI/STTC vs NORM) | 18,845 (of 21,799) | — | 16,519 unique pts (49.69%) | 15,081 / 1,873 / 1,891 | **0 / 0 / 0** |

## 3. Exact Model Parameter Counts & Single-Patient Latency
| Configuration | Params | Checkpoint | CPU (`bs=1`) | CUDA (`bs=1`) | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Legacy v1 (`1L, BN, 1 head, d_P=20`) | 21,474 | — | — | — | — |
| ADME v2 PTB-XL (`12L, GN, 5 heads, d_P=7`) | **24,278** | **119.8 KB** | **1.66 ms** median (2.47 ms p95) | 3.69 ms median (6.78 ms p95) | **9.4 MB** |
| ADME v2 Full Tabular (`d_P=20`) | 25,110 | — | — | — | — |

## 4. Zero-Retraining TPC Diagnostics (`tpc_upgrades_results.json`, Fold 9 → Fold 10, `n = 1,891`)
- **Calibration:** Temperature Scaling (`T = 1.0998`) lowered ECE `0.0267 → 0.0193` (−27.7%), Brier `0.0837 → 0.0830`.
- **Exact DeLong's Tests:**
  - `Meta+12L` vs `Meta-only`: `0.9565` vs `0.7962` (`z = 17.192`, `p = 3.1×10⁻⁶⁶`).
  - `Meta+12L` vs `12L ECG-only`: `0.9565` vs `0.9543` (`z = 2.191`, `p = 0.028`).
  - `12L` vs `6L Limb`: `0.9565` vs `0.9275` (`p = 4.1×10⁻¹⁶`).
  - `12L` vs `Lead I`: `0.9565` vs `0.9073` (`p = 1.2×10⁻²²`).
  - `Lead I` vs `Lead II`: `0.9073` vs `0.8159` (`z = 9.865`, `p = 5.9×10⁻²³`); `Lead V1 = 0.5563` (`p = 2.0×10⁻¹⁹⁰`).
- **Additive Gaussian Noise Stress Test:** AUROC `0.9565 → 0.9439 (σ=1.0) → 0.9155 (σ=2.0)`, while ECE spikes `0.0193 → 0.2559 → 0.4603` and `w_ECG` stays high (`0.850 → 0.881`) — proves explicit signal-quality gating is needed.
- **Mondrian (Age-Stratified) Conformal (`α = 0.10`):** Overall coverage rises `0.8964 → 0.9022` (`3.75%` uncertain, singleton acc `0.8995`); `50–64` rises `0.8633 → 0.8885`. Age-stratified Youden thresholds reduce sensitivity gap `0.2672 → 0.1787` (`≥65` spec `0.8008 → 0.9195`).

## 5. Automated Test Suite Status (LIVE VERIFIED)
- **Unit tests (`tests/unit/`):** **27/27 PASSED** live.
- **FastAPI integration tests (`tests/integration/test_api.py`):** **5/5 PASSED** live in 11.76 s (`test_health_endpoint`, `test_model_info_endpoint`, `test_auth_login`, `test_list_patients`, `test_missing_ecg_adaptive_prediction`).
- **Total:** **32/32 PASSED**.

## 6. Code-vs-Docstring Discrepancies Logged
1. `QualityGatedEntropyFusion.forward()` uses raw `q_logits` directly (not `log(q_m + eps)` written in docstring). Reported accurately in Eq. (2).
2. `train_ptbxl_2modality.py` builds 7 metadata features (`age, height, weight, bmi, sex_male, weight_missing, height_missing`), not `nurse/site/device`.
3. `README.md` Section 3 still displays an older v1.0 synthetic table (`AUROC 1.0000`) — recommended to refresh before sharing the repository publicly.
