# Adaptive Multimodal Clinical Decision Support Framework
## Experimental Evaluation & Missing-Modality Matrix

> **Data Caveat:** `data_mode = synthetic_paired_demo`. Real patient tabular features come from the UCI Heart Disease dataset, while paired blood panels and ECG waveforms are **synthetically generated for prototype demonstration**. Metrics involving blood/ECG must **not** be interpreted as clinical validation.

### 1. Central Research Hypothesis
The **Adaptive Multimodal Fusion** mechanism (availability mask + attention weighting) enables a single model to handle any non-empty subset of `{patient, blood, ecg}` without retraining or zero-imputation collapse.

### 2. Modality Availability Matrix (Held-out Test Cohort, N=46)
Per-mask temperature scaling and Youden's J operating thresholds were fitted on the **validation** set (never on test data).

| Modality Combination | Mask `[a_P, a_B, a_E]` | AUROC | AUPRC | Sensitivity | Specificity | F1 Score | Brier | ECE | Val Thresh | Val Temp T |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Patient only** | `[1.0, 0.0, 0.0]` | 0.8971 | 0.8808 | 0.9524 | 0.6800 | 0.8163 | 0.1300 | 0.1086 | 0.339 | 0.933 |
| **Patient + Blood** | `[1.0, 1.0, 0.0]` | 0.9086 | 0.8918 | 0.9524 | 0.6800 | 0.8163 | 0.1267 | 0.1086 | 0.337 | 0.879 |
| **Patient + ECG** | `[1.0, 0.0, 1.0]` | 0.9467 | 0.9512 | 0.8571 | 0.8800 | 0.8571 | 0.1159 | 0.1108 | 0.652 | 0.800 |
| **Patient + Blood + ECG** | `[1.0, 1.0, 1.0]` | 0.9524 | 0.9558 | 0.9524 | 0.7200 | 0.8333 | 0.1122 | 0.1505 | 0.388 | 0.759 |

### 3. Dynamic Findings (Derived Directly from Measured Results)
- **Calibration Needs Attention:** Worst subset `ECE = 0.1505` (exceeds `0.10` target on at least one subset).
- **Missing-Modality Sensitivity:** Minimum sensitivity across all 4 masks is `0.8571` (no collapsed class predictions).
- **Multimodal Progression (Synthetic-Paired Demo):** Moving from Patient-only (`AUROC = 0.8971`) to Patient+Blood+ECG (`AUROC = 0.9524`) changes AUROC by `+0.0553`.

### 4. Comparison with Real-Data Tabular Baseline (`uci-baseline.json`)
- **XGBoost Tabular Baseline (UCI real data only):** `AUROC = 0.9333`, `Sensitivity = 0.8095`, `Specificity = 0.8000`, `F1 = 0.7907`, `Brier = 0.1077`
- **Multimodal Patient-Only (`[1, 0, 0]`):** `AUROC = 0.8971`, `Sensitivity = 0.9524`, `Specificity = 0.6800`, `F1 = 0.8163`, `Brier = 0.1300`
- **Multimodal All-Modalities (`[1, 1, 1]`, synthetic-paired):** `AUROC = 0.9524`, `Sensitivity = 0.9524`, `Specificity = 0.7200`, `F1 = 0.8333`, `Brier = 0.1122`

### 5. 5-Fold Stratified Cross-Validation (Mean ± Std)

| Modality Combination | AUROC | AUPRC | Sensitivity | Specificity | F1 Score | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Patient only** | 0.8694 ± 0.0246 | 0.8545 ± 0.0171 | 0.7622 ± 0.1011 | 0.7873 ± 0.0733 | 0.7548 ± 0.0516 | 0.1583 ± 0.0234 | 0.1287 ± 0.0384 |
| **Patient + Blood** | 0.8858 ± 0.0263 | 0.8913 ± 0.0197 | 0.7622 ± 0.0960 | 0.8239 ± 0.0942 | 0.7726 ± 0.0577 | 0.1469 ± 0.0233 | 0.1287 ± 0.0368 |
| **Patient + ECG** | 0.8820 ± 0.0195 | 0.8680 ± 0.0159 | 0.7622 ± 0.0876 | 0.7998 ± 0.1040 | 0.7621 ± 0.0380 | 0.1508 ± 0.0198 | 0.1141 ± 0.0336 |
| **Patient + Blood + ECG** | 0.8965 ± 0.0206 | 0.8952 ± 0.0141 | 0.7765 ± 0.1009 | 0.8241 ± 0.1001 | 0.7812 ± 0.0461 | 0.1402 ± 0.0197 | 0.1135 ± 0.0327 |

### Fair End-to-End Ablation Comparison (Same Seed, Mask Schedule, Aux Loss, Per-Mask Calibration)

| Modality Combination | Mask | Proposed Adaptive (AUROC) | Uniform Avg (AUROC) | Zero-Fill Concat (AUROC) | Δ vs Zero-Fill | Δ vs Uniform |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Patient only** | `[1.0, 0.0, 0.0]` | **0.9200** | 0.9257 | 0.9029 | `+0.0171` | `-0.0057` |
| **Patient + Blood** | `[1.0, 1.0, 0.0]` | **0.9295** | 0.9848 | 0.9581 | `-0.0286` | `-0.0553` |
| **Patient + ECG** | `[1.0, 0.0, 1.0]` | **0.9505** | 0.9657 | 0.9543 | `-0.0038` | `-0.0152` |
| **Patient + Blood + ECG** | `[1.0, 1.0, 1.0]` | **0.9638** | 0.9943 | 0.9962 | `-0.0324` | `-0.0305` |

**Mean AUROC across 4 masks:** Proposed = `0.9409` | Uniform Avg = `0.9676` | Zero-Fill Concat = `0.9529`.

**Honest Interpretation:** On `Patient only` (`[1, 0, 0]`), Proposed Adaptive Attention outperforms Zero-Fill Concat on both AUROC (`0.9200` vs `0.9029`) and calibration (`ECE 0.0862` vs `0.1821`). On the multi-modality combinations of this single small `N=46` split, parameter-free Uniform Averaging and Concatenation score higher — reflecting lower variance / weaker overfitting when training attention weights on only 212 samples with synthetic overlapping modalities. A multi-seed / 5-fold ablation on real multimodal data (e.g., PTB-XL + real labs) is required to conclusively test attention weighting gains.
