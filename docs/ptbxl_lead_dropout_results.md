# Real 2-Modality PTB-XL Evaluation (Patient Metadata + Real 12-Lead ECG + Lead-Dropout (25% 1-lead, 15% partial))

> **Data Integrity:** `data_mode = ptbxl_real_2modality` — **100% real patient-matched 12-lead ECGs** from PhysioNet PTB-XL v1.0.3 (no blood modality fabricated; mask is `[1, 0, 1]` or `[1, 0, 0]`).
> **Endpoint:** Diagnostic superclass `MI` or `STTC` vs `NORM`.
> **Patient-disjoint official split:** Train folds 1–8 (`n = 1184`), Val fold 9 (`n = 153`), Held-out Test fold 10 (`n = 148`), prevalence `47.3%`.

## 1. Multi-Seed Fusion Comparison (3 seeds, `ECGEncoderV2` 12-lead GroupNorm)
| Fusion Mechanism | Modality Subset | AUROC | AUPRC | F1 | Brier | ECE | Attn (Meta / ECG) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adaptive Attention** | Metadata only | 0.7615 ± 0.0048 | 0.7380 ± 0.0036 | 0.6955 ± 0.0133 | 0.2004 ± 0.0018 | 0.0780 ± 0.0133 | 1.00 / 0.00 |
| **Adaptive Attention** | 12-Lead ECG only | 0.9727 ± 0.0047 | 0.9739 ± 0.0033 | 0.9071 ± 0.0107 | 0.0712 ± 0.0077 | 0.0668 ± 0.0047 | 0.00 / 1.00 |
| **Adaptive Attention** | Metadata + 12-Lead ECG | 0.9612 ± 0.0084 | 0.9676 ± 0.0051 | 0.9015 ± 0.0011 | 0.0717 ± 0.0051 | 0.0555 ± 0.0000 | 0.29 / 0.71 |
| **Quality-Gated / Entropy** | Metadata only | 0.7601 ± 0.0035 | 0.7203 ± 0.0029 | 0.6751 ± 0.0034 | 0.2032 ± 0.0014 | 0.0867 ± 0.0084 | 1.00 / 0.00 |
| **Quality-Gated / Entropy** | 12-Lead ECG only | 0.9723 ± 0.0013 | 0.9732 ± 0.0005 | 0.8991 ± 0.0148 | 0.0696 ± 0.0038 | 0.0567 ± 0.0151 | 0.00 / 1.00 |
| **Quality-Gated / Entropy** | Metadata + 12-Lead ECG | 0.9650 ± 0.0062 | 0.9683 ± 0.0029 | 0.8938 ± 0.0071 | 0.0758 ± 0.0038 | 0.0711 ± 0.0109 | 0.28 / 0.72 |
| **Uniform Average** | Metadata only | 0.7589 ± 0.0030 | 0.7258 ± 0.0065 | 0.6874 ± 0.0134 | 0.2018 ± 0.0014 | 0.0953 ± 0.0159 | 1.00 / 0.00 |
| **Uniform Average** | 12-Lead ECG only | 0.9712 ± 0.0107 | 0.9729 ± 0.0078 | 0.9014 ± 0.0178 | 0.0689 ± 0.0108 | 0.0660 ± 0.0070 | 0.00 / 1.00 |
| **Uniform Average** | Metadata + 12-Lead ECG | 0.9610 ± 0.0076 | 0.9648 ± 0.0064 | 0.8907 ± 0.0167 | 0.0763 ± 0.0086 | 0.0506 ± 0.0068 | 0.50 / 0.50 |
| **Zero-Fill Concat** | Metadata only | 0.7594 ± 0.0021 | 0.7250 ± 0.0076 | 0.6874 ± 0.0172 | 0.2045 ± 0.0020 | 0.0749 ± 0.0173 | 1.00 / 0.00 |
| **Zero-Fill Concat** | 12-Lead ECG only | 0.9700 ± 0.0099 | 0.9719 ± 0.0080 | 0.8972 ± 0.0093 | 0.0691 ± 0.0064 | 0.0667 ± 0.0233 | 0.00 / 1.00 |
| **Zero-Fill Concat** | Metadata + 12-Lead ECG | 0.9562 ± 0.0098 | 0.9591 ± 0.0129 | 0.8886 ± 0.0170 | 0.0787 ± 0.0103 | 0.0573 ± 0.0032 | 0.50 / 0.50 |

## 2. 12-Lead vs. 1-Lead Fallback Robustness (`ADME V2 Adaptive`)
- **Full 12-Lead Input (`(B, 12, 1000)`):** mean `AUROC = 0.9612`, `F1 = 0.9015`, `ECE = 0.0555`
- **1-Lead Fallback (`(B, 1, 1000)` zero-padded):** mean `AUROC = 0.8872`, `F1 = 0.7783`, `ECE = 0.0890`, mean ECG attention = `0.70`

## 3. Split Conformal Uncertainty (`α = 0.10`, target ≥ 90%)
- **Empirical coverage:** `0.9257 ± 0.0110`
- **Uncertain set rate (`{0,1}` → clinician review):** `4.7%`
- **Singleton accuracy:** `0.9222 ± 0.0094`

## 4. Subgroup Fairness (Held-Out Fold 10, `n = 148`, Thr = `0.382`)
| Subgroup | n | Prevalence | AUROC | Sensitivity | Specificity | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sex: Female** | 79 | 45.6% | 0.9309 | 0.8611 | 0.9535 | 0.044 |
| **Sex: Male** | 69 | 50.7% | 0.9706 | 0.8286 | 1.0 | 0.0989 |
| **Age: <50** | 33 | 9.1% | 0.8444 | 0.3333 | 1.0 | 0.0197 |
| **Age: 50-64** | 51 | 47.1% | 0.9259 | 0.7917 | 1.0 | 0.0879 |
| **Age: >=65** | 64 | 68.8% | 0.9625 | 0.9091 | 0.9 | 0.0966 |

## 5. Direct Neural Explainability — Integrated Gradients (`PatientEncoder`)
- **Mean completeness delta/sample:** `0.00019`
- **Top metadata drivers alongside live 12-lead ECG:** `age` (0.225), `weight_missing` (0.137), `bmi` (0.033), `sex_male` (0.033), `height` (0.029)

## 6. 12-Lead ECG Channel Importance (`abs_grad_x_input_mean`, `n = 64`)
- **Ranked leads (share of total attribution):** `I` (11.4%), `AVF` (10.6%), `II` (9.1%), `V3` (8.3%), `III` (8.3%), `V2` (8.2%), `AVL` (8.0%), `AVR` (7.7%), `V6` (7.5%), `V5` (7.3%), `V1` (7.1%), `V4` (6.5%)
