# Real 2-Modality PTB-XL Evaluation (Patient Metadata + Real 12-Lead ECG)

> **Data Integrity:** `data_mode = ptbxl_real_2modality` — **100% real patient-matched 12-lead ECGs** from PhysioNet PTB-XL v1.0.3 (no blood modality fabricated; mask is `[1, 0, 1]` or `[1, 0, 0]`).
> **Endpoint:** Diagnostic superclass `MI` or `STTC` vs `NORM`.
> **Patient-disjoint official split:** Train folds 1–8 (`n = 1184`), Val fold 9 (`n = 153`), Held-out Test fold 10 (`n = 148`), prevalence `47.3%`.

## 1. Multi-Seed Fusion Comparison (3 seeds, `ECGEncoderV2` 12-lead GroupNorm)
| Fusion Mechanism | Modality Subset | AUROC | AUPRC | F1 | Brier | ECE | Attn (Meta / ECG) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adaptive Attention** | Metadata only | 0.7607 ± 0.0020 | 0.7430 ± 0.0126 | 0.6834 ± 0.0123 | 0.2032 ± 0.0031 | 0.1002 ± 0.0138 | 1.00 / 0.00 |
| **Adaptive Attention** | 12-Lead ECG only | 0.9752 ± 0.0067 | 0.9743 ± 0.0030 | 0.9168 ± 0.0174 | 0.0644 ± 0.0086 | 0.0631 ± 0.0089 | 0.00 / 1.00 |
| **Adaptive Attention** | Metadata + 12-Lead ECG | 0.9753 ± 0.0068 | 0.9755 ± 0.0039 | 0.9035 ± 0.0082 | 0.0693 ± 0.0053 | 0.0735 ± 0.0100 | 0.22 / 0.78 |
| **Quality-Gated / Entropy** | Metadata only | 0.7657 ± 0.0033 | 0.7396 ± 0.0065 | 0.6840 ± 0.0093 | 0.2016 ± 0.0011 | 0.0779 ± 0.0068 | 1.00 / 0.00 |
| **Quality-Gated / Entropy** | 12-Lead ECG only | 0.9702 ± 0.0082 | 0.9709 ± 0.0054 | 0.9024 ± 0.0044 | 0.0707 ± 0.0073 | 0.0676 ± 0.0035 | 0.00 / 1.00 |
| **Quality-Gated / Entropy** | Metadata + 12-Lead ECG | 0.9664 ± 0.0107 | 0.9698 ± 0.0064 | 0.8885 ± 0.0145 | 0.0770 ± 0.0066 | 0.0689 ± 0.0137 | 0.26 / 0.74 |
| **Uniform Average** | Metadata only | 0.7620 ± 0.0022 | 0.7358 ± 0.0212 | 0.6890 ± 0.0049 | 0.2014 ± 0.0028 | 0.0738 ± 0.0153 | 1.00 / 0.00 |
| **Uniform Average** | 12-Lead ECG only | 0.9753 ± 0.0065 | 0.9753 ± 0.0053 | 0.9164 ± 0.0120 | 0.0655 ± 0.0113 | 0.0663 ± 0.0155 | 0.00 / 1.00 |
| **Uniform Average** | Metadata + 12-Lead ECG | 0.9679 ± 0.0127 | 0.9698 ± 0.0088 | 0.9042 ± 0.0135 | 0.0694 ± 0.0113 | 0.0736 ± 0.0092 | 0.50 / 0.50 |
| **Zero-Fill Concat** | Metadata only | 0.7611 ± 0.0081 | 0.7363 ± 0.0150 | 0.6917 ± 0.0099 | 0.2041 ± 0.0013 | 0.0751 ± 0.0132 | 1.00 / 0.00 |
| **Zero-Fill Concat** | 12-Lead ECG only | 0.9739 ± 0.0094 | 0.9721 ± 0.0080 | 0.9143 ± 0.0053 | 0.0646 ± 0.0070 | 0.0769 ± 0.0264 | 0.00 / 1.00 |
| **Zero-Fill Concat** | Metadata + 12-Lead ECG | 0.9676 ± 0.0105 | 0.9680 ± 0.0093 | 0.8963 ± 0.0051 | 0.0734 ± 0.0092 | 0.0625 ± 0.0082 | 0.50 / 0.50 |

## 2. 12-Lead vs. 1-Lead Fallback Robustness (`ADME V2 Adaptive`)
- **Full 12-Lead Input (`(B, 12, 1000)`):** mean `AUROC = 0.9753`, `ECE = 0.0735`
- **1-Lead Fallback (`(B, 1, 1000)` zero-padded):** mean `AUROC = 0.7078`, `ECE = 0.4533`

## 3. Split Conformal Uncertainty (`α = 0.10`, target ≥ 90%)
- **Empirical coverage:** `0.9302 ± 0.0115`
- **Uncertain set rate (`{0,1}` → clinician review):** `4.3%`
- **Singleton accuracy:** `0.9273 ± 0.0099`

## 4. Subgroup Fairness (Held-Out Fold 10, `n = 148`, Thr = `0.654`)
| Subgroup | n | Prevalence | AUROC | Sensitivity | Specificity | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sex: Female** | 79 | 45.6% | 0.9671 | 0.8333 | 0.9767 | 0.1092 |
| **Sex: Male** | 69 | 50.7% | 0.9681 | 0.8 | 1.0 | 0.0838 |
| **Age: <50** | 33 | 9.1% | 0.9 | 0.3333 | 0.9667 | 0.0799 |
| **Age: 50-64** | 51 | 47.1% | 0.9537 | 0.75 | 1.0 | 0.1087 |
| **Age: >=65** | 64 | 68.8% | 0.9773 | 0.8864 | 1.0 | 0.1116 |

## 5. Direct Neural Explainability — Integrated Gradients (`PatientEncoder`)
- **Mean completeness delta/sample:** `0.00034`
- **Top metadata drivers alongside live 12-lead ECG:** `age` (0.126), `weight` (0.032), `weight_missing` (0.029), `height_missing` (0.015), `bmi` (0.013)
