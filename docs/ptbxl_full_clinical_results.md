# Clinical-Scale Real 2-Modality Validation — Full PhysioNet PTB-XL v1.0.3

> **Safety Boundary:** Educational/research prototype (not FDA/CE-cleared).
> **Data Integrity:** `data_mode = ptbxl_full_real_2modality` — **18,845 real patient-matched 12-lead ECGs** (16,519 unique patients, patient overlap across splits = `0`). Zero synthetic blood or ECG data.
> **Official Patient-Disjoint Split:** Train folds 1–8 (`n = 15,081`), Val fold 9 (`n = 1,873`), Held-out Test fold 10 (`n = 1,891`), prevalence `49.7%`.

## 1. Multi-Seed Fusion Comparison (3 seeds, `ECGEncoderV2` 12-lead GroupNorm, Lead-Dropout=True)
| Fusion Mechanism | Modality Subset | AUROC | AUPRC | F1 | Brier | ECE | Attn (Meta / ECG) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adaptive Attention** | Metadata only | 0.7970 ± 0.0007 | 0.7919 ± 0.0021 | 0.7293 ± 0.0014 | 0.1894 ± 0.0002 | 0.0634 ± 0.0054 | 1.00 / 0.00 |
| **Adaptive Attention** | 12-Lead ECG only | 0.9557 ± 0.0012 | 0.9604 ± 0.0015 | 0.8757 ± 0.0045 | 0.0841 ± 0.0022 | 0.0217 ± 0.0027 | 0.00 / 1.00 |
| **Adaptive Attention** | Metadata + 12-Lead ECG | 0.9578 ± 0.0012 | 0.9624 ± 0.0014 | 0.8863 ± 0.0040 | 0.0811 ± 0.0018 | 0.0185 ± 0.0031 | 0.15 / 0.85 |
| **Quality-Gated / Entropy** | Metadata only | 0.7981 ± 0.0011 | 0.7922 ± 0.0008 | 0.7290 ± 0.0021 | 0.1895 ± 0.0004 | 0.0662 ± 0.0023 | 1.00 / 0.00 |
| **Quality-Gated / Entropy** | 12-Lead ECG only | 0.9561 ± 0.0006 | 0.9607 ± 0.0004 | 0.8745 ± 0.0015 | 0.0841 ± 0.0000 | 0.0214 ± 0.0019 | 0.00 / 1.00 |
| **Quality-Gated / Entropy** | Metadata + 12-Lead ECG | 0.9583 ± 0.0005 | 0.9627 ± 0.0006 | 0.8847 ± 0.0012 | 0.0809 ± 0.0004 | 0.0209 ± 0.0020 | 0.14 / 0.86 |
| **Uniform Average** | Metadata only | 0.7957 ± 0.0005 | 0.7898 ± 0.0006 | 0.7299 ± 0.0027 | 0.1896 ± 0.0003 | 0.0563 ± 0.0027 | 1.00 / 0.00 |
| **Uniform Average** | 12-Lead ECG only | 0.9572 ± 0.0001 | 0.9613 ± 0.0004 | 0.8796 ± 0.0021 | 0.0829 ± 0.0001 | 0.0211 ± 0.0033 | 0.00 / 1.00 |
| **Uniform Average** | Metadata + 12-Lead ECG | 0.9587 ± 0.0003 | 0.9630 ± 0.0003 | 0.8848 ± 0.0017 | 0.0802 ± 0.0002 | 0.0177 ± 0.0037 | 0.50 / 0.50 |
| **Zero-Fill Concat** | Metadata only | 0.7974 ± 0.0005 | 0.7908 ± 0.0017 | 0.7284 ± 0.0011 | 0.1892 ± 0.0005 | 0.0634 ± 0.0026 | 1.00 / 0.00 |
| **Zero-Fill Concat** | 12-Lead ECG only | 0.9553 ± 0.0011 | 0.9597 ± 0.0009 | 0.8755 ± 0.0038 | 0.0849 ± 0.0012 | 0.0188 ± 0.0019 | 0.00 / 1.00 |
| **Zero-Fill Concat** | Metadata + 12-Lead ECG | 0.9570 ± 0.0011 | 0.9615 ± 0.0007 | 0.8827 ± 0.0017 | 0.0821 ± 0.0009 | 0.0157 ± 0.0029 | 0.50 / 0.50 |

## 2. Narrow 95% Stratified Bootstrap Confidence Intervals (Held-Out Fold 10, `n = 1,891`, 2,000 resamples)
- **AUROC 95% CI:** `[0.9479, 0.9642]`
- **AUPRC 95% CI:** `[0.9533, 0.9676]`
- **F1 95% CI:** `[0.8681, 0.8972]`
- **Sensitivity 95% CI:** `[0.8583, 0.8991]` | **Specificity 95% CI:** `[0.8717, 0.9103]`
- **Brier 95% CI:** `[0.0744, 0.0922]` | **ECE 95% CI:** `[0.0161, 0.0353]`

## 3. Underfitting vs. Overfitting Diagnostic (Train vs. Val Learning Curve)
- **Best validation checkpoint:** epoch `23` / `25` (`val_loss = 0.2538`, `val_auroc = 0.9625`)
- **Final epoch generalization gap (`train_auroc - val_auroc`):** `-0.0275` (`train = 0.9350`, `val = 0.9625`)

## 4. 12-Lead vs. Wearable 1-Lead Fallback (`ADME V2 Adaptive`)
- **Full 12-Lead (`(B, 12, 1000)`):** mean `AUROC = 0.9578`, `F1 = 0.8863`, `ECE = 0.0185`
- **1-Lead Fallback (`(B, 1, 1000)`):** mean `AUROC = 0.9105`, `F1 = 0.8240`, `ECE = 0.0334`, ECG attn = `0.80`

## 5. Calibration & Split Conformal Prediction (`α = 0.10`, target ≥ 90%)
| Method | AUROC | F1 | Brier | ECE | Thresh |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Temperature Scaling** | 0.9565 | 0.8830 | 0.0830 | 0.0190 | 0.413 |
| **Isotonic Regression** | 0.9556 | 0.8823 | 0.0825 | 0.0218 | 0.513 |
| **Platt Scaling** | 0.9565 | 0.8836 | 0.0827 | 0.0231 | 0.427 |

- **Empirical conformal coverage:** `0.8964 ± 0.0013`
- **Uncertain set rate (`{0,1}` → clinician review):** `1.7%`
- **Singleton accuracy:** `0.8945 ± 0.0019`

## 6. High-Power Subgroup Fairness (Held-Out Fold 10, `n = 1,891`, Thr = `0.413`)
| Subgroup | n | Prevalence | AUROC | Sensitivity | Specificity | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sex: Female** | 926 | 51.9% | 0.9449 | 0.8649 | 0.8719 | 0.0389 |
| **Sex: Male** | 965 | 46.7% | 0.967 | 0.8936 | 0.9086 | 0.0128 |
| **Age: <50** | 475 | 16.2% | 0.9347 | 0.6623 | 0.9648 | 0.0273 |
| **Age: 50-64** | 556 | 41.5% | 0.922 | 0.8139 | 0.8677 | 0.0423 |
| **Age: >=65** | 860 | 72.6% | 0.9565 | 0.9295 | 0.8008 | 0.0352 |

- **Sex Gaps:** AUROC `0.0221` | Sens `0.0287` | Spec `0.0367` | ECE `0.0261`
- **Age Gaps:** AUROC `0.0345` | Sens `0.2672` | Spec `0.164` | ECE `0.015`

## 7. Explainability (Direct Integrated Gradients + 12-Lead Attribution)
- **`PatientEncoder` IG completeness delta/sample:** `0.00037`
- **Top metadata drivers:** `age` (0.133), `sex_male` (0.069), `bmi` (0.035), `weight` (0.035), `weight_missing` (0.034)
- **Ranked 12 ECG leads (`n = 128`):** `AVF` (12.2%), `I` (10.9%), `V6` (9.7%), `II` (9.0%), `V5` (8.5%), `V3` (7.9%), `III` (7.8%), `V2` (7.8%), `V1` (7.4%), `V4` (6.7%), `AVL` (6.6%), `AVR` (5.7%)
