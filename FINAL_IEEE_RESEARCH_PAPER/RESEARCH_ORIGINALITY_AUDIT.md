# Research Originality and Academic Integrity Audit

## 1. Scope and Principles
This audit evaluates **genuine academic originality** across the consolidated manuscript relative to:
- **Resource A:** *EV Battery Remaining Useful Life RUL Prediction Using Machine Learning* (visual format reference only).
- **Resource B:** Draft 1 (`ADME v1`, `docs/ADME_IEEE_Research_Paper.pdf`).
- **Resource C:** Draft 2 (`ADME v2`, `docs/ADME_IEEE_Conference_Paper_PublishReady.pdf`).
- **External Literature:** Cited publications [1]–[25].

> **Important Note:** No manipulation of Turnitin, iThenticate, or IEEE CrossCheck was attempted. Automated similarity percentages depend on institutional screening databases and exclusion rules; therefore, this report does **not** claim a guaranteed plagiarism percentage. The final PDF must be screened through an authorized institutional or conference-approved tool prior to submission.

## 2. Audit Checks Performed
| Check Category | Finding | Corrective Action Taken |
| :--- | :--- | :--- |
| **1. Overlap with Resource A (Format Reference)** | Zero research content overlap; EV battery domain is unrelated to cardiovascular risk assessment. Only structural layout conventions (page geometry, fonts, 2×3 author table style, Roman-numeral hierarchy, footer page numbers) were adopted. | Verified zero copied sentences, terms, figures, tables, or citations from Resource A. |
| **2. Direct Prose Copy from Draft 1 / Draft 2** | Prior drafts share technical terms, acronyms, dataset names, and numeric metrics (expected for the same project). | All narrative sections (Abstract, I–VII) were rewritten cleanly from scratch directly against verified codebase evidence, avoiding cut-and-paste paragraphs from either draft. |
| **3. Attributed Methods & Equations** | Standard mathematical methods (Temperature Scaling, Integrated Gradients, Split Conformal Prediction, GroupNorm, MC-Dropout) are standard literature tools, not original inventions. | Properly cited inline (`[20]`, `[22]`, `[23]`, `[24]`, `[25]`) and framed transparently as integrated engineering components rather than claimed new theory. |
| **4. Figures & Diagrams** | Prior figure files (`docs/figures_v2/`, `docs/figures_exact_v2/`) were not reused verbatim. | All six figures (`fig1_architecture.png`–`fig6_uci_validation.png`) were freshly generated via `generate_figures.py` directly from verified JSON result files. |
| **5. Literature Summarization** | Ref [15] (Wang et al., *Med. Phys.* 2023) was inaccurately narrowed in Draft 1 as "imaging and hepatic blood biomarkers." | Corrected to accurately reflect imaging-clinical deep fusion based on verified citation metadata. |
| **6. Unattributed / Missing Citations** | Every factual claim citing prior methods or benchmarks carries an explicit IEEE bracketed citation `[n]`. | Confirmed 1-to-1 bidirectional mapping for all 25 references (see `FINAL_REFERENCE_VALIDATION.md`). |
| **7. Self-Plagiarism / Redundant Publication Risk** | Draft 1 and Draft 2 are internal unpublished project drafts of the same B.Tech project. | Consolidated into a **single** authoritative manuscript; neither Draft 1 nor Draft 2 should be submitted concurrently elsewhere. |
| **8. Overstated / Unsupported Claims** | Earlier README table displayed outdated synthetic `AUROC 1.0000` numbers. | Excluded outdated metrics; reported negative results transparently (Logistic Regression beating ADME on tabular UCI; `0.8964` conformal coverage slightly under 0.90; Age `<50` sensitivity `0.6623`). |

## 3. Recommended Pre-Submission Action
Submit `FINAL_IEEE_RESEARCH_PAPER.pdf` through the host institution's or target conference's authorized similarity checker (e.g., iThenticate / Turnitin with bibliography and quoted phrases excluded per venue policy) and review any flagged technical-term overlap manually before camera-ready upload.
