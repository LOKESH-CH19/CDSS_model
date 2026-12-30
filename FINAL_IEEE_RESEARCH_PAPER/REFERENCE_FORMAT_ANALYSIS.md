# Reference Format Analysis (Resource A: Published IEEE Visual Reference)

## 1. Reference Document Audited
- **Resource A:** *EV Battery Remaining Useful Life RUL Prediction Using Machine Learning* (6 pages, attached PDF; authors: T. Rajasri, M. B. Vadlamanu, M. H. S. S. Kiran, M. M. Babu, K. S. Rao, S.R.K.R Engineering College(A), Bhimavaram, A.P., India).
- **Important Integrity Boundary:** Used strictly as a **visual layout, typography, and structural reference only**. Zero text, sentences, ideas, metrics, diagrams, tables, or references were copied from Resource A.
- **Cross-Reference Check:** Structural XML parameters from the existing workspace reference-matched document `docs/ADME_IEEE_Research_Paper.docx` (exported via Microsoft Word 2021) corroborate the exact page geometry and column dimensions observed in Resource A.

## 2. Page Configuration
| Property | Resource A (Observed) | Final Manuscript (`FINAL_IEEE_RESEARCH_PAPER.docx`) | Match Status |
| :--- | :--- | :--- | :--- |
| Paper size | US Letter (8.5 × 11.0 in) | US Letter (8.5 × 11.0 in / 12240 × 15840 twips) | Exact |
| Orientation | Portrait | Portrait | Exact |
| Top margin | ~0.54 in | 0.54 in (778 twips) | Exact |
| Bottom margin | ~0.56 in | 0.56 in (806 twips) | Exact |
| Left / Right margins | ~0.62 in | 0.62 in (893 twips) | Exact |
| Columns (Title block) | 1 column | 1 column (7.26 in printable width) | Exact |
| Columns (Body) | 2 equal columns | 2 equal columns (3.50 in each, 0.26 in / 374 twip gutter) | Exact |
| Running header | None | None | Exact |
| Footer / Page numbering | Centered Arabic numeral (`1`–`6`) | Centered Word `PAGE` field (`1`–`6`, 9 pt TNR) | Exact |
| Total page count | 6 pages | 6 pages | Exact |

## 3. Typography & Hierarchy
| Element | Resource A Convention | Final Manuscript Setting |
| :--- | :--- | :--- |
| Base font family | Times New Roman | Times New Roman (explicit `ascii`/`hAnsi`/`cs`/`eastAsia`) |
| Paper title | ALL CAPS, bold, centered, ~18–20 pt | ALL CAPS, bold, centered, 18.0 pt, line spacing 1.07 |
| Author block | 2×3 borderless centered table (3 top, 2 bottom left/center) | 2×3 borderless centered table (identical 5-author arrangement) |
| Author name / affiliation / email | Regular centered, ~8.5–9 pt | Name 8.8 pt regular; dept/college/city/email 8.3 pt regular |
| Abstract label & body | Inline bold `Abstract:` + bold justified body | Inline bold `Abstract:` + bold justified body (7.75 pt) |
| Keywords label & body | Inline bold `Keywords:` + bold text | Inline bold `Keywords:` + bold text (7.75 pt) |
| Level-1 section headings | Centered Roman numerals, uppercase, ~9 pt | Centered `I.`–`VIII.`, uppercase, 9.0 pt, `keep_with_next=True` |
| Level-2 subsection headings | Left-aligned `A.`, `B.`, etc. | Left-aligned `A.`–`F.`, 8.5 pt bold, `keep_with_next=True` |
| Main body text | Justified, ~8.5 pt, single-ish spacing | Justified, 8.4 pt, line spacing 1.055, 3.2 pt after |
| Equations | Centered formula, right-aligned `(n)` | Borderless 2-cell fixed table (3.08" / 0.36"), true Word subscripts/superscripts |
| Figure captions | Below figure, `Figure N:` bold | Below figure, `Figure N:` bold, 7.6 pt justified, image `keep_with_next=True` |
| Table captions | Above table, `Table N:` bold | Above table, `Table N:` bold, 7.7 pt left, `keep_with_next=True` |
| Table styling | Thin black full grid, bold header | `sz=4` (0.5 pt) black full grid, `#E8EEF5` subtle header tint, fixed layout |
| References | Hanging indent, `[n]` IEEE style | Hanging indent 0.24", `[1]`–`[25]`, 7.7 pt justified |

## 4. Documented IEEE Compliance Deviations from Resource A
To uphold strict IEEE submission integrity rather than blindly replicating defects in Resource A:
1. **Corrected Section Numbering:** Resource A inadvertently omitted the Roman numeral on `RESULTS AND DISCUSSION` (leaving `V.` on `CONCLUSION`). The final manuscript numbers every section sequentially: `I. INTRODUCTION`, `II. RELATED WORKS`, `III. PROPOSED SYSTEM WORK FLOW`, `IV. METHODOLOGY`, `V. RESULTS AND DISCUSSION`, `VI. CONCLUSION`, `VII. FUTURE ENHANCEMENT`, `VIII. REFERENCES`.
2. **No Placeholder or Grammar Artifacts:** All prose is freshly written in formal academic English, and all equations use properly rendered subscripts/superscripts.
3. **Complete Table Integrity:** Every table uses fixed column widths summing strictly to ≤ 3.44 in (inside the 3.50 in column), eliminating overflow and clipping.
4. **High-Resolution Vector-Sharp Figures:** All six figures are 300-DPI serif-matched graphics generated directly from verified JSON result files.
