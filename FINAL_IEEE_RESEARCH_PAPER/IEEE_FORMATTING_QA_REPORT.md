# IEEE Formatting & Visual QA Report

## 1. Build & Rendering Pipeline
- **DOCX Generator:** `python-docx 1.2.0` (`scratch/build_final_paper_docx.py`) with explicit XML section geometry, column definitions, `tblLayout="fixed"`, `tblGrid` column specifications, `cantSplit` rows, `tblHeader` repeating headers, `keep_with_next` headings/captions/figures, `widow_control`, true Word sub/superscript runs, and dynamic `PAGE` field footers.
- **PDF Renderer:** Exported natively via **Microsoft Word 2021** (`ExportAsFixedFormat`, PDF type 17) — zero LibreOffice font-substitution drift.
- **Visual Inspection:** Every rendered page (`page_1.png` through `page_6.png`, scale 2.0× = 1224×1584 px) inspected visually via `read_file`.

## 2. Page-by-Page Visual Inspection Checklist
| Page | Contents Verified | Alignment & Columns | Tables / Figures / Equations | Issues Found |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Title block, 5-author 2×3 grid, bold Abstract & Keywords, Sec. I (`A.`, `B.`), Sec. II start | Balanced 2-col body; single-col title centered cleanly; footer `1` centered | True Word subscripts on `a = [a_P, a_B, a_E]` & `a_m = 0`; zero tofu glyphs | **Pass (None)** |
| **2** | Sec. II cont., Table 1, Sec. III, Fig. 1, Sec. IV-A, Table 2 | Balanced columns; crisp margins; footer `2` centered | Table 1 `Ens.+Temp.+Conf.` fits 1 line cleanly; Fig. 1 sharp mathtext (`∈`, `ℝ³²`, `∑`); Table 2 zero clip | **Pass (None)** |
| **3** | Sec. IV-A cont., IV-B, Table 3, IV-C, IV-D, Eq. (1)–(4), IV-E, Eq. (5)–(7), IV-F, Eq. (8), Sec. V-A intro | Balanced columns; clean equation spacing; footer `3` centered | All 8 equations cleanly numbered `(1)`–`(8)` with true subscripts/superscripts; Table 3 crisp | **Pass (None)** |
| **4** | Sec. V-A cont., Table 4, Fig. 2, Fig. 3, V-B, Table 5, Fig. 4, V-C, Table 6 | Balanced columns; crisp vertical padding; footer `4` centered | All 12 rows of Table 4 crisp; Figs. 2–4 legible, legends unobstructed, exact half-up bar labels (`0.019`, `0.074`, `0.911`) | **Pass (None)** |
| **5** | Sec. V-C cont., Fig. 5, V-D, Table 7, Fig. 6, V-E, V-F, Sec. VI start | Balanced columns; zero orphaned headers; footer `5` centered | Fig. 5 all 12 ECG leads legible; Table 7 crisp; Fig. 6(a) labels separated cleanly (`0.885`, `0.883`, `0.901`) | **Pass (None)** |
| **6** | Sec. VI cont., Sec. VII, Sec. VIII References `[1]`–`[25]` | Clean ending (~90% left col, ~67% right col); footer `6` centered | Hanging-indent IEEE refs cleanly wrapped; zero trailing blank page | **Pass (None)** |

## 3. Defects Caught & Corrected During QA Cycles
1. **Matplotlib Missing Glyph (`∈`):** Replaced Unicode `∈` inside `fig1_architecture.png` with mathtext `$\in$`, `$\mathbb{R}^{32}$`, `$\sum_m$`. Zero warnings on rebuild.
2. **Figure 3 Legend Overlap:** Moved both panel legends above the bars with raised `ylim` so zero bar tops are covered.
3. **Banker's Rounding Mismatch:** Replaced Python `:.3f` formatting with `Decimal` `ROUND_HALF_UP` across chart bar labels so `0.0185→0.019`, `0.0735→0.074`, `0.9105→0.911`, `0.9005→0.901`.
4. **Table 1 Mid-Word Wrap (`Confor / mal`):** Shortened to `Ens.+Temp.+Conf.` and widened column 4 to `0.83 in`.
5. **Raw ASCII Math in Equations & Prose:** Added XML subscript/superscript run parser (`add_formatted_math_runs`) so Equations `(1)`–`(8)` and key math prose render with proper Word subscripts/superscripts instead of raw `_` or `^` characters.
6. **Fig. 6(a) Tight Bar Labels:** Slightly reduced font size from `4.3` to `3.95` and increased vertical offset to eliminate crowding between `0.885` and `0.883`.

## 4. Final Compliance Summary
- **Page Count:** 6 pages (US Letter 8.5 × 11.0 in).
- **Blank / Sparse Trailing Pages:** None.
- **Clipped Tables / Overflowing Text:** None.
- **Unresolved Placeholders / Template Artifacts:** None.
- **Note on LaTeX Source:** `FINAL_IEEE_RESEARCH_PAPER.tex` is provided as a clean companion source referencing `figures/fig1_architecture.png`–`fig6_uci_validation.png`. (`pdflatex` is not installed in this environment, so the authoritative rendered PDF was produced from the `.docx` via Microsoft Word 2021.)
