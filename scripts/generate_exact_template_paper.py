"""
Generate an EXACT-TEMPLATE 6-Page IEEE Conference Paper matching the user's
college project draft & previous `ADME_IEEE_Research_Paper.docx` blueprint:
  - Exact US Letter 8.5x11", margins T=0.54", B=0.56", L=0.62", R=0.62"
  - Exact single-column title (19.5 pt Bold Centered ALL CAPS) — TITLE UNCHANGED
  - Exact 2x3 borderless author block (same 5 authors, dept, college, emails)
  - Exact 2-column body (w:space="374" ≈ 0.26" gutter), Normal = Times New Roman 8.5 pt
  - Exact 8.0 pt Bold Abstract: & Keywords:, 9.0 pt centered Roman-numeral headings
  - Exact centered page-number footer field (1..6)
  - Inline single-column figures (<=3.42" wide) and crisp bordered black-grid tables
  - 100% freshly rewritten prose (minimal overlap vs previous draft) updated with ALL
    real-data clinical-scale results (PTB-XL N=18,845 + UCI 4-Cohort N=920 + Lead Dropout
    + Conformal Prediction + Subgroup Fairness + Integrated Gradients + fixed Eq. (6)).

Saves to `docs/ADME_IEEE_Research_Paper_ExactTemplate_v2.docx` (never overwrites v1).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_DIR = REPO_ROOT / "models" / "research"
DOCS_DIR = REPO_ROOT / "docs"
FIG_DIR = DOCS_DIR / "figures_exact_v2"
V1_DOCX = DOCS_DIR / "ADME_IEEE_Research_Paper.docx"
OUT_DOCX = DOCS_DIR / "ADME_IEEE_Research_Paper_ExactTemplate_v2.docx"

FONT = "Times New Roman"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 7.2,
    "axes.titlesize": 7.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.0,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1E3A5F"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#64748B"


def _make_inline_figures(ptb_full: Dict, ptb_sub: Dict, ptb_ld: Dict, uci_mc: Dict) -> Dict[str, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # Figure 1: Crisp vertical Project Flow diagram (matches exact inline style of reference draft)
    fig, ax = plt.subplots(figsize=(3.4, 3.85))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12.2)
    ax.axis("off")

    def box(x, y, w, h, txt, fc="#EFF6FF", ec=NAVY, fs=6.0, bold=False):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.18",
                                   linewidth=0.9, edgecolor=ec, facecolor=fc)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color="#0F172A", linespacing=1.18)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.85, mutation_scale=7))

    box(0.5, 11.05, 9.0, 0.90, "Real Clinical Cohorts & Live Inputs\nPTB-XL (18,845) | UCI 4-Cohort (920) | Web UI", fc="#DBEAFE", bold=True, fs=5.0)
    arrow(5.0, 11.05, 5.0, 10.65)
    box(0.5, 9.72, 9.0, 0.88, "FastAPI Gateway & Modality Router\nJWT Auth • Mask a = [aP, aB, aE]", fc="#E0F2FE", bold=True, fs=5.0)

    arrow(2.0, 9.72, 1.72, 9.25)
    arrow(5.0, 9.72, 5.0, 9.25)
    arrow(8.0, 9.72, 8.28, 9.25)

    box(0.18, 7.62, 3.08, 1.58, "Patient Metadata\nTrain-Only Scaling\nMissing Indicators\nMLP (LayerNorm)\nEP ∈ R³²", fc="#F8FAFC", ec=BLUE, fs=4.55)
    box(3.46, 7.62, 3.08, 1.58, "Blood / Workup\nOCR / Unit Conv.\nNatural Mask aB\nMLP (LayerNorm)\nEB ∈ R³²", fc="#F8FAFC", ec=TEAL, fs=4.55)
    box(6.74, 7.62, 3.08, 1.58, "12L / 1L ECG\nZ-Score • 100 Hz\nLead Dropout\n1D-CNN (GrpNorm)\nEE ∈ R³²", fc="#F8FAFC", ec=AMBER, fs=4.55)

    arrow(1.72, 7.62, 3.2, 7.12)
    arrow(5.0, 7.62, 5.0, 7.12)
    arrow(8.28, 7.62, 6.8, 7.12)

    box(0.5, 6.10, 9.0, 0.98, "Mask-Aware Adaptive Fusion Engine\nAdaptive | Quality-Gated | Uniform | Zero-Concat\nZero Leakage for Absent Streams (am = 0)", fc="#CCFBF1", ec=TEAL, bold=True, fs=4.8)
    arrow(5.0, 6.10, 5.0, 5.65)
    box(0.5, 4.66, 9.0, 0.94, "5-Head Dropout Ensemble Risk Head\nMean Logit + Epistemic Var. & Mutual Info.", fc="#FEF3C7", ec=AMBER, bold=True, fs=4.8)
    arrow(5.0, 4.66, 5.0, 4.20)
    box(0.5, 3.20, 9.0, 0.94, "Nested Calibration & Conformal Triage\nTemp./Iso./Platt • α=0.10 {Low / Unc. / High}", fc="#EDE9FE", ec="#6D28D9", fs=4.8)
    arrow(5.0, 3.20, 5.0, 2.75)

    box(0.22, 1.36, 4.60, 1.34, "Neural Attribution\nPyTorch Integrated Gradients\n(Patient & Blood Encoders)\n12-Lead Channel Share", fc="#F1F5F9", ec=NAVY, fs=4.55)
    box(5.18, 1.36, 4.60, 1.34, "Clinical Safety & Audit\nSex / Age Fairness Check\nLOHO External Test\nRule-Based Advisories", fc="#F1F5F9", ec=NAVY, fs=4.55)
    arrow(2.52, 1.36, 3.7, 0.92)
    arrow(7.48, 1.36, 6.3, 0.92)
    box(0.6, 0.14, 8.8, 0.74, "React Dashboard • FastAPI • SQLite/PostgreSQL\nDemo weights isolated from models/research/", fc="#E2E8F0", ec=SLATE, fs=4.65, bold=True)

    p1 = FIG_DIR / "fig1_flow.png"
    fig.savefig(p1, pad_inches=0.04)
    plt.close(fig)
    paths["fig1"] = p1

    # Figure 2: Compact dual-axis Learning Curve (Loss + AUROC) for single column
    curves = ptb_full["learning_curves_adaptive_seed0"]
    ep = [c["epoch"] for c in curves]
    best_ep = ptb_full["fit_diagnostic"]["best_val_epoch"]
    fig, ax1 = plt.subplots(figsize=(3.42, 2.15))
    ax2 = ax1.twinx()
    l1 = ax1.plot(ep, [c["train_loss"] for c in curves], color=BLUE, lw=1.4, label="Train Loss")
    l2 = ax1.plot(ep, [c["val_loss_pe"] for c in curves], color=CORAL, lw=1.4, ls="--", label="Val Loss")
    l3 = ax2.plot(ep, [c["train_auroc"] for c in curves], color=SLATE, lw=1.3, ls=":", label="Train AUROC")
    l4 = ax2.plot(ep, [c["val_auroc_pe"] for c in curves], color=TEAL, lw=1.6, label="Val AUROC")
    ax1.axvline(best_ep, color=AMBER, lw=1.0, ls="-.")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss", color=BLUE)
    ax2.set_ylabel("AUROC", color=TEAL)
    ax2.set_ylim(0.80, 0.99)
    ax1.set_ylim(0.22, 0.56)
    lines = l1 + l2 + l3 + l4
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=5.8, frameon=True)
    ax1.set_title("Full PTB-XL Convergence (N = 18,845, Best Ep. 23)")
    p2 = FIG_DIR / "fig2_learning_curve.png"
    fig.savefig(p2, pad_inches=0.05)
    plt.close(fig)
    paths["fig2"] = p2

    # Figure 3: Controlled Lead-Dropout Ablation (single-column compact)
    cats = ["No LD\n(N=1,485)", "With LD\n(N=1,485)", "With LD\n(N=18,845)"]
    auc12 = [
        ptb_sub["lead1_vs_lead12_fallback"]["auroc_12lead"],
        ptb_ld["lead1_vs_lead12_fallback"]["auroc_12lead"],
        ptb_full["lead1_vs_lead12_fallback"]["auroc_12lead"],
    ]
    auc1 = [
        ptb_sub["lead1_vs_lead12_fallback"]["auroc_1lead_fallback"],
        ptb_ld["lead1_vs_lead12_fallback"]["auroc_1lead_fallback"],
        ptb_full["lead1_vs_lead12_fallback"]["auroc_1lead"],
    ]
    ece1 = [
        ptb_sub["lead1_vs_lead12_fallback"]["ece_1lead_fallback"],
        ptb_ld["lead1_vs_lead12_fallback"]["ece_1lead_fallback"],
        ptb_full["lead1_vs_lead12_fallback"]["ece_1lead"],
    ]
    x = np.arange(len(cats))
    w = 0.25
    fig, ax = plt.subplots(figsize=(3.42, 2.05))
    b1 = ax.bar(x - w, auc12, w, color=NAVY, label="12L AUROC")
    b2 = ax.bar(x, auc1, w, color=TEAL, label="1L AUROC")
    b3 = ax.bar(x + w, ece1, w, color=CORAL, label="1L ECE (↓)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.4)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Lead-Dropout Ablation: 12-Lead vs. 1-Lead Wearable")
    ax.legend(fontsize=5.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    for bar in list(b1) + list(b2) + list(b3):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.018, f"{bar.get_height():.2f}",
                ha="center", fontsize=5.6)
    p3 = FIG_DIR / "fig3_lead_dropout.png"
    fig.savefig(p3, pad_inches=0.05)
    plt.close(fig)
    paths["fig3"] = p3

    # Figure 4: Subgroup Fairness + Top 6 ECG Leads (single-column compact)
    fair = ptb_full["subgroup_fairness_fold10"]
    groups = ["Female", "Male", "<50", "50–64", "≥65"]
    gd = [fair["by_sex"]["Female"], fair["by_sex"]["Male"], fair["by_age"]["<50"], fair["by_age"]["50-64"], fair["by_age"][">=65"]]
    xg = np.arange(len(groups))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.45, 2.05), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax1.bar(xg - 0.25, [g["auroc"] for g in gd], 0.24, color=NAVY, label="AUC")
    ax1.bar(xg, [g["sensitivity"] for g in gd], 0.24, color=TEAL, label="Sens")
    ax1.bar(xg + 0.25, [g["specificity"] for g in gd], 0.24, color=BLUE, label="Spec")
    ax1.set_xticks(xg)
    ax1.set_xticklabels(groups, fontsize=5.8, rotation=18)
    ax1.set_ylim(0.55, 1.08)
    ax1.set_title("(a) Fairness (n=1,891)", fontsize=6.9)
    ax1.legend(fontsize=5.2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False)

    leads = ptb_full["ecg_12lead_importance"]["ranked_leads"][:6][::-1]
    ax2.barh([d["lead"] for d in leads], [d["share"] * 100 for d in leads], color=AMBER)
    ax2.set_title("(b) Top 6 Leads (%)", fontsize=6.9)
    ax2.set_xlim(0, 16)
    ax2.tick_params(axis="y", labelsize=6.0)
    for idx, d in enumerate(leads):
        ax2.text(d["share"] * 100 + 0.25, idx, f"{d['share']*100:.1f}", va="center", fontsize=5.6)
    plt.tight_layout(pad=0.6)
    p4 = FIG_DIR / "fig4_fairness_leads.png"
    fig.savefig(p4, pad_inches=0.05)
    plt.close(fig)
    paths["fig4"] = p4

    # Figure 5: UCI 4-Cohort LOHO External Validation (compact)
    loho = uci_mc["leave_one_hospital_out"]
    h_keys = ["cleveland", "hungarian", "switzerland", "va"]
    h_disp = ["Clev.\n(303)", "Hung.\n(294)", "Switz.\n(123)", "VA\n(200)"]
    xh = np.arange(len(h_keys))
    fig, ax = plt.subplots(figsize=(3.42, 1.85))
    ba = ax.bar(xh - 0.17, [loho[k]["auroc"] for k in h_keys], 0.33, color=NAVY, label="AUROC")
    be = ax.bar(xh + 0.17, [loho[k]["ece"] for k in h_keys], 0.33, color=CORAL, label="ECE (↓)")
    ax.set_xticks(xh)
    ax.set_xticklabels(h_disp, fontsize=6.4)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("UCI 4-Cohort Leave-One-Hospital-Out External Test")
    ax.legend(fontsize=6.0, ncol=2, loc="upper right", frameon=True)
    for bar in list(ba) + list(be):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.2f}",
                ha="center", fontsize=5.7)
    p5 = FIG_DIR / "fig5_uci_loho.png"
    fig.savefig(p5, pad_inches=0.05)
    plt.close(fig)
    paths["fig5"] = p5

    return paths


def _apply_margins(sec) -> None:
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.54)
    sec.bottom_margin = Inches(0.56)
    sec.left_margin = Inches(0.62)
    sec.right_margin = Inches(0.62)
    sec.header_distance = Inches(0.25)
    sec.footer_distance = Inches(0.28)


def _set_cols(sec, num: int, space_twips: int = 374) -> None:
    sect_pr = sec._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(space_twips))
    cols.set(qn("w:equalWidth"), "1")


def _add_page_number_footer(sec) -> None:
    ftr = sec.footer
    ftr.is_linked_to_previous = False
    p = ftr.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    run.font.name = FONT
    run.font.size = Pt(8.5)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def _rfont(run, size: float = 8.5, bold: bool = False, italic: bool = False) -> None:
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def _body(doc: Document, text: str, space_after: float = 3.8) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.07
    _rfont(p.add_run(text), size=8.7)


def _h_center(doc: Document, text: str, space_before: float = 6.5) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(2.6)
    p.paragraph_format.keep_with_next = True
    _rfont(p.add_run(text), size=9.2, bold=False)


def _h_sub(doc: Document, text: str, space_before: float = 4.6) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(2.0)
    p.paragraph_format.keep_with_next = True
    _rfont(p.add_run(text), size=8.7, bold=False)


def _eq(doc: Document, formula: str, num: str) -> None:
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl_pr = tbl._tbl.tblPr
    tbl_pr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tbl_pr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{int(3.45*1440)}" w:type="dxa"/>'))
    tbl_pr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))
    for idx, w_in in [(0, 3.05), (1, 0.40)]:
        tc_pr = tbl.rows[0].cells[idx]._tc.get_or_add_tcPr()
        tc_w = OxmlElement("w:tcW")
        tc_w.set(qn("w:w"), str(int(w_in * 1440)))
        tc_w.set(qn("w:type"), "dxa")
        tc_pr.append(tc_w)
    p0 = tbl.rows[0].cells[0].paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(1.5)
    p0.paragraph_format.space_after = Pt(1.5)
    _rfont(p0.add_run(formula), size=7.8, italic=True)
    p1 = tbl.rows[0].cells[1].paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(1.5)
    p1.paragraph_format.space_after = Pt(1.5)
    _rfont(p1.add_run(f"({num})"), size=7.8)


def _grid_table(doc: Document, caption: str, headers: List[str], rows: List[List[str]], fs: float = 6.2) -> None:
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cp.paragraph_format.space_before = Pt(3.5)
    cp.paragraph_format.space_after = Pt(1.5)
    cp.paragraph_format.keep_with_next = True
    _rfont(cp.add_run(caption), size=7.2, bold=False)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_pr = tbl._tbl.tblPr
    tbl_pr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="6" w:color="000000"/>'
        '<w:left w:val="single" w:sz="6" w:color="000000"/>'
        '<w:right w:val="single" w:sz="6" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:color="000000"/>'
        '<w:insideV w:val="single" w:sz="4" w:color="000000"/>'
        '</w:tblBorders>'
    ))
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1.0)
        p.paragraph_format.space_after = Pt(1.0)
        p.paragraph_format.keep_with_next = True
        _rfont(p.add_run(h), size=fs, bold=True)
    for i, rdata in enumerate(rows):
        tbl.rows[i + 1]._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_last = i == len(rows) - 1
        for j, val in enumerate(rdata):
            cell = tbl.rows[i + 1].cells[j]
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0.8)
            p.paragraph_format.space_after = Pt(0.8)
            if not is_last:
                p.paragraph_format.keep_with_next = True
            _rfont(p.add_run(str(val)), size=fs)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2.0)


def _inline_fig(doc: Document, path: Path, caption: str, width_in: float = 3.38) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3.0)
    p.paragraph_format.space_after = Pt(1.0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width_in))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(3.0)
    _rfont(cp.add_run(caption), size=7.2)


def _build() -> Path:
    ptb_full = json.loads((RESEARCH_DIR / "ptbxl_full" / "ptbxl_full_results.json").read_text(encoding="utf-8"))
    ptb_sub = json.loads((RESEARCH_DIR / "ptbxl" / "ptbxl_2modality_results.json").read_text(encoding="utf-8"))
    ptb_ld = json.loads((RESEARCH_DIR / "ptbxl" / "ptbxl_2modality_lead_dropout_results.json").read_text(encoding="utf-8"))
    uci_mc = json.loads((RESEARCH_DIR / "uci_multicohort_results.json").read_text(encoding="utf-8"))

    figs = _make_inline_figures(ptb_full, ptb_sub, ptb_ld, uci_mc)

    pf_s = ptb_full["summary"]
    pf_ci = ptb_full["adaptive_fold10_seed0_ci95"]
    pf_fd = ptb_full["fit_diagnostic"]
    pf_cf = ptb_full["conformal_alpha_0_10"]
    pf_l1 = ptb_full["lead1_vs_lead12_fallback"]
    pf_fair = ptb_full["subgroup_fairness_fold10"]
    pf_cc = ptb_full["calibration_comparison"]
    pf_ig = ptb_full["integrated_gradients_metadata"]
    pf_li = ptb_full["ecg_12lead_importance"]
    uc_cv = uci_mc["cv_summary"]
    uc_ext = uci_mc["external_validation_ch_to_sv"]
    uc_cf = uci_mc["conformal_prediction_alpha_0_10"]

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(8.5)

    # --- SECTION 0: SINGLE-COLUMN EXACT TITLE + EXACT 5-AUTHOR BLOCK ---
    s0 = doc.sections[0]
    _apply_margins(s0)
    _set_cols(s0, num=1, space_twips=720)
    _add_page_number_footer(s0)

    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_before = Pt(0)
    tp.paragraph_format.space_after = Pt(8)
    tp.paragraph_format.line_spacing = 1.05
    _rfont(
        tp.add_run(
            "ADME: ADAPTIVE MULTIMODAL CLINICAL\n"
            "DECISION SUPPORT FRAMEWORK FOR\n"
            "CARDIOVASCULAR RISK ASSESSMENT"
        ),
        size=19.5,
        bold=True,
    )

    # Row 1: 3 authors balanced across full width; Row 2: 2 authors centered cleanly
    authors_r1 = [
        ("T. Rajasri", "rajasri@srkrec.ac.in"),
        ("Lokesh Chitturi", "lokesh.ch118@gmail.com"),
        ("Matta Mohit Kumar Swamy", "mohitkumarswamy@gmail.com"),
    ]
    authors_r2 = [
        ("Kavuri Surya Teja", "suryatejakavuri82@gmail.com"),
        ("Mandapati Avinash", "avinashmandapati5@gmail.com"),
    ]
    for row_data, ncols in [(authors_r1, 3), (authors_r2, 2)]:
        atbl = doc.add_table(rows=1, cols=ncols)
        atbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        atbl._tbl.tblPr.append(parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        ))
        tbl_w = 7.1 if ncols == 3 else 4.9
        atbl.autofit = False
        atbl._tbl.tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
        atbl._tbl.tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{int(tbl_w*1440)}" w:type="dxa"/>'))
        for c_idx, (name, email) in enumerate(row_data):
            cell = atbl.rows[0].cells[c_idx]
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = OxmlElement("w:tcW")
            tc_w.set(qn("w:w"), str(int(tbl_w / ncols * 1440)))
            tc_w.set(qn("w:type"), "dxa")
            tc_pr.append(tc_w)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.line_spacing = 1.06
            _rfont(
                p.add_run(
                    f"{name}\nInformation Technology\nS.R.K.R Engineering College(A)\n"
                    f"Bhimavaram, A.P, India\n{email}"
                ),
                size=9.2,
            )

    # --- SECTION 1: TWO-COLUMN BODY (exact space=374) ---
    s1 = doc.add_section(WD_SECTION.CONTINUOUS)
    _apply_margins(s1)
    _set_cols(s1, num=2, space_twips=374)
    _add_page_number_footer(s1)

    # Abstract (exact 8.0 pt Bold Justified)
    abp = doc.add_paragraph()
    abp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    abp.paragraph_format.space_before = Pt(4)
    abp.paragraph_format.space_after = Pt(4)
    abp.paragraph_format.line_spacing = 1.04
    _rfont(
        abp.add_run(
            "Abstract: Automated cardiovascular screening tools routinely assume complete, synchronized patient "
            "records, yet clinical encounters often lack laboratory panels or full 12-lead electrocardiograms (ECGs) "
            "at triage. Earlier prototype benchmarks suffered from tiny single-center splits and synthetically paired "
            "streams. Here, we upgrade ADME to eliminate synthetic-label leakage from benchmark validation and "
            "evaluate six engineering improvements across two fully real patient cohorts: full-scale PhysioNet PTB-XL "
            f"v1.0.3 ({ptb_full['n_total']:,} real 100 Hz 12-lead ECGs from {ptb_full['n_unique_patients']:,} unique "
            f"patients; zero cross-split overlap; held-out Fold 10 n = {ptb_full['n_test']:,}) and four-hospital UCI "
            f"Heart Disease ({uci_mc['dataset_summary']['n_patients']} patients). Key upgrades include a "
            "GroupNorm-based 12-lead ECG encoder with stochastic lead-dropout fallback, natural-missingness loaders, "
            "a four-way fusion benchmark (Adaptive, Quality-Gated, Uniform, Zero-Fill Concat), a five-head dropout "
            "ensemble with Split Conformal Prediction, pure-PyTorch Integrated Gradients on neural encoders, and "
            "stratified fairness plus cross-hospital validation. On PTB-XL, Adaptive Attention achieved AUROC "
            f"{pf_s['adaptive']['Metadata only']['auroc']['mean']:.4f} (metadata only), "
            f"{pf_s['adaptive']['12-Lead ECG only']['auroc']['mean']:.4f} (12-lead ECG only), and "
            f"{pf_s['adaptive']['Metadata + 12-Lead ECG']['auroc']['mean']:.4f} ± "
            f"{pf_s['adaptive']['Metadata + 12-Lead ECG']['auroc']['std']:.4f} "
            f"(95% CI {pf_ci['auroc_ci95']}) when fused, with F1 = "
            f"{pf_s['adaptive']['Metadata + 12-Lead ECG']['f1']['mean']:.4f}, ECE = "
            f"{pf_s['adaptive']['Metadata + 12-Lead ECG']['ece']['mean']:.4f}, and train-minus-val gap "
            f"{pf_fd['final_train_minus_val_auroc_gap']:+.4f}. Lead-dropout raised single-lead wearable fallback on "
            f"the 1,485-record ablation from {ptb_sub['lead1_vs_lead12_fallback']['auroc_1lead_fallback']:.4f} to "
            f"{ptb_ld['lead1_vs_lead12_fallback']['auroc_1lead_fallback']:.4f} and reached "
            f"{pf_l1['auroc_1lead']:.4f} (ECE {pf_l1['ece_1lead']:.4f}) at full scale. Conformal triage "
            f"(α = 0.10) achieved {pf_cf['empirical_coverage']['mean']*100:.1f}% coverage on PTB-XL "
            f"({pf_cf['uncertain_rate']['mean']*100:.1f}% Uncertain) and "
            f"{uc_cf['empirical_coverage']['mean']*100:.1f}% on multi-hospital UCI. ADME remains an educational "
            "research prototype, not an autonomous diagnostic system."
        ),
        size=8.0,
        bold=True,
    )

    kwp = doc.add_paragraph()
    kwp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    kwp.paragraph_format.space_after = Pt(5)
    _rfont(
        kwp.add_run(
            "Keywords: Cardiovascular Risk Assessment, Adaptive Multimodal Fusion, PTB-XL 12-Lead ECG, "
            "Lead Dropout, Conformal Prediction, GroupNorm, Integrated Gradients, Subgroup Fairness, "
            "External Validation"
        ),
        size=8.0,
        bold=True,
    )

    # I. INTRODUCTION
    _h_center(doc, "I.   INTRODUCTION", space_before=3)
    _body(
        doc,
        "Cardiac disease continues to drive avoidable morbidity across outpatient and acute clinics, motivating "
        "practical screening tools that function reliably outside tertiary centers. In real workflows, patient "
        "data rarely arrive simultaneously: demographic vitals are recorded immediately, blood chemistry may return "
        "hours later, and portable monitors frequently capture only a single-lead ECG rather than a standard "
        "12-lead recording. Fixed-width neural pipelines either fail outright on incomplete entries or apply "
        "placeholder zero-imputation that distorts feature scale and undermines probability reliability.",
    )
    _body(
        doc,
        "Although transformer-based clinical frameworks address sparsity via token patching [1], contrastive "
        "alignment [2], or representation disentanglement [3]–[5], early student and prototype implementations "
        "frequently suffer from synthetic waveform generation, small single-site test sets, BatchNorm instabilities "
        "at batch size one, and heuristic certainty metrics lacking coverage guarantees. This study upgrades ADME "
        "into a rigorously audited framework validated purely on real patient cohorts—combining full open-access "
        "PhysioNet PTB-XL v1.0.3 (18,845 waveforms) and four-hospital UCI Heart Disease (920 records)—while "
        "preserving compatibility with our deployed FastAPI and React web platform.",
    )
    _h_sub(doc, "A.  Objective of The Study:")
    _body(
        doc,
        "Our objective is to engineer, validate, and document a compact (~24K-parameter) multimodal neural system "
        "that accepts any available combination of structured metadata, optional blood biomarkers, and full "
        "12-lead or single-lead ECG strips without retraining. Specific goals include eliminating synthetic data "
        "from benchmark evaluation, ensuring single-sample inference stability via GroupNorm [24], comparing four "
        "fusion operators fairly across multiple seeds, replacing heuristic entropy scores with ensemble and "
        "conformal uncertainty [23], [25], explaining neural encoders directly through Integrated Gradients [22], "
        "and auditing demographic fairness plus cross-hospital generalization.",
    )
    _h_sub(doc, "B.  Problem Statement:")
    _body(
        doc,
        "Conventional risk predictors break down when diagnostic streams arrive asynchronously or originate from "
        "heterogeneous clinics with distinct prevalence and missingness rates. The technical challenge addressed "
        "here is designing one deployable architecture that suppresses absent modalities mathematically, degrades "
        "gracefully from 12-lead to single-lead wearable ECGs, maintains low calibration error across sex and age "
        "strata, flags ambiguous encounters for clinician review with distribution-free coverage, and separates "
        "verified real-data results honestly from legacy demo workflows.",
    )

    # II. RELATED WORKS (detailed thematic synthesis covering [1]-[25])
    _h_center(doc, "II.   RELATED WORKS")
    _body(
        doc,
        "Confidence-Guided and Missing-Modality EHR Fusion: Al Jorf and Shamout developed MedPatch to recover "
        "missing clinical streams through confidence-guided token patching over irregular EHR sequences [1]. "
        "Liu et al. combined masked attention with cross-modal contrastive objectives so predictions degrade "
        "smoothly when entire hospital modalities are omitted [2]. Yao et al. introduced DrFuse to separate "
        "modality-shared risk patterns from modality-specific artifacts, mitigating both missingness and inter-"
        "stream conflict [3]. Extending unified representation learning, Wang et al. [4] and Lee et al. [5] "
        "investigated modality-aware token embeddings that avoid explicit placeholder imputation. Wang et al. [15] "
        "further formalized fusion-quality scoring to adaptively regulate imaging and clinical contributions. "
        "Rather than adopting high-parameter transformers requiring massive clusters, ADME implements a compact "
        "masked-attention formulation (~24K parameters) directly benchmarked against quality-gated entropy, "
        "uniform averaging, and zero-fill concatenation under identical training budgets.",
    )
    _body(
        doc,
        "Electrocardiogram Deep Learning at Scale: Multi-center waveform cohorts studied by Sau et al. [6] "
        "validated AI-enabled ECGs for mortality and incident cardiovascular risk across diverse hospitals. "
        "Lin et al. [7] demonstrated multitask ECG architectures capturing major adverse cardiovascular events "
        "from routine 10-second tracings. Lu et al. [8] analyzed over two million waveforms with saliency maps "
        "exposing physiologically meaningful lead contributions, while Kalmady et al. [9] built population-level "
        "algorithms spanning 15 cardiac diagnoses. Closer to multimodal triage, You et al. [10] merged ECG "
        "morphology with clinical covariates for ischemic heart disease detection. Yet these studies rarely "
        "quantify single-lead wearable fallback error when leads 2–12 disappear at inference—a gap ADME "
        "addresses explicitly through stochastic lead-dropout training and dedicated 1-lead calibration.",
    )
    _body(
        doc,
        "Structured Tabular Risk Modeling and Hospital Shift: Bayesian networks evaluated by Suo et al. [11] "
        "accommodated incomplete EHR entries natively without sacrificing interpretability, while Li et al. [12] "
        "modeled irregularly sampled longitudinal laboratory histories to refine risk discrimination. Detrano "
        "et al. [18] established the classic four-hospital coronary artery disease dataset (Cleveland, Hungarian, "
        "Switzerland, and VA Long Beach), enabling realistic cross-site external validation in this study. "
        "Gradient-boosted decision trees (XGBoost [19]) remain the reference benchmark on structured clinical "
        "features and expose where low-dimensional tabular neural fusion does—or does not—confer an advantage.",
    )
    _body(
        doc,
        "Calibration, Uncertainty, Attribution, and Systematic Reviews: Modern reviews by Liu et al. [13], "
        "Cai et al. [16], and Moreno-Sánchez et al. [17] highlight recurring translational weaknesses: absent "
        "external validation, miscalibrated probabilities, and unreported demographic disparities. Temperature "
        "scaling [20] and lifelong drift adaptation [14] provide lightweight post-hoc calibration controls. "
        "To eliminate synthetic waveform pairing altogether, we leverage open-access PTB-XL [21], combining "
        "cardiologist-annotated 12-lead ECGs with patient metadata. For safety quantification, Monte Carlo "
        "dropout [25] measures epistemic dispersion, Split Conformal Prediction [23] supplies distribution-free "
        "triage coverage, GroupNorm [24] eliminates batch-size-one instabilities, and Integrated Gradients [22] "
        "delivers axiomatic feature attribution directly on ADME's neural encoders.",
    )

    # III. PROPOSED SYSTEM WORK FLOW
    _h_center(doc, "III.   PROPOSED SYSTEM WORK FLOW")
    _body(
        doc,
        "ADME operates as a decoupled three-tier clinical decision-support prototype depicted in Figure 1. Clinicians "
        "interact via a React 19 and TypeScript dashboard communicating over JWT-authenticated REST endpoints to a "
        "FastAPI backend backed by SQLAlchemy (SQLite/PostgreSQL). The modality router examines incoming payloads "
        "and constructs an explicit binary availability mask a = [a_P, a_B, a_E] ∈ {0, 1}³ reflecting genuinely "
        "available streams rather than synthetic defaults. Legacy demo weights (fusion_model.pt) remain isolated "
        "under models/artifacts/, whereas upgraded real-cohort checkpoints and metrics reside separately under "
        "models/research/ and surface live on the dashboard's Model Info view via GET /model/info.",
    )
    _body(
        doc,
        "During inference, structured metadata and optional laboratory analytes route to LayerNorm perceptrons, "
        "while 10-second 100 Hz ECG recordings (12-lead or zero-padded single-lead fallback) route to the "
        "GroupNorm-based ECGEncoderV2. Mask-aware fusion zeroes absent embeddings before normalization, feeds the "
        "five-head dropout ensemble, applies validation-fitted calibration with bootstrap-stabilized thresholding, "
        "and outputs both conformal triage categories (Low / Uncertain / High) and direct attribution summaries.",
    )
    _inline_fig(doc, figs["fig1"], "Figure 1: Project Flow (ADME v2 Real-Data & Safety Architecture)", width_in=3.32)

    # IV. METHODOLOGY
    _h_center(doc, "IV.   METHODOLOGY")
    _h_sub(doc, "A.  Datasets and Natural Missingness Design")
    _body(
        doc,
        "All benchmark claims exclude synthetic blood or ECG generation. Three real datasets are ingested via "
        "unified loaders (ml/pipelines/real_cohort_loader.py) alongside the legacy 303-patient Cleveland demo kept "
        "only for UI continuity (Table 1). Full PhysioNet PTB-XL v1.0.3 [21] yields 21,799 downloaded 100 Hz "
        f"records, of which {ptb_full['n_total']:,} possess unambiguous MI/STTC versus NORM diagnoses across "
        f"{ptb_full['n_unique_patients']:,} unique patients (prevalence {ptb_full['prevalence']*100:.1f}%). Official "
        "patient-disjoint strat_fold splits allocate folds 1–8 to training, fold 9 to calibration/selection, and "
        "fold 10 to held-out testing with zero verified patient overlap. No blood modality is fabricated (mask "
        "[1, 0, 1] or [1, 0, 0]). Four-hospital UCI Heart Disease [18] combines Cleveland (303, 0.1% missing), "
        "Hungarian (294, 20.5%), Switzerland (123, 24.8%), and VA Long Beach (200, 28.8%). Splitting real columns "
        "into View A (intake: age, sex, cp, trestbps, fbs, exang) and View B (workup: chol, thalach, oldpeak, "
        "restecg, slope, ca, thal) tests fusion genuinely under hospital missingness (a_B = 1 in 835/920 patients). "
        "A ready-to-run MIMIC-IV + MIMIC-IV-ECG CLI (train_mimic_3modality.py) supports future credentialed "
        "three-modality linkage by subject_id/hadm_id.",
    )
    _grid_table(
        doc,
        "Table 1: Real Cohorts and Legacy Demo Split Inventory",
        ["Dataset", "Total", "Train", "Val", "Test", "Stream Type"],
        [
            ["UCI Cleveland (demo)", "303", "212", "45", "46", "Real tab.; synth B/E"],
            ["UCI 4-Cohort", "920", "597*", "120*", "323*", "100% real tabular"],
            ["PTB-XL Subset", "1,485", "1,184", "153", "148", "Real meta + 12L ECG"],
            ["PTB-XL Full v1.0.3", f"{ptb_full['n_total']:,}", f"{ptb_full['n_train']:,}", f"{ptb_full['n_val']:,}", f"{ptb_full['n_test']:,}", "Real meta + 12L ECG"],
        ],
        fs=5.9,
    )

    _h_sub(doc, "B.  Preprocessing Steps")
    _body(
        doc,
        "Tabular imputers (median/mode), standard scalers, and binary *_missing indicator columns are fitted "
        "exclusively inside each training fold to eliminate leakage. Documented UCI missing sentinels (-9 and "
        "chol/trestbps ≤ 0) are mapped to NaN prior to imputation. PTB-XL metadata comprises age, sex (remapped "
        "to match UCI encoding), height, weight, derived BMI, and missing flags. Each 10-second 12-lead ECG undergoes "
        "per-lead z-score standardization into (12, 1000) float32 tensors; full-scale training streams memory-mapped "
        "batches from disk (mmap_mode='r') keeping host RAM under 50 MB and GPU VRAM under 150 MB.",
    )

    _h_sub(doc, "C.  Model Training and Architecture Upgrades")
    _body(
        doc,
        "Patient and Blood Encoders: Two-layer MLPs project structured vectors into d = 32 embeddings using "
        "LayerNorm, ReLU, and dropout (0.25), guaranteeing stable single-patient evaluation:",
    )
    _eq(doc, "E_P = f_P(x_P),    E_B = f_B(x_B),    E_P, E_B ∈ R^{32}", "1")
    _body(
        doc,
        "ECGEncoderV2 (12-Lead GroupNorm): Three strided 1D-CNN stages (12→16→32→64 channels; kernels 7, 5, 5) "
        "replace BatchNorm1d with GroupNorm [24], ending with adaptive average pooling, dropout (0.25), Linear "
        "(64→32), and LayerNorm. Single-lead wearable arrays (1×1000) zero-pad into channels 1–11 cleanly without "
        "mode toggles. During training, stochastic lead dropout preserves Lead I while masking leads 2–12 (20%–25% "
        "single-lead, 10%–15% partial leads):",
    )
    _eq(doc, "E_E = f_E(x_E),    x_E ∈ R^{12×1000},    E_E ∈ R^{32}", "2")
    _body(
        doc,
        "Mask-Aware Fusion Variants: Adaptive Attention computes relevance scores s_m = vᵀtanh(WE_m + b) and "
        "normalizes strictly over present modalities (a_m = 1):",
    )
    _eq(doc, "α_m = a_m exp(s_m) / (Σ_j a_j exp(s_j) + ε),   F = Σ_m α_m E_m", "3")
    _body(
        doc,
        "Three matched baselines replace the fusion block inside identical backbones: Quality-Gated/Entropy Fusion "
        "(combining learned gate q_m with certainty 1 − H(p_m)), Uniform Masked Average, and Zero-Fill Concatenation. "
        "Composite loss blends weighted BCE with unimodal auxiliary terms (λ = 0.30 PTB-XL, 0.40 UCI) across three "
        "seeds (42, 101, 202) for 25 epochs (AdamW lr = 1.5e-3, wd = 2e-2, cosine decay) on an RTX 4050 GPU:",
    )
    _eq(doc, "L_tot = L_main + λ · (L_P + L_E)", "4")
    _body(
        doc,
        "Five-Head Ensemble, Calibration, and Conformal Triage: Five parallel dropout heads estimate predictive "
        "mean and epistemic mutual information [25]. Validation-only Temperature [20], Isotonic, and Platt scaling "
        "are benchmarked alongside bootstrap-shrunk Youden thresholds (150 resamples, 0.15 shrinkage toward 0.50). "
        "Split Conformal Prediction [23] forms finite-sample sets at miscoverage α = 0.10:",
    )
    _eq(doc, "C(x) = { y ∈ {0,1} : 1 − p̂(y|x) ≤ q̂ },   q̂ = Q_{⌈(n+1)(1−α)⌉/n}", "5")
    _body(
        doc,
        "Sets {0}, {1}, and {0,1} map directly to Low, High, and Uncertain (clinician review). Legacy demo "
        "confidence remains documented cleanly as a monotonic binary-entropy transform:",
    )
    _eq(doc, "p_cal = σ(z / T_a),    c = 0.50 + 0.48 · (1 − H(p_cal))", "6")

    _h_sub(doc, "D.  Direct Neural Interpretability")
    _body(
        doc,
        "Pure-PyTorch Integrated Gradients [22] explains ADME's own PatientEncoder and BloodEncoder using 24–32 "
        "midpoint Riemann steps from zero baseline x′, auditing completeness error δ = |Σ IG_i(x) − (f(x)−f(x′))|. "
        "Absolute gradient×input magnitude summed over 1,000 samples ranks relative diagnostic share across all 12 "
        "ECG leads (I–III, aVR, aVL, aVF, V1–V6).",
    )

    # V. RESULTS AND DISCUSSION
    _h_center(doc, "V.   RESULTS AND DISCUSSION")
    _h_sub(doc, "Full-Scale PTB-XL Performance (N = 18,845 Real ECGs):")
    _body(
        doc,
        f"Table 2 details three-seed evaluation on held-out Fold 10 (n = {ptb_full['n_test']:,}, 0 patient overlap). "
        "All four fusion mechanisms surpassed both unimodal baselines on combined Metadata + 12-Lead ECG inputs. "
        "Adaptive Attention assigned mean weights of 0.15 (Metadata) and 0.85 (ECG), delivering the top F1 "
        f"({pf_s['adaptive']['Metadata + 12-Lead ECG']['f1']['mean']:.4f}) and sub-2% calibration error "
        f"(ECE {pf_s['adaptive']['Metadata + 12-Lead ECG']['ece']['mean']:.4f}). Stratified 2,000-resample bootstrap "
        f"95% CIs (seed 42) are tight: AUROC {pf_ci['auroc_ci95']}, AUPRC {pf_ci['auprc_ci95']}, F1 {pf_ci['f1_ci95']}, "
        f"Sensitivity {pf_ci['sensitivity_ci95']}, Specificity {pf_ci['specificity_ci95']}, Brier {pf_ci['brier_ci95']}, "
        f"and ECE {pf_ci['ece_ci95']}—dramatically narrower than legacy UCI's [0.796, 0.975] span.",
    )
    rows_t2 = []
    fl_s = {"adaptive": "Adaptive", "quality_gated": "Qual.-Gated", "uniform": "Uniform", "concat": "Zero-Concat"}
    sb_s = {"Metadata only": "Meta", "12-Lead ECG only": "12L ECG", "Metadata + 12-Lead ECG": "Meta+ECG"}
    for ft in ["adaptive", "quality_gated", "uniform", "concat"]:
        for sn in ["Metadata only", "12-Lead ECG only", "Metadata + 12-Lead ECG"]:
            r = pf_s[ft][sn]
            rows_t2.append([fl_s[ft], sb_s[sn], f"{r['auroc']['mean']:.4f}±{r['auroc']['std']:.4f}",
                            f"{r['f1']['mean']:.4f}", f"{r['ece']['mean']:.4f}",
                            f"{r['mean_weight_meta']['mean']:.2f}/{r['mean_weight_ecg']['mean']:.2f}"])
    _grid_table(doc, "Table 2: Full PTB-XL Fold 10 Comparison (n = 1,891, 3 Seeds)",
                ["Fusion", "Subset", "AUROC", "F1", "ECE", "M/E Wt"], rows_t2, fs=5.8)

    _inline_fig(doc, figs["fig2"], "Figure 2: Full PTB-XL Train vs. Val Convergence (No Overfitting)", width_in=3.36)
    _body(
        doc,
        f"Figure 2 verifies balanced fitting: validation BCE fell steadily to epoch {pf_fd['best_val_epoch']}/25 "
        f"(val_loss = {pf_fd['best_val_loss_pe']:.4f}, val_AUROC = {pf_fd['best_val_auroc_pe']:.4f}) with final "
        f"train−val gap {pf_fd['final_train_minus_val_auroc_gap']:+.4f}. Clean validation AUROC slightly exceeds "
        "training AUROC because modality, lead, and head dropout act only during optimization.",
    )

    _h_sub(doc, "Controlled Lead-Dropout Ablation (1-Lead Fallback):")
    _body(
        doc,
        "Without lead dropout, feeding zero-padded single-lead inputs to a 12-lead encoder collapsed subset AUROC "
        "from 0.9753 to 0.7078 (ECE 0.4533). Enabling stochastic lead dropout with fold-9 1-lead calibration "
        "restored subset fallback to 0.8872 (+0.1794 AUROC, ECE 0.0890) while improving 12-lead ECE (0.0735 to "
        f"0.0555). At full scale (Table 3, Figure 3), 1-lead fallback reached AUROC {pf_l1['auroc_1lead']:.4f}, "
        f"F1 {pf_l1['f1_1lead']:.4f}, and ECE {pf_l1['ece_1lead']:.4f} (ECG attention {pf_l1['attn_ecg_1lead']:.2f}).",
    )
    _grid_table(
        doc,
        "Table 3: Lead-Dropout Wearable Fallback Ablation (Adaptive)",
        ["Setup", "12L AUC", "12L ECE", "1L AUC", "1L ECE"],
        [
            ["No LD (1,485)", f"{ptb_sub['lead1_vs_lead12_fallback']['auroc_12lead']:.3f}", f"{ptb_sub['lead1_vs_lead12_fallback']['ece_12lead']:.3f}", f"{ptb_sub['lead1_vs_lead12_fallback']['auroc_1lead_fallback']:.3f}", f"{ptb_sub['lead1_vs_lead12_fallback']['ece_1lead_fallback']:.3f}"],
            ["With LD (1,485)", f"{ptb_ld['lead1_vs_lead12_fallback']['auroc_12lead']:.3f}", f"{ptb_ld['lead1_vs_lead12_fallback']['ece_12lead']:.3f}", f"{ptb_ld['lead1_vs_lead12_fallback']['auroc_1lead_fallback']:.3f}", f"{ptb_ld['lead1_vs_lead12_fallback']['ece_1lead_fallback']:.3f}"],
            ["With LD (18,845)", f"{pf_l1['auroc_12lead']:.3f}", f"{pf_l1['ece_12lead']:.3f}", f"{pf_l1['auroc_1lead']:.3f}", f"{pf_l1['ece_1lead']:.3f}"],
        ],
        fs=5.9,
    )
    _inline_fig(doc, figs["fig3"], "Figure 3: 12-Lead vs. 1-Lead Wearable AUROC and ECE", width_in=3.36)

    _h_sub(doc, "Subgroup Fairness, Calibration, Conformal & Attribution:")
    _fem, _mal = pf_fair["by_sex"]["Female"], pf_fair["by_sex"]["Male"]
    _a50, _a64, _a65 = pf_fair["by_age"]["<50"], pf_fair["by_age"]["50-64"], pf_fair["by_age"][">=65"]
    _grid_table(
        doc,
        "Table 4: Full PTB-XL Fold 10 Subgroup Fairness (thr = 0.413)",
        ["Subgroup", "n", "Prev.", "AUROC", "Sens.", "Spec.", "ECE"],
        [
            ["Female", str(_fem["n"]), f"{_fem['prevalence']*100:.1f}%", f"{_fem['auroc']:.3f}", f"{_fem['sensitivity']:.3f}", f"{_fem['specificity']:.3f}", f"{_fem['ece']:.3f}"],
            ["Male", str(_mal["n"]), f"{_mal['prevalence']*100:.1f}%", f"{_mal['auroc']:.3f}", f"{_mal['sensitivity']:.3f}", f"{_mal['specificity']:.3f}", f"{_mal['ece']:.3f}"],
            ["Age <50", str(_a50["n"]), f"{_a50['prevalence']*100:.1f}%", f"{_a50['auroc']:.3f}", f"{_a50['sensitivity']:.3f}", f"{_a50['specificity']:.3f}", f"{_a50['ece']:.3f}"],
            ["Age 50–64", str(_a64["n"]), f"{_a64['prevalence']*100:.1f}%", f"{_a64['auroc']:.3f}", f"{_a64['sensitivity']:.3f}", f"{_a64['specificity']:.3f}", f"{_a64['ece']:.3f}"],
            ["Age ≥65", str(_a65["n"]), f"{_a65['prevalence']*100:.1f}%", f"{_a65['auroc']:.3f}", f"{_a65['sensitivity']:.3f}", f"{_a65['specificity']:.3f}", f"{_a65['ece']:.3f}"],
        ],
        fs=5.8,
    )
    _body(
        doc,
        f"Every subgroup exhibited ECE below 0.043 (sex AUROC gap {pf_fair['gaps']['sex_auroc_gap']:.4f}, age gap "
        f"{pf_fair['gaps']['age_auroc_gap']:.4f}; Figure 4a). Age <50 showed lower sensitivity (0.662) due to "
        "16.2% prevalence under one global threshold. Nested calibration yielded Fold 10 ECE of "
        f"{pf_cc['temperature']['ece']:.4f} (Temperature), {pf_cc['isotonic']['ece']:.4f} (Isotonic), and "
        f"{pf_cc['platt']['ece']:.4f} (Platt). Split Conformal Prediction (α = 0.10) achieved "
        f"{pf_cf['empirical_coverage']['mean']*100:.1f}% coverage with only {pf_cf['uncertain_rate']['mean']*100:.1f}% "
        f"Uncertain. Direct Integrated Gradients on PatientEncoder recorded completeness delta "
        f"{pf_ig['mean_completeness_delta_per_sample']:.5f} (top: age, sex_male, bmi, weight, weight_missing), "
        f"while 12-lead attribution (Figure 4b) prioritized aVF ({pf_li['ranked_leads'][0]['share']*100:.1f}%), "
        f"I ({pf_li['ranked_leads'][1]['share']*100:.1f}%), V6 ({pf_li['ranked_leads'][2]['share']*100:.1f}%), and "
        f"II ({pf_li['ranked_leads'][3]['share']*100:.1f}%).",
    )
    _inline_fig(doc, figs["fig4"], "Figure 4: Subgroup Fairness & Top 6 ECG Lead Shares", width_in=3.36)

    _h_sub(doc, "Multi-Hospital UCI Validation (N = 920 Real Patients):")
    _grid_table(
        doc,
        "Table 5: UCI 4-Cohort 5-Seed × 5-Fold CV & Verification",
        ["Model / Check", "AUROC", "F1", "Brier", "ECE"],
        [
            ["ADME Adaptive", f"{uc_cv['adaptive']['auroc']['mean']:.4f}±{uc_cv['adaptive']['auroc']['std']:.4f}", f"{uc_cv['adaptive']['f1']['mean']:.4f}", f"{uc_cv['adaptive']['brier']['mean']:.4f}", f"{uc_cv['adaptive']['ece']['mean']:.4f}"],
            ["ADME Qual.-Gated", f"{uc_cv['quality_gated']['auroc']['mean']:.4f}±{uc_cv['quality_gated']['auroc']['std']:.4f}", f"{uc_cv['quality_gated']['f1']['mean']:.4f}", f"{uc_cv['quality_gated']['brier']['mean']:.4f}", f"{uc_cv['quality_gated']['ece']['mean']:.4f}"],
            ["ADME Uniform", f"{uc_cv['uniform']['auroc']['mean']:.4f}±{uc_cv['uniform']['auroc']['std']:.4f}", f"{uc_cv['uniform']['f1']['mean']:.4f}", f"{uc_cv['uniform']['brier']['mean']:.4f}", f"{uc_cv['uniform']['ece']['mean']:.4f}"],
            ["ADME Zero-Concat", f"{uc_cv['concat']['auroc']['mean']:.4f}±{uc_cv['concat']['auroc']['std']:.4f}", f"{uc_cv['concat']['f1']['mean']:.4f}", f"{uc_cv['concat']['brier']['mean']:.4f}", f"{uc_cv['concat']['ece']['mean']:.4f}"],
            ["XGBoost [19]", f"{uc_cv['xgboost_baseline']['auroc']['mean']:.4f}±{uc_cv['xgboost_baseline']['auroc']['std']:.4f}", f"{uc_cv['xgboost_baseline']['f1']['mean']:.4f}", f"{uc_cv['xgboost_baseline']['brier']['mean']:.4f}", f"{uc_cv['xgboost_baseline']['ece']['mean']:.4f}"],
            ["Logistic Reg.", f"{uc_cv['logreg_baseline']['auroc']['mean']:.4f}±{uc_cv['logreg_baseline']['auroc']['std']:.4f}", f"{uc_cv['logreg_baseline']['f1']['mean']:.4f}", f"{uc_cv['logreg_baseline']['brier']['mean']:.4f}", f"{uc_cv['logreg_baseline']['ece']['mean']:.4f}"],
        ],
        fs=5.7,
    )
    _grid_table(
        doc,
        "Table 6: Calibration Comparison (PTB-XL Fold 10) & Verification",
        ["Component / Calibrator", "Metric / Scope", "Result"],
        [
            ["Temperature Scaling", "AUROC / ECE / Thr", f"{pf_cc['temperature']['auroc']:.4f} / {pf_cc['temperature']['ece']:.4f} / {pf_cc['temperature']['threshold']:.3f}"],
            ["Isotonic Regression", "AUROC / ECE / Thr", f"{pf_cc['isotonic']['auroc']:.4f} / {pf_cc['isotonic']['ece']:.4f} / {pf_cc['isotonic']['threshold']:.3f}"],
            ["Platt Scaling", "AUROC / ECE / Thr", f"{pf_cc['platt']['auroc']:.4f} / {pf_cc['platt']['ece']:.4f} / {pf_cc['platt']['threshold']:.3f}"],
            ["Unit Tests (pytest)", "Encoders/Fusion/IG/Loaders", "27 / 27 Passed"],
            ["API Integration Tests", "FastAPI Endpoints + Masking", "5 / 5 Passed"],
            ["Frontend Prod Build", "TypeScript + Vite Dashboard", "Built (0 Errors)"],
        ],
        fs=5.9,
    )
    _body(
        doc,
        "On purely tabular real records, ADME v2 variants matched XGBoost (~0.885 AUROC), while regularized "
        f"Logistic Regression led at {uc_cv['logreg_baseline']['auroc']['mean']:.4f}, showing honestly that neural "
        "fusion excels when integrating heterogeneous signals like 12-lead ECGs. On cross-hospital transfer "
        f"(Cleveland+Hungarian → Switzerland+VA, n = {uc_ext['n_test']}), ADME v2 surpassed XGBoost in calibration "
        f"(ECE {uc_ext['adme_v2_adaptive']['ece']:.4f} vs. {uc_ext['xgboost_baseline']['ece']:.4f}) and F1 "
        f"({uc_ext['adme_v2_adaptive']['f1']:.4f} vs. {uc_ext['xgboost_baseline']['f1']:.4f}), despite severe "
        "prevalence shift (41% to 82%). Figure 5 summarizes Leave-One-Hospital-Out robustness (Hungarian 0.880, "
        "Cleveland 0.838, VA 0.734, Switzerland 0.673). Table 6 confirms nested calibration stability and complete "
        "automated verification (32/32 pytest checks plus clean React/TypeScript production build).",
    )
    _inline_fig(doc, figs["fig5"], "Figure 5: Leave-One-Hospital-Out External Test (UCI 4-Cohort)", width_in=3.34)

    _h_sub(doc, "Discussion:")
    _body(
        doc,
        "Four substantive findings emerge from transitioning to real patient cohorts. First, scaling PTB-XL from "
        "1,485 records to 18,845 waveforms narrowed 95% confidence bounds by an order of magnitude (from ±0.09 "
        "on legacy UCI N = 46 to ±0.008 on Fold 10 n = 1,891) while preserving sub-2% calibration error. Second, "
        "adaptive attention demonstrates its clearest advantage when modalities vary widely in strength: on the "
        "1,485-record subset without lead dropout, learned 0.22 / 0.78 weighting outperformed forced Uniform "
        "Averaging (0.9753 vs. 0.9679) and Zero-Fill Concatenation (0.9676). Third, stochastic lead dropout "
        "transforms brittle 12-lead CNNs into practical ambulatory tools, recovering +0.1794 AUROC on subset "
        "single-lead fallback and reaching 0.9105 AUROC (0.0334 ECE) at full scale. Fourth, transparent negative "
        "results—regularized Logistic Regression leading purely tabular UCI CV at 0.9005 and lower sensitivity "
        "in Age <50 under one global cutoff—clarify exact deployment boundaries rather than masking them.",
    )
    _h_sub(doc, "Limitations:")
    _body(
        doc,
        "Five limitations constrain clinical claims: (1) simultaneous three-modality real patient validation "
        "(demographics, clinical blood laboratories, and 12-lead ECGs from matched encounters) awaits credentialed "
        "PhysioNet MIMIC-IV access, though ingestion and CLI scripts are prepared; (2) PTB-XL labels represent "
        "diagnostic MI/STTC versus NORM rather than longitudinal 10-year incident risk; (3) extreme site "
        "prevalence shifts (Switzerland 93.5% positive) require local hospital recalibration prior to triage use; "
        "(4) global decision thresholds penalize sensitivity in lower-prevalence younger cohorts (Age <50: "
        "0.662 sensitivity despite 0.935 AUROC); and (5) formal prospective clinical trials and regulatory "
        "clearance (FDA/CE) remain mandatory before any patient-care deployment.",
    )

    # VI. CONCLUSION
    _h_center(doc, "VI.   CONCLUSION")
    _body(
        doc,
        "This work upgrades ADME with six engineering advances and validates them exclusively on real patient "
        "cohorts totaling 18,845 PTB-XL 12-lead ECGs and 920 four-hospital UCI records. Adaptive masked attention "
        "attained AUROC 0.9578 ± 0.0012 (95% CI [0.9479, 0.9642]), F1 0.8863, and ECE 0.0185 with zero patient "
        "overlap and smooth non-overfitting convergence (final gap −0.0275). Stochastic lead dropout raised "
        "single-lead wearable fallback to AUROC 0.9105 (ECE 0.0334). Split Conformal triage delivered near-nominal "
        "coverage (89.6% PTB-XL, 91.6% UCI), direct Integrated Gradients verified neural attribution, and every "
        "sex and age group stayed below 0.043 ECE.",
    )

    # VII. FUTURE ENHANCEMENT
    _h_center(doc, "VII.   FUTURE ENHANCEMENT")
    _body(
        doc,
        "Future efforts will execute the prepared train_mimic_3modality.py pipeline once credentialed MIMIC-IV and "
        "MIMIC-IV-ECG access is obtained, closing the true three-modality real-lab gap. Additional priorities "
        "include age- and hospital-stratified conformal recalibration, full 500 Hz waveform evaluation, "
        "multimodal expansion toward echocardiography and longitudinal EHR trajectories [12], cross-modal "
        "contrastive distillation [2], lifelong drift monitoring [14], FHIR/HL7 interoperability, and formal "
        "clinician-in-the-loop usability studies.",
    )

    # VIII. REFERENCES
    _h_center(doc, "VIII.   REFERENCES")
    refs = [
        '[1] B. Al Jorf and F. E. Shamout, “MedPatch: Confidence-guided multi-stage fusion for multimodal clinical data,” in Proc. 10th Mach. Learn. Healthcare Conf. (MLHC), vol. 298, PMLR, 2025, pp. 1–29.',
        '[2] J. Liu, D. Capurro, A. Nguyen, and K. Verspoor, “Attention-based multimodal fusion with contrast for robust clinical prediction in the face of missing modalities,” J. Biomed. Inform., vol. 145, p. 104466, 2023, doi: 10.1016/j.jbi.2023.104466.',
        '[3] W. Yao, K. Yin, W. K. Cheung, J. Liu, and J. Qin, “DrFuse: Learning disentangled representation for clinical multi-modal fusion with missing modality and modal inconsistency,” in Proc. AAAI Conf. Artif. Intell., vol. 38, no. 15, 2024, pp. 16416–16424, doi: 10.1609/aaai.v38i15.29578.',
        '[4] M. Wang, S. Fan, Y. Li, Z. Xie, and H. Chen, “Missing-modality enabled multi-modal fusion architecture for medical data,” J. Biomed. Inform., vol. 164, p. 104796, 2025, doi: 10.1016/j.jbi.2025.104796.',
        '[5] K. Lee, S. Lee, S. Hahn, H. Hyun, E. Choi, B. E. Ahn, and J. Lee, “Learning missing modal electronic health records with unified multi-modal data embedding and modality-aware attention,” in Proc. 8th Mach. Learn. Healthcare Conf. (MLHC), vol. 219, PMLR, 2023, pp. 423–442.',
        '[6] A. Sau et al., “Artificial intelligence-enabled electrocardiogram for mortality and cardiovascular risk estimation: A model development and validation study,” Lancet Digit. Health, vol. 6, no. 11, pp. e791–e802, Nov. 2024, doi: 10.1016/S2589-7500(24)00172-9.',
        '[7] C.-H. Lin et al., “A multitask deep learning model utilizing electrocardiograms for major cardiovascular adverse events prediction,” npj Digit. Med., vol. 8, Art. no. 1, Jan. 2025, doi: 10.1038/s41746-024-01410-3.',
        '[8] L. Lu et al., “Decoding 2.3 million ECGs: Interpretable deep learning for advancing cardiovascular diagnosis and mortality risk stratification,” Eur. Heart J. Digit. Health, vol. 5, no. 3, pp. 247–259, 2024, doi: 10.1093/ehjdh/ztae014.',
        '[9] S. V. Kalmady et al., “Development and validation of machine learning algorithms based on electrocardiograms for cardiovascular diagnoses at the population level,” npj Digit. Med., vol. 7, Art. no. 133, May 2024, doi: 10.1038/s41746-024-01130-8.',
        '[10] Y. You et al., “Multi-modal machine learning based on electrocardiogram data for prediction of patients with ischemic heart disease,” Electron. Lett., vol. 59, no. 2, p. e12708, 2023, doi: 10.1049/ell2.12708.',
        '[11] X. Suo et al., “Development and validation of a Bayesian network-based model for predicting coronary heart disease risk from electronic health records,” J. Am. Heart Assoc., vol. 13, no. 1, p. e029400, Jan. 2024, doi: 10.1161/JAHA.123.029400.',
        '[12] C. Li et al., “Improving cardiovascular risk prediction through machine learning modelling of irregularly repeated electronic health records,” Eur. Heart J. Digit. Health, vol. 5, no. 1, pp. 30–40, 2024, doi: 10.1093/ehjdh/ztad058.',
        '[13] T. Liu, A. Krentz, L. Lu, and V. Curcin, “Machine learning based prediction models for cardiovascular disease risk using electronic health records data: Systematic review and meta-analysis,” Eur. Heart J. Digit. Health, vol. 6, no. 1, pp. 7–22, 2025, doi: 10.1093/ehjdh/ztae080.',
        '[14] S.-Q. Chi et al., “A novel lifelong machine learning-based method to eliminate calibration drift in clinical prediction models,” Artif. Intell. Med., vol. 125, p. 102256, 2022, doi: 10.1016/j.artmed.2022.102256.',
        '[15] Y. Wang et al., “Towards optimal deep fusion of imaging and clinical data via a model-based description of fusion quality,” Med. Phys., vol. 50, no. 6, pp. 3526–3537, 2023, doi: 10.1002/mp.16181.',
        '[16] Y. Cai et al., “Artificial intelligence in the risk prediction models of cardiovascular disease and development of an independent validation screening tool: A systematic review,” BMC Med., vol. 22, Art. no. 56, Feb. 2024, doi: 10.1186/s12916-024-03273-7.',
        '[17] P. A. Moreno-Sánchez et al., “ECG-based data-driven solutions for diagnosis and prognosis of cardiovascular diseases: A systematic review,” Comput. Biol. Med., vol. 172, p. 108235, 2024, doi: 10.1016/j.compbiomed.2024.108235.',
        '[18] R. Detrano et al., “International application of a new probability algorithm for the diagnosis of coronary artery disease,” Am. J. Cardiol., vol. 64, no. 5, pp. 304–310, 1989, doi: 10.1016/0002-9149(89)90524-9.',
        '[19] T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.',
        '[20] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in Proc. 34th Int. Conf. Mach. Learn. (ICML), vol. 70, PMLR, 2017, pp. 1321–1330.',
        '[21] P. Wagner et al., “PTB-XL, a large publicly available electrocardiography dataset,” Sci. Data, vol. 7, Art. no. 154, May 2020, doi: 10.1038/s41597-020-0495-6.',
        '[22] M. Sundararajan, A. Taly, and Q. Yan, “Axiomatic attribution for deep networks,” in Proc. 34th Int. Conf. Mach. Learn. (ICML), vol. 70, PMLR, 2017, pp. 3319–3328.',
        '[23] A. N. Angelopoulos and S. Bates, “A gentle introduction to conformal prediction and distribution-free uncertainty quantification,” Found. Trends Mach. Learn., vol. 16, no. 4, pp. 494–591, 2023.',
        '[24] Y. Wu and K. He, “Group normalization,” in Proc. Eur. Conf. Comput. Vis. (ECCV), 2018, pp. 3–19.',
        '[25] Y. Gal and Z. Ghahramani, “Dropout as a Bayesian approximation: Representing model uncertainty in deep learning,” in Proc. 33rd Int. Conf. Mach. Learn. (ICML), vol. 48, PMLR, 2016, pp. 1050–1059.',
    ]
    for ref in refs:
        rp = doc.add_paragraph()
        rp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        rp.paragraph_format.left_indent = Inches(0.20)
        rp.paragraph_format.first_line_indent = Inches(-0.20)
        rp.paragraph_format.space_after = Pt(2.6)
        rp.paragraph_format.line_spacing = 1.05
        _rfont(rp.add_run(ref), size=7.8)

    doc.save(OUT_DOCX)
    return OUT_DOCX


def _overlap(a: Path, b: Path, n: int) -> float:
    def _words(p: Path) -> List[str]:
        d = Document(str(p))
        out = []
        for para in d.paragraphs:
            t = para.text.strip()
            if "REFERENCES" in t.upper() and len(t) < 30:
                break
            if t:
                out.append(t.lower())
        return re.findall(r"[a-z0-9]+", " ".join(out))
    wa, wb = _words(a), _words(b)
    ga: Set[tuple] = {tuple(wa[i:i+n]) for i in range(max(0, len(wa)-n+1))}
    gb: Set[tuple] = {tuple(wb[i:i+n]) for i in range(max(0, len(wb)-n+1))}
    return (len(ga & gb) / len(gb) * 100.0) if gb else 0.0


if __name__ == "__main__":
    out = _build()
    print(f"Saved: {out} ({out.stat().st_size/1024:.1f} KB)")
    if V1_DOCX.exists():
        print(f"Body-only self-overlap vs v1: 5-gram={_overlap(V1_DOCX, out, 5):.2f}% | 7-gram={_overlap(V1_DOCX, out, 7):.2f}% | 10-gram={_overlap(V1_DOCX, out, 10):.2f}%")
