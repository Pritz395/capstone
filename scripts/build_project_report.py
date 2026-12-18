"""Build the Capstone Project Report (through Analysis & Design) as a Word document.

Formatting follows the GITAM template specification:
  * A4, binding (left) margin 2.5 cm, other margins 1.5 cm
  * Times New Roman 12 pt body, 1.5 line spacing, left aligned
  * Chapter headings 14 pt bold caps; section headings 12 pt bold caps;
    sub-section headings 12 pt bold title case; references 11 pt
  * Table titles above tables, figure captions below figures
  * Prefatory pages numbered i, ii, ... ; body numbered 1, 2, ... from Chapter 1

Usage:
  python scripts/build_project_report.py                # placeholder TOC page numbers
  python scripts/build_project_report.py --toc toc.json # TOC numbers from rendered PDF
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "artifacts" / "design"
ART = ROOT / "artifacts"
OUT_DIR = ROOT / "docs" / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "Capstone_Project_Report_Analysis_and_Design.docx"
DOWNLOADS = Path.home() / "Downloads" / "Capstone_Project_Report_Analysis_and_Design.docx"

TITLE = (
    "An Explainable AI Framework for Early Breast Cancer Detection and "
    "Classification Using Advanced Machine Learning and Deep Learning Algorithms"
)

CHAPTERS = [
    ("1", "ABSTRACT"),
    ("2", "INTRODUCTION"),
    ("3", "LITERATURE REVIEW"),
    ("4", "PROBLEM IDENTIFICATION & OBJECTIVES"),
    ("5", "EXISTING SYSTEM"),
    ("6", "PROPOSED SYSTEM"),
    ("7", "SYSTEM ARCHITECTURE"),
    ("8", "TOOLS / TECHNOLOGIES USED"),
    ("9", "CONCLUSION"),
    ("10", "REFERENCES"),
]

BLACK = RGBColor(0, 0, 0)


# --------------------------------------------------------------------------- helpers
def _font(run, size=12, bold=False, italic=False):
    run.font.name = "Times New Roman"
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), "Times New Roman")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = BLACK


def _pf(p, align="left", before=0, after=8, spacing=1.5, keep_next=False):
    p.alignment = {
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
    }[align]
    f = p.paragraph_format
    f.space_before = Pt(before)
    f.space_after = Pt(after)
    if spacing == 1.5:
        f.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    elif spacing == 1:
        f.line_spacing_rule = WD_LINE_SPACING.SINGLE
    else:
        f.line_spacing = spacing
    f.keep_with_next = keep_next
    return p


def para(doc, text, size=12, bold=False, italic=False, align="left", before=0, after=8, spacing=1.5):
    p = doc.add_paragraph()
    _pf(p, align, before, after, spacing)
    r = p.add_run(text)
    _font(r, size, bold, italic)
    return p


def rich(doc, parts, align="left", after=8):
    """parts: list of (text, bold) tuples."""
    p = doc.add_paragraph()
    _pf(p, align, 0, after, 1.5)
    for text, bold in parts:
        _font(p.add_run(text), 12, bold)
    return p


def chapter(doc, num, title, new_page=True):
    """Chapter heading: new page, 14 pt bold caps, bookmark-friendly text."""
    p = doc.add_paragraph()
    p.style = doc.styles["Heading 1"]
    _pf(p, "left", 0, 12, 1.5, keep_next=True)
    p.paragraph_format.page_break_before = new_page
    r = p.add_run(f"{num}. {title.upper()}")
    _font(r, 14, True)
    return p


def section(doc, text):
    p = doc.add_paragraph()
    p.style = doc.styles["Heading 2"]
    _pf(p, "left", 10, 6, 1.5, keep_next=True)
    _font(p.add_run(text.upper()), 12, True)
    return p


def subsection(doc, text):
    p = doc.add_paragraph()
    p.style = doc.styles["Heading 3"]
    _pf(p, "left", 6, 4, 1.5, keep_next=True)
    _font(p.add_run(text), 12, True)
    return p


def bullets(doc, items, numbered=False):
    style = "List Number" if numbered else "List Bullet"
    for item in items:
        p = doc.add_paragraph(style=style)
        _pf(p, "left", 0, 3, 1.5)
        if isinstance(item, tuple):
            _font(p.add_run(item[0]), 12, True)
            _font(p.add_run(item[1]), 12)
        else:
            _font(p.add_run(item), 12)


def figure(doc, path: Path, caption: str, width_in=5.6):
    if not path.exists():
        para(doc, f"[Figure missing: {path.name}]", italic=True, align="center")
        return
    p = doc.add_paragraph()
    _pf(p, "center", 6, 2, 1, keep_next=True)
    p.add_run().add_picture(str(path), width=Inches(width_in))
    c = doc.add_paragraph()
    _pf(c, "center", 0, 10, 1)
    _font(c.add_run(caption), 12)


def table(doc, title: str, headers, rows, col_widths_cm=None, font_size=11):
    t = doc.add_paragraph()
    _pf(t, "left", 6, 4, 1, keep_next=True)
    _font(t.add_run(title), 12, True)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = tbl.rows[0].cells[i]
        cell.text = ""
        pr = cell.paragraphs[0]
        _pf(pr, "left", 0, 0, 1)
        _font(pr.add_run(h), font_size, True)
        shade = OxmlElement("w:shd")
        shade.set(qn("w:val"), "clear")
        shade.set(qn("w:color"), "auto")
        shade.set(qn("w:fill"), "E7E6E6")
        cell._element.get_or_add_tcPr().append(shade)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.rows[ri + 1].cells[ci]
            cell.text = ""
            pr = cell.paragraphs[0]
            _pf(pr, "left", 0, 0, 1)
            _font(pr.add_run(str(val)), font_size)
    if col_widths_cm:
        for row in tbl.rows:
            for ci, w in enumerate(col_widths_cm):
                row.cells[ci].width = Cm(w)
    # repeat header row
    tr_pr = tbl.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    tr_pr.append(th)
    doc.add_paragraph().paragraph_format.space_after = Pt(6)


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def _add_page_number_field(paragraph):
    run = paragraph.add_run()
    _font(run, 11)
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), tag)
            run._r.append(fc)
        else:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = text
            run._r.append(it)


def _set_page_number_format(section_obj, fmt: str, start: int):
    sect_pr = section_obj._sectPr
    pg = sect_pr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sect_pr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))


def _configure_section(sec, fmt, start):
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.5)   # binding edge
    sec.right_margin = Cm(1.5)
    sec.top_margin = Cm(1.5)
    sec.bottom_margin = Cm(1.5)
    sec.header_distance = Cm(0.8)
    sec.footer_distance = Cm(0.7)
    sec.footer.is_linked_to_previous = False
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in list(fp.runs):
        r._r.getparent().remove(r._r)
    _add_page_number_field(fp)
    _set_page_number_format(sec, fmt, start)


def _style_defaults(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    for name in ("Heading 1", "Heading 2", "Heading 3"):
        st = doc.styles[name]
        st.font.name = "Times New Roman"
        st.font.color.rgb = BLACK
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")


# --------------------------------------------------------------------------- content
def build(toc_pages: dict[str, str] | None = None):
    toc_pages = toc_pages or {}
    doc = Document()
    _style_defaults(doc)

    # ---- Section 1: prefatory (roman numerals)
    sec0 = doc.sections[0]
    _configure_section(sec0, "lowerRoman", 1)

    # Title page
    para(doc, TITLE, 16, True, align="center", before=36, after=18)
    para(doc, "A Project Report submitted in partial fulfillment of the requirements for the award of the degree of",
         12, align="center", after=14)
    para(doc, "BACHELOR OF TECHNOLOGY", 13, True, align="center", after=4)
    para(doc, "IN", 12, align="center", after=4)
    para(doc, "COMPUTER SCIENCE AND ENGINEERING", 13, True, align="center", after=2)
    para(doc, "(Specialization in Artificial Intelligence & Machine Learning / Data Science)", 12, align="center", after=22)
    para(doc, "Submitted by", 12, align="center", after=6)
    for i in range(1, 5):
        para(doc, f"Name (Regd. No) — Team Member {i}", 12, align="center", after=2)
    para(doc, "", after=14)
    para(doc, "Under the esteemed guidance of", 12, align="center", after=4)
    para(doc, "@Guide Name", 12, True, align="center", after=2)
    para(doc, "@Guide Designation", 12, align="center", after=28)
    para(doc, "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING", 12, True, align="center", after=2)
    para(doc, "GITAM SCHOOL OF TECHNOLOGY", 12, True, align="center", after=2)
    para(doc, "GITAM (Deemed to be University)", 12, align="center", after=2)
    para(doc, "VISAKHAPATNAM", 12, align="center", after=2)
    para(doc, "2025 – 2026", 12, align="center", after=2)
    page_break(doc)

    # Declaration
    para(doc, "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING", 12, True, align="center", after=2)
    para(doc, "GITAM SCHOOL OF TECHNOLOGY", 12, True, align="center", after=2)
    para(doc, "GITAM (Deemed to be University)", 12, align="center", after=30)
    para(doc, "DECLARATION", 14, True, align="center", after=20)
    para(doc,
         f"We hereby declare that the project report entitled “{TITLE}” is an original work done in the "
         "Department of Computer Science and Engineering, GITAM School of Technology, GITAM (Deemed to be "
         "University), submitted in partial fulfillment of the requirements for the award of the degree of "
         "B.Tech. in Computer Science and Engineering. The work has not been submitted to any other college "
         "or university for the award of any degree or diploma.", after=24)
    para(doc, "Date:", after=24)
    para(doc, "Registration No(s)\t\t\tName(s)\t\t\t\tSignature", 12, True, after=10)
    for _ in range(4):
        para(doc, "____________\t\t\t____________________\t\t____________", after=6)
    page_break(doc)

    # Certificate
    para(doc, "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING", 12, True, align="center", after=2)
    para(doc, "GITAM SCHOOL OF TECHNOLOGY", 12, True, align="center", after=2)
    para(doc, "GITAM (Deemed to be University)", 12, align="center", after=30)
    para(doc, "CERTIFICATE", 14, True, align="center", after=20)
    para(doc,
         f"This is to certify that the project report entitled “{TITLE}” is a bonafide record of work carried "
         "out by Student Name (Regd. No.), Student Name (Regd. No.), Student Name (Regd. No.) and Student Name "
         "(Regd. No.), students submitted in partial fulfillment of the requirements for the award of the degree "
         "of Bachelor of Technology in Computer Science and Engineering.", after=36)
    para(doc, "Date:", after=36)
    para(doc, "Project Guide\t\t\t\t\t\t\tHead of the Department", 12, True)
    page_break(doc)

    # Acknowledgement
    para(doc, "ACKNOWLEDGEMENT", 14, True, align="center", after=20)
    para(doc,
         "We express our sincere gratitude to our project guide, @Guide Name, for the continuous guidance, "
         "constructive feedback and encouragement throughout the analysis and design phase of this capstone "
         "project. We thank the Head of the Department and the faculty of the Department of Computer Science "
         "and Engineering, GITAM School of Technology, for providing the resources and review opportunities "
         "that shaped this work. We also acknowledge the creators of the public WDBC, WBCD and BUSI datasets "
         "and the open-source community behind scikit-learn, SHAP and Streamlit, without which this prototype "
         "would not have been possible.", after=20)
    para(doc, "Team Members", 12, True, align="right")
    page_break(doc)

    # Table of contents
    para(doc, "TABLE OF CONTENTS", 14, True, align="center", after=16)
    toc_rows = []
    for num, title in CHAPTERS:
        toc_rows.append([f"{num}.", title.title().replace("&", "&").replace("/", "/"), toc_pages.get(num, "")])
    table(doc, "", ["S.No.", "Description", "Page No."], toc_rows, col_widths_cm=[1.8, 12.2, 2.5], font_size=12)

    para(doc, "LIST OF FIGURES", 12, True, after=6, before=14).paragraph_format.keep_with_next = True
    table(doc, "", ["Figure", "Title"], [
        ["Figure 6.1", "Proposed system workflow"],
        ["Figure 7.1", "Proposed system architecture"],
        ["Figure 7.2", "DFD Level 0 — context diagram"],
        ["Figure 7.3", "DFD Level 1 — major processes"],
        ["Figure 7.4", "UML use case diagram"],
        ["Figure 7.5", "UML class diagram (logical design)"],
        ["Figure 7.6", "UML sequence diagram — predict and explain"],
        ["Figure 8.1", "Technology stack selection"],
    ], col_widths_cm=[3.0, 13.5], font_size=11)

    para(doc, "LIST OF TABLES", 12, True, after=6, before=14).paragraph_format.keep_with_next = True
    table(doc, "", ["Table", "Title"], [
        ["Table 3.1", "Comparative summary of reviewed literature"],
        ["Table 4.1", "Phase-wise deliverables"],
        ["Table 6.1", "Proposed vs existing system"],
        ["Table 6.2", "Functional requirements"],
        ["Table 6.3", "Non-functional requirements"],
        ["Table 6.4", "Hardware and software requirements"],
        ["Table 7.1", "Module description"],
        ["Table 7.2", "Dataset schema and corpus manifest fields"],
        ["Table 7.3", "Evaluation design"],
        ["Table 7.4", "Key design decisions"],
        ["Table 8.1", "Software tools and libraries"],
        ["Table 8.2", "Algorithms identified"],
        ["Table 8.3", "Datasets used in the analysis"],
    ], col_widths_cm=[3.0, 13.5], font_size=11)

    # ---- Section 2: body (arabic numerals from 1)
    body = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section(body, "decimal", 1)

    # ================= 1 ABSTRACT
    chapter(doc, "1", "Abstract", new_page=False)
    para(doc,
         "Breast cancer remains one of the most significant health challenges for women worldwide, and the "
         "early classification of tumours as benign or malignant can support timely clinical decision-making. "
         "This project proposes an Explainable Artificial Intelligence (XAI) framework for early breast cancer "
         "detection and classification using advanced machine learning (ML) and deep learning (DL) algorithms. "
         "The framework is designed to accept clinical/tabular features and, in subsequent phases, medical "
         "images, while producing a single Benign/Malignant decision accompanied by human-interpretable "
         "explanations and a web interface for demonstration.")
    para(doc,
         "At the Analysis and Design checkpoint this report identifies the planned data sources "
         "(WDBC, WBCD and BUSI), the algorithms and explainability methods to be compared, and the "
         "system design under which they will operate. Nine tabular algorithms are selected for comparison — "
         "Logistic Regression, Decision Tree, Random Forest, SVM, KNN, XGBoost, LightGBM, CatBoost and a "
         "Multi-Layer Perceptron — with SHAP as the primary tabular explanation method. Image deep learning "
         "and multimodal fusion are specified architecturally and scheduled for later implementation phases.")
    para(doc,
         "This report documents the problem, literature, objectives, existing and proposed systems, system "
         "architecture, workflow, data-flow diagrams, UML views, requirement analysis and the identified "
         "tools, technologies and algorithms required for Capstone Review 02.")
    rich(doc, [("Keywords: ", True), ("Breast cancer, Explainable AI, SHAP, Random Forest, Multimodal, WDBC, BUSI, Streamlit", False)])

    # ================= 2 INTRODUCTION
    chapter(doc, "2", "Introduction")
    section(doc, "2.1 Background")
    para(doc,
         "Breast cancer is the most frequently diagnosed cancer among women. Survival depends strongly on the "
         "stage at which the disease is detected, which makes early and accurate characterisation of a lesion "
         "as benign or malignant clinically valuable. Routine diagnosis uses fine-needle aspirate (FNA) "
         "cytology, ultrasound, mammography and histopathology, each interpreted by experts whose workload and "
         "inter-observer variability motivate computational decision support.")
    section(doc, "2.2 Available Systems and the Need")
    para(doc,
         "Two families of computational systems exist. Classical ML models trained on structured cytology "
         "features such as the Wisconsin datasets achieve 96–99 % accuracy. Deep convolutional networks "
         "trained on ultrasound, mammography or histopathology images reach 90–97 %. Most of these systems, "
         "however, are evaluated on a single modality, report accuracy without explanations, and are rarely "
         "packaged as an end-user application. Clinicians and reviewers therefore cannot see why a model "
         "classified a case as malignant, which limits trust and adoption.")
    section(doc, "2.3 Justification of the Title")
    para(doc,
         "The project is titled a framework rather than a model because the deliverable is an integrated "
         "system: a dataset registry that keeps incompatible feature schemas apart, modality-specific learning "
         "branches (tabular now, image next), a comparative model zoo, explanation services (SHAP for tabular "
         "data, Grad-CAM planned for images) and a web interface. “Advanced ML and DL algorithms” refers to "
         "gradient-boosting ensembles and neural networks that are compared against classical baselines. "
         "“Explainable” is realised through feature-attribution methods that accompany every prediction.")
    section(doc, "2.4 Scope")
    bullets(doc, [
        ("In scope (Review 02): ", "problem analysis, literature review, requirement analysis, architecture, "
                                   "DFD/UML design, technology identification, and a working tabular baseline with SHAP and UI."),
        ("Designed, implemented later: ", "image CNN training on BUSI, latent fusion with missing-modality masks, Grad-CAM."),
        ("Out of scope: ", "clinical validation, regulatory approval, deployment as a medical device."),
    ])
    section(doc, "2.5 Organisation of the Report")
    para(doc,
         "Chapter 3 reviews related work. Chapter 4 states the problem and objectives. Chapters 5 and 6 "
         "contrast the existing and proposed systems and present the requirement analysis. Chapter 7 "
         "presents the architecture, module design, data design, DFDs and UML diagrams. Chapter 8 identifies "
         "tools, technologies and algorithms. Chapter 9 concludes the analysis and design phase.")

    # ================= 3 LITERATURE REVIEW
    chapter(doc, "3", "Literature Review")
    section(doc, "3.1 Overview")
    para(doc,
         "Five primary research papers and several review articles were studied, covering tabular ML with "
         "SHAP, CNN-based image classification with Grad-CAM/Grad-CAM++, thermal-image pipelines with LIME, "
         "and XAI surveys. For each paper the problem, dataset, algorithm, result and limitation were recorded.")
    section(doc, "3.2 Review of Selected Papers")
    subsection(doc, "3.2.1 Khater et al. (IEEE Access, 2023)")
    para(doc,
         "The authors build an explainable ML model for breast-cancer classification on the Wisconsin Breast "
         "Cancer (WBC) and Wisconsin Diagnostic Breast Cancer (WDBC) datasets. Several classifiers are compared; "
         "KNN achieves 97.7 % accuracy on WBC and an artificial neural network (15-10-1 nodes, 100 epochs) "
         "achieves 98.6 % on WDBC using only the ten “worst” features. Permutation importance, partial "
         "dependence plots and SHAP identify bare nuclei (WBC) and area_worst (WDBC) as the dominant features. "
         "Limitation: tabular only; no imaging or multimodal fusion.")
    subsection(doc, "3.2.2 Shaon et al. (Healthcare Analytics, 2024)")
    para(doc,
         "This comparative study evaluates five traditional models and two voting meta-models with LASSO and "
         "SHAP feature selection on amalgamated tabular breast-cancer data, reporting up to 99.82 % accuracy "
         "with SHAP-selected features. It demonstrates SHAP as a feature-selection tool, not only a post-hoc "
         "explainer. Limitation: no image pipeline; merged datasets may inflate reported accuracy.")
    subsection(doc, "3.2.3 Alom et al. (Scientific Reports, 2025)")
    para(doc,
         "The DNBCD model uses DenseNet121 with custom CNN layers (GlobalAveragePooling, Dense, Dropout) and "
         "transfer learning on BreakHis-400x histopathology and BUSI ultrasound images, achieving 93.97 % and "
         "89.87 % accuracy respectively, with Grad-CAM heat-maps for visual justification. Limitation: image "
         "focused; no clinical tabular branch.")
    subsection(doc, "3.2.4 Zou and Miao (Frontiers in Immunology, 2025)")
    para(doc,
         "A hybrid DL architecture fuses DenseNet121, Xception and VGG16 features for ultrasound classification, "
         "reporting about 97 % accuracy and an approximately 13 % gain over individual CNNs, with Grad-CAM++ "
         "for lesion localisation. Limitation: imaging only; fusion is among CNNs, not across patient modalities.")
    subsection(doc, "3.2.5 Ridha et al. (IJEEEMI, 2025)")
    para(doc,
         "A thermal-imaging framework combines Attention U-Net segmentation, K-Means hot-region isolation and "
         "an EfficientNet-B7 classifier explained with LIME on 2,010 DMR images, achieving 91.67 % validation "
         "accuracy. Limitation: a different modality from FNA cytology; LIME explanations are local approximations.")
    subsection(doc, "3.2.6 Review Articles")
    para(doc,
         "XAI surveys in breast-cancer diagnosis report SHAP as the dominant technique for tabular data and "
         "Grad-CAM variants for images, and highlight that quantitative evaluation of explanation quality and "
         "clinical validation remain open problems.")
    section(doc, "3.3 Comparative Summary")
    table(doc, "Table 3.1: Comparative summary of reviewed literature",
          ["Author / Year", "Dataset", "Method", "Result", "Limitation"], [
              ["Khater et al., 2023", "WBC + WDBC", "ML + ANN; SHAP, PDP, PIMP", "ANN 98.6 % (WDBC); KNN 97.7 % (WBC)", "Tabular only"],
              ["Shaon et al., 2024", "Amalgamated tabular", "ML + meta-models; LASSO / SHAP selection", "Up to 99.82 %", "No image pipeline"],
              ["Alom et al., 2025", "BreakHis-400x, BUSI", "DenseNet121 + CNN; Grad-CAM", "93.97 % / 89.87 %", "No tabular fusion"],
              ["Zou & Miao, 2025", "Ultrasound", "DenseNet121 + Xception + VGG16; Grad-CAM++", "≈ 97 %", "Imaging only"],
              ["Ridha et al., 2025", "DMR thermal", "Attention U-Net + EfficientNet-B7; LIME", "91.67 % (val.)", "Different modality"],
          ], col_widths_cm=[3.2, 2.9, 4.4, 3.4, 3.1], font_size=10)
    section(doc, "3.4 Findings and Research Gap")
    bullets(doc, [
        "Both classical ML and CNNs achieve high accuracy, but accuracy alone does not establish clinical trust.",
        "SHAP dominates tabular explanation; Grad-CAM/Grad-CAM++ and LIME dominate image explanation.",
        "Existing systems are modality-siloed: tabular or image, rarely one framework for both.",
        "Explanations are seldom delivered through an end-user interface.",
        "Research gap: an explainable framework that starts from a validated tabular baseline, keeps dataset "
        "schemas separate, and is architected to incorporate image deep learning and fusion under one decision contract.",
    ])

    # ================= 4 PROBLEM & OBJECTIVES
    chapter(doc, "4", "Problem Identification & Objectives")
    section(doc, "4.1 Problem Statement")
    para(doc,
         "To design and incrementally implement an explainable AI framework that classifies breast tumours as "
         "Benign or Malignant from clinical/tabular features (and later medical images), compares advanced ML "
         "and DL algorithms, explains each prediction, and presents the result through a web interface, "
         "while handling heterogeneous public datasets without fabricating merged feature tables.")
    section(doc, "4.2 Problem Analysis")
    bullets(doc, [
        ("Heterogeneous data: ", "WDBC (30 continuous features), WBCD (9 ordinal scores) and BUSI (images) are not schema-compatible."),
        ("Opacity: ", "ensemble and neural models do not expose reasons for a decision."),
        ("Metric choice: ", "for malignancy screening, recall and ROC-AUC matter as much as accuracy."),
        ("Scalability: ", "the design must allow 2K → 20K samples and new modalities without rewriting the baseline."),
        ("Honesty: ", "public datasets are unpaired; the design must not claim paired multimodal training."),
    ])
    section(doc, "4.3 Objectives")
    bullets(doc, [
        "To study existing ML, DL and XAI approaches for breast-cancer classification and identify the research gap.",
        "To design an explainable framework that supports tabular clinical features and medical images under one Benign/Malignant output contract.",
        "To design a comparative tabular evaluation of nine algorithms on WDBC with clinically relevant metrics.",
        "To incorporate SHAP-based explanations and a web interface into the system design.",
        "To design a provenance-aware multi-dataset data layer with strict schema isolation (no fake merges).",
        "To design the image CNN branch and missing-modality fusion head for subsequent implementation.",
    ], numbered=True)
    section(doc, "4.4 Phase-wise Deliverables")
    table(doc, "Table 4.1: Phase-wise deliverables",
          ["Phase / Review", "Deliverables", "Status"], [
              ["Review 01", "Problem definition, literature survey, project scoping", "Completed"],
              ["Review 02 (this report)", "Requirement analysis, architecture, DFD/UML, tools & algorithms", "Completed"],
              ["Review 03", "Tabular implementation, BUSI CNN encoder, Grad-CAM prototype", "Planned"],
              ["Final", "Fusion head, unified UI, full evaluation, final report", "Planned"],
          ], col_widths_cm=[3.6, 10.4, 3.0], font_size=11)

    # ================= 5 EXISTING SYSTEM
    chapter(doc, "5", "Existing System")
    section(doc, "5.1 Description")
    para(doc,
         "Existing academic systems fall into three categories. (1) Tabular ML systems train classifiers such "
         "as SVM, KNN, Random Forest or small ANNs on Wisconsin cytology features, optionally adding SHAP to "
         "rank features. (2) Image DL systems fine-tune pre-trained CNNs (DenseNet, ResNet, EfficientNet, VGG) on "
         "ultrasound, mammography or histopathology images and visualise attention with Grad-CAM. (3) Survey "
         "systems catalogue XAI methods but do not deliver a working framework. Typical repositories stop at a "
         "metrics table and a notebook; dataset registries, modality separation and user interfaces are uncommon.")
    section(doc, "5.2 Drawbacks of the Existing System")
    bullets(doc, [
        "Limited interpretability in high-accuracy black-box models.",
        "Modality silos: tabular and image pipelines are not unified under one framework API.",
        "Risk of invalid merging of incompatible feature schemas when datasets are combined to increase sample counts.",
        "Explanations remain inside research notebooks rather than an end-user application.",
        "Reporting emphasises accuracy over recall, specificity and ROC-AUC.",
        "No explicit path from a tabular prototype to a multimodal system without re-engineering.",
    ])

    # ================= 6 PROPOSED SYSTEM
    chapter(doc, "6", "Proposed System")
    section(doc, "6.1 Overview")
    para(doc,
         "The proposed system is an explainable multimodal AI framework. Internally it is modality-aware: each "
         "dataset is registered with a schema identifier and routed to the branch that matches its modality. "
         "Externally it exposes one classification decision (Benign/Malignant with probability) and the "
         "explanations relevant to the modalities actually supplied. The Analysis & Design phase specifies the "
         "dataset registry, tabular learning branch, SHAP explanation service and web interface. Later phases "
         "add a CNN encoder for BUSI and a fusion head with modality masks so that tabular-only, image-only or "
         "combined inputs all produce a prediction.")
    section(doc, "6.2 Key Features")
    bullets(doc, [
        ("Dataset registry: ", "YAML-driven registration of datasets with schema_id and modality; provenance tracking per sample."),
        ("Comparative model zoo: ", "nine ML/DL algorithms evaluated with a fixed protocol; best model promoted to the demo."),
        ("Explainability: ", "SHAP local (per prediction) and global (feature ranking) explanations; Grad-CAM planned for images."),
        ("Web interface: ", "Streamlit (or equivalent) application for demonstration of predictions and explanations."),
        ("Extensibility: ", "image encoder and fusion head interfaces are defined so later phases plug in without rewriting the baseline."),
    ])
    section(doc, "6.3 Improvements over the Existing System")
    table(doc, "Table 6.1: Proposed vs existing system",
          ["Aspect", "Existing systems", "Proposed framework"], [
              ["Interpretability", "Often absent or notebook-only", "SHAP in the UI for every prediction; Grad-CAM designed"],
              ["Modalities", "Single modality", "Tabular now; image branch and fusion designed"],
              ["Dataset handling", "Ad-hoc merging", "Registry with schema isolation and provenance"],
              ["Evaluation", "Accuracy-centric", "Accuracy, precision, recall, specificity, F1, ROC-AUC"],
              ["Delivery", "Scripts / notebooks", "Interactive web demonstration UI"],
              ["Growth path", "Re-engineering needed", "Defined encoder/fusion interfaces for 2K → 20K"],
          ], col_widths_cm=[3.4, 6.0, 7.6], font_size=11)
    figure(doc, DESIGN / "fig_workflow.png", "Figure 6.1: Proposed system workflow", 5.6)

    section(doc, "6.4 Requirement Analysis")
    subsection(doc, "6.4.1 Functional Requirements")
    table(doc, "Table 6.2: Functional requirements",
          ["ID", "Requirement", "Priority"], [
              ["FR-1", "Load and validate registered datasets (WDBC, WBCD, BUSI) and build the corpus manifest", "High"],
              ["FR-2", "Pre-process tabular features (label mapping, scaling, stratified split) per schema", "High"],
              ["FR-3", "Train and evaluate nine ML/DL models and produce a leaderboard", "High"],
              ["FR-4", "Persist the best model, scaler and feature list", "High"],
              ["FR-5", "Predict Benign/Malignant with probability for a user-entered feature vector", "High"],
              ["FR-6", "Generate SHAP local and global explanations", "High"],
              ["FR-7", "Display prediction, explanation, leaderboard and corpus summary in the web UI", "High"],
              ["FR-8", "Provide image pre-processing and encoder interfaces for the BUSI branch", "Medium (design)"],
              ["FR-9", "Fuse tabular and image latents with modality masks into one decision", "Medium (design)"],
          ], col_widths_cm=[1.6, 12.4, 3.0], font_size=11)
    subsection(doc, "6.4.2 Non-functional Requirements")
    table(doc, "Table 6.3: Non-functional requirements",
          ["ID", "Requirement"], [
              ["NFR-1", "Reproducibility: fixed random seed, scripted pipeline, versioned artifacts"],
              ["NFR-2", "Performance: prediction and explanation returned within two seconds on a laptop CPU"],
              ["NFR-3", "Transparency: every prediction accompanied by feature-level explanation and model name"],
              ["NFR-4", "Data integrity: no fabricated labels, no merging of incompatible schemas, provenance for every row"],
              ["NFR-5", "Usability: non-technical reviewers can load samples and read results without code"],
              ["NFR-6", "Maintainability: modular packages (datasets, preprocessing, models, ui) with documented interfaces"],
              ["NFR-7", "Ethics: clear disclaimer that the system is an academic prototype, not a clinical device"],
          ], col_widths_cm=[1.8, 15.2], font_size=11)
    subsection(doc, "6.4.3 Hardware and Software Requirements")
    table(doc, "Table 6.4: Hardware and software requirements",
          ["Category", "Requirement"], [
              ["Processor", "Multi-core CPU (Intel i5 / Apple M-series or equivalent); GPU optional for later CNN phase"],
              ["Memory", "8 GB RAM minimum (16 GB recommended for image training)"],
              ["Storage", "5 GB for datasets, models and artifacts"],
              ["Operating system", "macOS / Linux / Windows 10+"],
              ["Language", "Python 3.10 or later"],
              ["Libraries", "scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, LIME, pandas, numpy, matplotlib, seaborn, PyYAML, Pillow"],
              ["Application", "Streamlit (web UI); Flask optional"],
              ["Tools", "Git / GitHub, VS Code or Cursor, Streamlit Community Cloud"],
          ], col_widths_cm=[3.6, 13.4], font_size=11)
    section(doc, "6.5 Feasibility")
    bullets(doc, [
        ("Technical: ", "all Phase-1 components run on commodity hardware with open-source libraries; CNN training is feasible on a single GPU or Colab."),
        ("Operational: ", "the Streamlit interface requires no installation for reviewers; a public deployment exists."),
        ("Economic: ", "datasets and tooling are free; no licensing cost."),
    ])

    # ================= 7 SYSTEM ARCHITECTURE
    chapter(doc, "7", "System Architecture")
    section(doc, "7.1 Architecture Overview")
    para(doc,
         "The architecture is layered: a data layer (registry, corpus, provenance), modality branches "
         "(tabular learning now; image encoder skeleton), a decision layer (best tabular model today; fusion "
         "head designed), an explanation layer (SHAP; Grad-CAM planned) and a presentation layer (Streamlit). "
         "Figure 7.1 shows the proposed end-state architecture; components marked as designed or planned are "
         "not yet trained.")
    figure(doc, DESIGN / "fig_architecture.png", "Figure 7.1: Proposed system architecture", 5.0)

    section(doc, "7.2 Module Description")
    table(doc, "Table 7.1: Module description",
          ["Module", "Responsibility", "Location", "Status"], [
              ["Dataset registry", "Declare datasets, schema_id, modality, paths", "configs/datasets.yaml, src/datasets/", "Designed"],
              ["Data provenance layer", "Manifest/summary; enforce no duplicate UIDs, one schema per dataset", "scripts/build_corpus.py (planned use)", "Designed"],
              ["Tabular preprocessing", "Label mapping, scaling, stratified split", "src/preprocessing/tabular.py", "Designed"],
              ["Tabular model zoo", "Nine ML/DL models, metrics, leaderboard", "src/models/tabular.py, src/train_tabular.py", "Designed"],
              ["Explainer", "SHAP TreeExplainer local/global; LIME optional", "src/explain.py", "Designed"],
              ["Web UI", "Predictor and explanation view for demonstration", "streamlit_app.py", "Designed"],
              ["Image preprocessing & encoder", "Resize/normalise; CNN backbone interface", "src/preprocessing/image.py, src/models/image.py", "Designed"],
              ["Fusion head", "Combine z_tab and z_img with modality masks", "docs/ARCHITECTURE.md", "Designed"],
          ], col_widths_cm=[3.4, 5.6, 5.4, 2.6], font_size=10)

    section(doc, "7.3 Data Design")
    table(doc, "Table 7.2: Dataset schema and corpus manifest fields",
          ["Element", "Definition"], [
              ["WDBC schema (wdbc_v1_30features)", "30 continuous FNA nuclear features: mean, standard error and worst of radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension; label B/M → 0/1"],
              ["WBCD schema (wbcd_v1_9features)", "9 ordinal (1–10) cytology scores: clump thickness, uniformity of size/shape, marginal adhesion, single epithelial cell size, bare nuclei, bland chromatin, normal nucleoli, mitoses; label 2/4 → 0/1; rows with missing bare nuclei dropped"],
              ["BUSI schema (busi_v1_image)", "Ultrasound PNG images with labels normal/benign/malignant; binary label for benign/malignant; no feature matrix until the CNN phase"],
              ["Manifest fields", "sample_uid, dataset_id, schema_id, modality, label_raw, label_binary, source_path (repo-relative), source_id"],
              ["Provenance summary", "Per-dataset counts of samples, binary labels, modality and whether a feature matrix exists"],
          ], col_widths_cm=[5.0, 12.0], font_size=10)

    section(doc, "7.4 Data Flow Diagrams")
    para(doc, "Figure 7.2 shows the context (Level 0) data-flow diagram and Figure 7.3 the Level 1 decomposition into major processes and data stores.")
    figure(doc, DESIGN / "fig_dfd_level0.png", "Figure 7.2: DFD Level 0 — context diagram", 5.2)
    figure(doc, DESIGN / "fig_dfd_level1.png", "Figure 7.3: DFD Level 1 — major processes", 5.4)

    section(doc, "7.5 UML Diagrams")
    para(doc, "The use-case diagram identifies reviewer and developer interactions; the class diagram captures the logical design; the sequence diagram traces a prediction with explanation.")
    figure(doc, DESIGN / "fig_uml_usecase.png", "Figure 7.4: UML use case diagram", 5.4)
    figure(doc, DESIGN / "fig_uml_class.png", "Figure 7.5: UML class diagram (logical design)", 5.2)
    figure(doc, DESIGN / "fig_uml_sequence.png", "Figure 7.6: UML sequence diagram — predict and explain", 5.2)

    section(doc, "7.6 Evaluation Design")
    table(doc, "Table 7.3: Evaluation design",
          ["Item", "Design decision"], [
              ["Split protocol", "80/20 stratified hold-out, random_state = 42; scaler fitted on training data only"],
              ["Metrics", "Accuracy, Precision, Recall (sensitivity), Specificity, F1-score, ROC-AUC, confusion matrix"],
              ["Model selection", "Highest accuracy with ties resolved by recall and SHAP compatibility (tree-native explainer)"],
              ["Explanation check", "Global SHAP ranking compared with literature (area_worst, concave_points_worst, perimeter_worst)"],
              ["Selection criterion", "Highest accuracy with ties resolved by recall and SHAP compatibility (tree-native explainer)"],
          ], col_widths_cm=[3.6, 13.4], font_size=11)

    section(doc, "7.7 Design Strategy and Key Decisions")
    table(doc, "Table 7.4: Key design decisions",
          ["Decision", "Rationale"], [
              ["Keep WDBC and WBCD as separate schemas", "Columns are incompatible; concatenation would fabricate features"],
              ["Count samples per dataset but train per schema", "Avoids fabricating a merged feature table across incompatible schemas"],
              ["Deploy Random Forest", "Ties SVM on accuracy; supports fast tree SHAP"],
              ["Latent fusion with modality masks (designed)", "Public datasets are unpaired; masks allow tabular-only, image-only or both at inference"],
              ["Streamlit for the UI", "Rapid, always-on demonstration for reviews"],
              ["Repo-relative provenance paths", "Portable, reproducible manifest in version control"],
          ], col_widths_cm=[6.4, 10.6], font_size=11)

    # ================= 8 TOOLS
    chapter(doc, "8", "Tools / Technologies Used")
    section(doc, "8.1 Programming Language and Environment")
    para(doc,
         "Python 3.10+ is used throughout, in an isolated virtual environment. Development is done in VS Code / "
         "Cursor with Git for version control and GitHub for hosting; the demo is deployed on Streamlit "
         "Community Cloud. Figure 8.1 summarises the relative emphasis of the selected stack (implemented "
         "versus planned components).")
    figure(doc, DESIGN / "fig_tech_stack_bars.png", "Figure 8.1: Technology stack selection", 5.2)
    section(doc, "8.2 Software Tools and Libraries")
    table(doc, "Table 8.1: Software tools and libraries",
          ["Category", "Tool / Technology", "Significance in the project"], [
              ["ML framework", "scikit-learn", "LR, DT, RF, SVM, KNN, MLP; scaling; splits; metrics"],
              ["Boosting", "XGBoost, LightGBM, CatBoost", "High-capacity tabular learners compared in the model zoo"],
              ["Explainability", "SHAP, LIME", "Local and global feature attributions for predictions"],
              ["User interface", "Streamlit (Flask optional)", "Interactive demo and Review-02 analysis & design view"],
              ["Data handling", "pandas, numpy, PyYAML, pyarrow", "Tables, arrays, dataset registry configuration, BUSI parquet"],
              ["Persistence", "joblib", "Serialising models, scalers and feature lists"],
              ["Visualisation", "matplotlib, seaborn", "EDA plots and design figures"],
              ["Images", "Pillow, Hugging Face datasets", "BUSI acquisition and future CNN input pipeline"],
              ["Documentation", "python-docx, python-pptx", "Automated report and poster generation"],
          ], col_widths_cm=[3.2, 5.0, 8.8], font_size=10)
    section(doc, "8.3 Algorithms Identified")
    table(doc, "Table 8.2: Algorithms identified",
          ["Algorithm", "Type", "Role in the framework"], [
              ["Logistic Regression", "Linear ML", "Baseline comparator"],
              ["Decision Tree", "Tree ML", "Interpretable baseline"],
              ["Random Forest", "Ensemble", "Primary tabular candidate (tree-native SHAP)"],
              ["SVM (RBF kernel)", "Kernel ML", "Highest accuracy peer on WDBC"],
              ["K-Nearest Neighbours", "Instance-based", "Comparator"],
              ["XGBoost / LightGBM / CatBoost", "Gradient boosting", "Strong tabular learners; XGBoost best on WBCD"],
              ["Multi-Layer Perceptron (64→32, ReLU)", "Tabular deep learning", "Current DL component"],
              ["CNN / ResNet-50 / EfficientNet", "Image deep learning", "Designed for the BUSI phase"],
              ["SHAP (TreeExplainer)", "XAI", "Feature-contribution explanations"],
              ["Grad-CAM / Grad-CAM++", "XAI", "Planned image-region explanations"],
          ], col_widths_cm=[5.4, 3.8, 7.8], font_size=10)
    section(doc, "8.4 Datasets")
    table(doc, "Table 8.3: Datasets used in the analysis",
          ["Dataset", "Samples", "Modality / features", "Status"], [
              ["WDBC (UCI)", "569", "Tabular, 30 continuous features", "Planned tabular source"],
              ["WBCD Original (UCI)", "675", "Tabular, 9 ordinal features", "Planned tabular source"],
              ["BUSI", "780", "Ultrasound images", "Planned image source (CNN later)"],
          ], col_widths_cm=[4.0, 2.2, 5.8, 5.0], font_size=11)

    # ================= 9 CONCLUSION
    chapter(doc, "9", "Conclusion")
    para(doc,
         "This report completes the analysis and design documentation required for Capstone Review 02. The "
         "problem has been analysed, the literature reviewed and the research gap identified; objectives, "
         "existing and proposed systems, functional and non-functional requirements, system architecture, "
         "module and data design, data-flow and UML diagrams, and the tools, technologies and algorithms have "
         "been formalised. Subsequent reviews will implement the tabular baseline, image CNN branch, fusion "
         "head and experimental reporting while preserving the design contracts defined here.")

    # ================= 10 REFERENCES
    chapter(doc, "10", "References")
    refs = [
        "T. Khater, A. Hussain, R. Bendardaf, I. M. Talaat, H. Tawfik, S. Ansari and S. Mahmoud, “An Explainable Artificial Intelligence Model for the Classification of Breast Cancer,” IEEE Access, vol. 13, pp. 5618–5633, 2023.",
        "M. S. H. Shaon, T. Karim, M. S. Shakil and M. Z. Hasan, “A comparative study of machine learning models with LASSO and SHAP feature selection for breast cancer prediction,” Healthcare Analytics, vol. 6, 100353, 2024.",
        "M. R. Alom, F. Al Farid, M. A. Rahaman, A. Rahman, T. Debnath, A. S. M. Miah and S. Mansor, “An explainable AI-driven deep neural network for accurate breast cancer detection from histopathological and ultrasound images,” Scientific Reports, 2025.",
        "Y. Zou and P. Miao, “Explainable AI-enabled hybrid deep learning architecture for breast cancer detection,” Frontiers in Immunology, vol. 16, 1658741, 2025.",
        "J. Ridha, K. Saddami, M. Riswan and R. Roslidar, “An Explainable Artificial Intelligence Framework for Breast Cancer Detection,” Indonesian Journal of Electronics, Electromedical Engineering, and Medical Informatics, vol. 7, no. 2, pp. 298–311, 2025.",
        "W. H. Wolberg, W. N. Street and O. L. Mangasarian, “Breast Cancer Wisconsin (Diagnostic) Data Set,” UCI Machine Learning Repository, 1995.",
        "W. Al-Dhabyani, M. Gomaa, H. Khaled and A. Fahmy, “Dataset of breast ultrasound images,” Data in Brief, vol. 28, 104863, 2020.",
        "S. M. Lundberg and S.-I. Lee, “A Unified Approach to Interpreting Model Predictions,” Advances in Neural Information Processing Systems (NeurIPS), 2017.",
        "R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization,” Proc. IEEE ICCV, 2017.",
        "World Health Organization, “Breast cancer fact sheet,” 2024.",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        _pf(p, "left", 0, 10, 1.5)
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.9)
        _font(p.add_run(f"[{i}]  {ref}"), 11)

    doc.save(OUT_PATH)
    try:
        shutil.copy2(OUT_PATH, DOWNLOADS)
    except Exception as exc:  # pragma: no cover
        print("Downloads copy skipped:", exc)
    print("Wrote", OUT_PATH)
    if DOWNLOADS.exists():
        print("Wrote", DOWNLOADS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--toc", help="JSON file mapping chapter number -> page number")
    args = ap.parse_args()
    pages = json.loads(Path(args.toc).read_text()) if args.toc else None
    build(pages)
