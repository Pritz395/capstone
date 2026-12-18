"""Build the Capstone Review 02 deck from the Review 1 deck.

Keeps the Review 1 theme exactly: title slide, the nine section-outline slides
(their position-specific sphere bullets), the literature summary table, the
footer shapes, 14 pt teal titles and 10 pt body text. Every other slide is
rebuilt for Review 02 (Analysis & Design).
"""

from __future__ import annotations

import copy
import re
import shutil
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
SRC = Path.home() / "Downloads" / "capstone_project_section_D.pptx"
DESIGN = ROOT / "artifacts" / "design"
OUT_REPO = ROOT / "docs" / "reports" / "Capstone_Review02_Analysis_and_Design.pptx"
OUT_DL = Path.home() / "Downloads" / "Capstone_Review02_Analysis_and_Design.pptx"

DATE = "October 28, 2026"
TEAL = RGBColor(0x00, 0x72, 0x66)
INK = RGBColor(0x1A, 0x1A, 0x1A)
GREY = RGBColor(0xCC, 0xE3, 0xE0)
MUTED = RGBColor(0x4A, 0x5A, 0x66)
HEAD_FILL = RGBColor(0xE5, 0xF1, 0xEF)
FONT = "Calibri"

SECTIONS = [
    "Introduction",
    "Literature Review Recap",
    "Problem Statement & Objectives",
    "Requirements Analysis",
    "Tools & Technologies",
    "Algorithms Identified",
    "System Architecture & Workflow",
    "DFD & UML Diagrams",
    "Conclusion",
]

# Review 1 slide indices (0-based)
R1_TITLE = 0
R1_OUTLINES = [1, 3, 5, 10, 12, 15, 17, 19, 21]  # active item 1..9
R1_LIT_SUMMARY = 11
R1_FOOTER_SRC = 16  # Blank-layout slide whose footer shapes we clone

BODY_X, BODY_Y, BODY_W, BODY_H = 0.35, 1.05, 15.3, 7.45


# --------------------------------------------------------------------------- text helpers
def _style(run, size, bold=False, color=INK, italic=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def _add_rich(paragraph, text, size, color=INK, base_bold=False):
    """Inline **bold** markup."""
    for i, part in enumerate(re.split(r"\*\*", text)):
        if not part:
            continue
        _style(paragraph.add_run(), size, bold=base_bold or (i % 2 == 1), color=color)
        paragraph.runs[-1].text = part


def _textbox(slide, x, y, w, h, lines, size=10, color=INK, spacing_after=3, anchor=MSO_ANCHOR.TOP):
    """lines: str items; '## ' = bold sub-heading, '- ' = bullet, '' = small gap."""
    tb = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Cm(0.1)
    tf.margin_top = tf.margin_bottom = Cm(0.05)
    first = True
    for line in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(spacing_after)
        p.line_spacing = 1.05
        if line == "":
            p.space_after = Pt(1)
            _style(p.add_run(), size * 0.5)
            continue
        if line.startswith("## "):
            p.space_before = Pt(3)
            _add_rich(p, line[3:], size, color=TEAL, base_bold=True)
        elif line.startswith("- "):
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Cm(0.45))))
            pPr.set("indent", str(int(-Cm(0.3))))
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
            _add_rich(p, line[2:], size, color=color)
        else:
            _add_rich(p, line, size, color=color)
    return tb


def _title(slide, text):
    _textbox(slide, 0.26, 0.21, 15.51, 0.7, [text], size=14, color=TEAL, spacing_after=0)


def _caption(slide, x, y, w, label, text, align=PP_ALIGN.CENTER):
    tb = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(0.42))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_top = tf.margin_bottom = Cm(0)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = f"{label}: "
    _style(r, 9, color=TEAL)
    r2 = p.add_run()
    r2.text = text
    _style(r2, 9, color=INK)


def _picture(slide, path: Path, x, y, max_w, max_h):
    with Image.open(path) as im:
        iw, ih = im.size
    w = max_w
    h = w * ih / iw
    if h > max_h:
        h = max_h
        w = h * iw / ih
    px = x + (max_w - w) / 2
    slide.shapes.add_picture(str(path), Cm(px), Cm(y), Cm(w), Cm(h))
    return px, w, h


def _table(slide, x, y, w, rows, col_fracs, size=8, row_h=0.46):
    n_r, n_c = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_r, n_c, Cm(x), Cm(y), Cm(w), Cm(row_h * n_r))
    tbl = shape.table
    # plain grid style ("Table Grid"), no banding
    tbl_pr = shape._element.graphic.graphicData.tbl.tblPr
    tbl_pr.set("firstRow", "1")
    tbl_pr.set("bandRow", "0")
    style_id = tbl_pr.find(qn("a:tableStyleId"))
    if style_id is None:
        style_id = tbl_pr.makeelement(qn("a:tableStyleId"), {})
        tbl_pr.append(style_id)
    style_id.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"
    for ci, frac in enumerate(col_fracs):
        tbl.columns[ci].width = Cm(w * frac)
    for ri, row in enumerate(rows):
        tbl.rows[ri].height = Cm(row_h)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.margin_left = cell.margin_right = Cm(0.1)
            cell.margin_top = cell.margin_bottom = Cm(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            _style(r, size, bold=(ri == 0), color=INK)
            cell.fill.solid()
            cell.fill.fore_color.rgb = HEAD_FILL if ri == 0 else RGBColor(0xFF, 0xFF, 0xFF)
    return row_h * n_r


# --------------------------------------------------------------------------- slide plumbing
def _blank_layout(prs):
    for layout in prs.slide_layouts:
        if layout.name == "Blank":
            return layout
    return prs.slide_layouts[-1]


def _new_slide(prs, footer_xml):
    slide = prs.slides.add_slide(_blank_layout(prs))
    for el in footer_xml:
        el = copy.deepcopy(el)
        # rIds from the source slide are meaningless here
        for link in el.iter(qn("a:hlinkClick")):
            link.getparent().remove(link)
        slide.shapes._spTree.append(el)
    return slide


def _delete_slides(prs, keep: set[int]):
    sld_ids = list(prs.slides._sldIdLst)
    for idx in range(len(sld_ids) - 1, -1, -1):
        if idx in keep:
            continue
        sld_id = sld_ids[idx]
        prs.part.drop_rel(sld_id.get(qn("r:id")))
        prs.slides._sldIdLst.remove(sld_id)


def _drop_dangling_slide_links(prs):
    """Beamer outline items hyperlink to section slides; remove links to deleted slides."""
    live = {id(s.part) for s in prs.slides}
    for slide in prs.slides:
        for r_id, rel in list(slide.part.rels.items()):
            if not rel.reltype.endswith("/slide") or rel.is_external:
                continue
            if id(rel.target_part) in live:
                continue
            for el in slide._element.iter():
                if el.get(qn("r:id")) == r_id and el.tag.endswith(("hlinkClick", "hlinkHover")):
                    el.getparent().remove(el)
            slide.part.drop_rel(r_id)


def _reorder(prs, ordered_slides):
    lst = prs.slides._sldIdLst
    by_part = {}
    for sld_id in list(lst):
        part = prs.part.related_part(sld_id.get(qn("r:id")))
        by_part[id(part)] = sld_id
    for sld_id in list(lst):
        lst.remove(sld_id)
    for slide in ordered_slides:
        lst.append(by_part[id(slide.part)])


def _replace_runs(shape, old, new):
    for p in shape.text_frame.paragraphs:
        text = "".join(r.text for r in p.runs)
        if old in text and p.runs:
            p.runs[0].text = text.replace(old, new)
            for r in p.runs[1:]:
                r.text = ""


def _fix_footer_text(slide):
    for shape in slide.shapes:
        if shape.has_text_frame:
            _replace_runs(shape, "August 31, 2026", DATE)


def _fix_page_totals(prs):
    total = len(prs.slides)
    footer_y = Cm(8.6)
    for slide in prs.slides:
        for shape in slide.shapes:
            if not shape.has_text_frame or shape.top < footer_y:
                continue
            # footer strip text must stay on one line
            shape._element.find(".//" + qn("a:bodyPr")).set("wrap", "none")
            ph = shape._element.find(".//" + qn("p:ph"))
            if ph is None or ph.get("type") != "sldNum":
                continue
            shape.left = Cm(14.55)
            shape.width = Cm(1.3)
            for p in shape.text_frame._txBody.findall(qn("a:p")):
                runs = p.findall(qn("a:r"))
                if not runs:
                    continue
                runs[0].find(qn("a:t")).text = f" / {total}"
                for r in runs[1:]:
                    p.remove(r)


def _set_outline(slide, active: int):
    """Rewrite the nine outline labels in place; keep the sphere bullet images."""

    def paint(run, idx):
        run.font.color.rgb = INK if idx == active else GREY
        run.font.size = Pt(11)
        run.font.name = FONT

    def set_para(p, label, idx, keep_prefix_runs=0):
        runs = p.runs
        for r in runs[keep_prefix_runs + 1:]:
            r.text = ""
        if len(runs) <= keep_prefix_runs:
            r = p.add_run()
        else:
            r = runs[keep_prefix_runs]
        r.text = label
        paint(r, idx)

    by_name = {s.name: s for s in slide.shapes if s.has_text_frame}
    # single-item boxes
    for name, idx in (("object 5", 1), ("object 11", 4), ("object 16", 6), ("object 22", 9)):
        sh = by_name[name]
        set_para(sh.text_frame.paragraphs[0], SECTIONS[idx - 1], idx)
        sh.width = Cm(10.5)
        sh.text_frame.word_wrap = False
    # item 5 keeps its "5  " number runs
    sh = by_name["object 13"]
    set_para(sh.text_frame.paragraphs[0], SECTIONS[4], 5, keep_prefix_runs=2)
    sh.width = Cm(10.5)
    sh.text_frame.word_wrap = False
    # two-item boxes
    for name, (a, b) in (("object 8", (2, 3)), ("object 19", (7, 8))):
        sh = by_name[name]
        paras = sh.text_frame.paragraphs
        set_para(paras[0], SECTIONS[a - 1], a)
        set_para(paras[1], SECTIONS[b - 1], b)
        sh.width = Cm(10.5)
        sh.text_frame.word_wrap = False
    # outline title stays "Outline"
    _fix_footer_text(slide)


# --------------------------------------------------------------------------- slide builders
def text_slide(prs, footer, title, lines, size=10):
    s = _new_slide(prs, footer)
    _title(s, title)
    _textbox(s, BODY_X, BODY_Y, BODY_W, BODY_H, lines, size=size)
    _fix_footer_text(s)
    return s


def table_slide(prs, footer, title, caption, rows, fracs, size=8, row_h=0.46, notes=None):
    s = _new_slide(prs, footer)
    _title(s, title)
    _caption(s, BODY_X, 1.05, BODY_W, "Table", caption)
    h = _table(s, 0.5, 1.6, 15.0, rows, fracs, size=size, row_h=row_h)
    if notes:
        _textbox(s, 0.5, 1.6 + h + 0.25, 15.0, 8.5 - (1.6 + h + 0.25), notes, size=9, color=MUTED)
    _fix_footer_text(s)
    return s


def figure_slide(prs, footer, title, fig, caption, notes):
    """Figure left, notes right (or full width if the figure is very wide)."""
    s = _new_slide(prs, footer)
    _title(s, title)
    path = DESIGN / fig
    with Image.open(path) as im:
        ratio = im.size[0] / im.size[1]
    if ratio > 2.0:
        px, w, h = _picture(s, path, 0.4, 1.1, 15.2, 4.9)
        _caption(s, 0.4, 1.1 + h + 0.08, 15.2, "Figure", caption)
        _textbox(s, 0.5, 1.1 + h + 0.6, 15.0, 8.4 - (1.1 + h + 0.6), notes, size=9)
    else:
        fig_w = 10.0
        px, w, h = _picture(s, path, 0.35, 1.1, fig_w, 6.85)
        _caption(s, 0.35, 1.1 + h + 0.08, fig_w, "Figure", caption)
        _textbox(s, 10.65, 1.2, 5.1, 7.1, notes, size=9, spacing_after=2)
    _fix_footer_text(s)
    return s


# --------------------------------------------------------------------------- build
def build():
    prs = Presentation(str(SRC))
    slides = list(prs.slides)

    footer = [
        copy.deepcopy(sh._element)
        for sh in slides[R1_FOOTER_SRC].shapes
        if sh._element.find(".//" + qn("p:ph")) is not None
        or (sh.has_text_frame and " ".join(sh.text_frame.text.split()) == "Capstone Project Introduction")
    ]

    title = slides[R1_TITLE]
    outlines = [slides[i] for i in R1_OUTLINES]
    lit = slides[R1_LIT_SUMMARY]
    n_r1 = len(slides)

    # ---- title slide: only change review number and date
    for sh in title.shapes:
        if sh.has_text_frame:
            _replace_runs(sh, "Review 1", "Review 2")
            _replace_runs(sh, "September 17, 2026", DATE)
    _fix_footer_text(title)

    # ---- outlines
    for k, sl in enumerate(outlines, start=1):
        _set_outline(sl, k)

    # ---- literature summary: caption + section title
    for sh in lit.shapes:
        if sh.has_text_frame:
            _replace_runs(sh, "Comprehensive summary of literature review of 6-8 journal publications",
                          "Summary of reviewed literature (carried forward from Review 01)")
    _fix_footer_text(lit)

    # ---- new content
    intro = text_slide(prs, footer, "Introduction", [
        "Breast cancer is a major healthcare problem where **early and accurate detection** improves patient outcomes.",
        "Machine Learning and Deep Learning can classify tumours as **Benign or Malignant**, but high-accuracy models "
        "often behave as **black boxes**, which limits clinical trust.",
        "This project designs an **Explainable AI framework** that combines multiple ML/DL models with "
        "**SHAP-based explanations** (and Grad-CAM for images in later phases).",
        "",
        "## Focus of Review 02 — Analysis & Design",
        "- Requirements analysis: functional and non-functional requirements",
        "- **Identification of tools, technologies and algorithms**",
        "- **Design strategy:** system architecture, workflow, DFD (Level 0 & 1) and UML diagrams",
        "- Implementation and experimental results are planned for the next review",
    ])

    gaps = text_slide(prs, footer, "From Research Gaps to Design Decisions", [
        "## Gap 1 — Fragmented modalities and datasets",
        "- Each reviewed study uses a single dataset / modality (tabular, ultrasound, histopathology or thermal).",
        "- **Design response:** modality-aware architecture with a tabular branch now and an image branch "
        "+ fusion head (with missing-modality masks) designed for later phases.",
        "## Gap 2 — Shallow or single-method explainability",
        "- XAI is applied inconsistently and often only as a global feature ranking.",
        "- **Design response:** local + global **SHAP** explanations for every tabular prediction; "
        "**Grad-CAM** planned for image regions; explanation is part of the output contract.",
        "## Gap 3 — No integrated, usable prototype",
        "- Most papers stop at metrics and heatmaps; none provide an end-to-end workflow or interface.",
        "- **Design response:** one workflow from data → models → explanation → **web interface**, "
        "specified with DFD and UML before implementation.",
    ], size=9.5)

    problem = text_slide(prs, footer, "Problem Statement", [
        "Highly accurate breast-cancer classifiers exist, but they are hard to interpret, are built for a single "
        "data modality, and are rarely delivered as usable systems.",
        "",
        "Therefore, this project designs an **Explainable AI framework** that:",
        "- Classifies tumours as **Benign or Malignant** from clinical / tabular features (images in later phases).",
        "- Compares multiple **ML and DL algorithms** under one evaluation protocol.",
        "- Explains each prediction using **SHAP** (Grad-CAM for images later).",
        "- Keeps heterogeneous public datasets **schema-separated** (no fake merging of feature tables).",
        "- Presents predictions and explanations through a **web interface**.",
        "",
        "## Scope of this review",
        "Analysis & Design only: requirements, tools/technologies/algorithms, architecture, workflow, DFD and UML.",
    ])

    objectives = text_slide(prs, footer, "Research Objectives (Analysis & Design)", [
        "## Objective 1 — Analyse and specify requirements",
        "Define functional and non-functional requirements for an explainable Benign/Malignant classification "
        "framework covering tabular data now and medical images later.",
        "## Objective 2 — Identify tools, technologies and algorithms",
        "Select the programming language, libraries, **ML/DL algorithms** and **XAI methods** (SHAP, LIME, "
        "Grad-CAM) that will implement the framework, with justification for each choice.",
        "## Objective 3 — Produce the design strategy",
        "Deliver the **system architecture**, **workflow**, **DFD Level 0 & 1** and **UML** (use case, class, "
        "sequence) diagrams that guide the implementation phase.",
    ])

    fr = table_slide(prs, footer, "Functional Requirements", "Functional requirements of the proposed system", [
        ["ID", "Requirement", "Priority"],
        ["FR-1", "Load and validate registered datasets (WDBC, WBCD, BUSI) with their schema and modality", "High"],
        ["FR-2", "Pre-process tabular features: label mapping, scaling, stratified train/test split", "High"],
        ["FR-3", "Train and evaluate the selected ML/DL models and produce a comparison table", "High"],
        ["FR-4", "Save the selected model, scaler and feature list for inference", "High"],
        ["FR-5", "Predict Benign/Malignant with probability for user-entered features", "High"],
        ["FR-6", "Generate SHAP local (per prediction) and global (feature ranking) explanations", "High"],
        ["FR-7", "Display prediction, explanation and model comparison in the web interface", "High"],
        ["FR-8", "Image pre-processing and CNN encoder interface for the BUSI branch", "Later phase"],
        ["FR-9", "Fuse tabular and image features with modality masks into one decision", "Later phase"],
    ], [0.09, 0.75, 0.16], size=8.5, row_h=0.6)

    nfr = _new_slide(prs, footer)
    _title(nfr, "Non-functional, Hardware & Software Requirements")
    _caption(nfr, 0.35, 1.05, 7.4, "Table", "Non-functional requirements", align=PP_ALIGN.LEFT)
    _table(nfr, 0.35, 1.55, 7.45, [
        ["ID", "Requirement"],
        ["NFR-1", "Reproducibility: fixed seed, scripted pipeline"],
        ["NFR-2", "Performance: result in < 2 s on a laptop CPU"],
        ["NFR-3", "Transparency: explanation with every prediction"],
        ["NFR-4", "Data integrity: no fabricated labels or merged schemas"],
        ["NFR-5", "Usability: usable by non-technical reviewers"],
        ["NFR-6", "Maintainability: modular packages, clear interfaces"],
        ["NFR-7", "Ethics: academic prototype, not a clinical device"],
    ], [0.2, 0.8], size=8, row_h=0.62)
    _caption(nfr, 8.15, 1.05, 7.45, "Table", "Hardware and software requirements", align=PP_ALIGN.LEFT)
    _table(nfr, 8.15, 1.55, 7.45, [
        ["Category", "Requirement"],
        ["Processor", "Multi-core CPU; GPU optional (CNN phase)"],
        ["Memory", "8 GB RAM (16 GB for image training)"],
        ["Storage", "5 GB for datasets, models, artifacts"],
        ["OS", "macOS / Linux / Windows 10+"],
        ["Language", "Python 3.10+"],
        ["Libraries", "scikit-learn, XGBoost, SHAP, pandas"],
        ["Interface", "Streamlit web application"],
    ], [0.3, 0.7], size=8, row_h=0.62)
    _fix_footer_text(nfr)

    tools = table_slide(prs, footer, "Tools & Technologies Identified", "Selected software stack and justification", [
        ["Category", "Tool / Technology", "Why it is used"],
        ["Programming language", "Python 3.10+", "Mature ML ecosystem, rapid prototyping"],
        ["ML framework", "scikit-learn", "Classical models, scaling, splits, metrics"],
        ["Gradient boosting", "XGBoost, LightGBM, CatBoost", "Strong learners for tabular data"],
        ["Explainability (XAI)", "SHAP, LIME", "Local and global feature attributions"],
        ["Data handling", "pandas, NumPy, PyYAML", "Tables, arrays, dataset registry config"],
        ["Visualisation", "Matplotlib, Seaborn", "EDA plots and design figures"],
        ["Web interface", "Streamlit", "Interactive prediction + explanation UI"],
        ["Image DL (later)", "PyTorch / TensorFlow, Pillow", "CNN encoder for BUSI ultrasound"],
        ["Version control", "Git, GitHub", "Collaboration and reproducibility"],
    ], [0.24, 0.32, 0.44], size=8.5, row_h=0.6)

    stack = figure_slide(prs, footer, "Technology Stack Selection", "fig_tech_stack_bars.png",
                         "Relative emphasis of each technology in the design", [
        "## How to read the chart",
        "- Bar length = how central the tool is to the framework design.",
        "- **Teal** = core stack for the tabular branch.",
        "- **Orange** = planned extensions (image CNN, Grad-CAM).",
        "## Key choices",
        "- Python + scikit-learn as the base.",
        "- Boosting libraries for strong tabular baselines.",
        "- SHAP as the primary XAI method.",
        "- Streamlit for the interface.",
    ])

    algos = table_slide(prs, footer, "Algorithms Identified", "ML / DL algorithms and XAI methods selected for the framework", [
        ["Algorithm / Method", "Type", "Role in the framework"],
        ["Logistic Regression", "Linear ML", "Baseline comparator"],
        ["Decision Tree", "Tree-based ML", "Interpretable baseline"],
        ["Random Forest", "Ensemble", "Primary tabular candidate (fast tree SHAP)"],
        ["Support Vector Machine (RBF)", "Kernel ML", "Strong margin-based comparator"],
        ["K-Nearest Neighbours", "Instance-based", "Comparator (best in Khater et al. on WBC)"],
        ["XGBoost / LightGBM / CatBoost", "Gradient boosting", "High-capacity tabular learners"],
        ["Multi-Layer Perceptron (64→32, ReLU)", "Tabular deep learning", "Neural-network comparator"],
        ["CNN (ResNet / EfficientNet)", "Image deep learning", "BUSI ultrasound branch (later phase)"],
        ["SHAP / LIME", "XAI", "Feature-level explanations of predictions"],
        ["Grad-CAM", "XAI", "Image-region explanations (later phase)"],
    ], [0.38, 0.24, 0.38], size=8.5, row_h=0.56)

    evaluation = table_slide(prs, footer, "Evaluation Design", "How the identified algorithms will be compared", [
        ["Item", "Design decision"],
        ["Split protocol", "80/20 stratified train/test split, fixed random seed; scaler fitted on training data only"],
        ["Metrics", "Accuracy, Precision, Recall (sensitivity), Specificity, F1-score, ROC-AUC, confusion matrix"],
        ["Clinical priority", "Recall is weighted heavily — a missed malignant case is costlier than a false alarm"],
        ["Model selection", "Best accuracy, ties broken by recall and compatibility with tree-based SHAP"],
        ["Explanation check", "Global SHAP ranking compared against features reported in the literature"],
        ["Data rule", "Each dataset is trained within its own schema; no merged feature table"],
    ], [0.22, 0.78], size=8.5, row_h=0.72)

    arch = figure_slide(prs, footer, "System Architecture", "fig_architecture.png", "Proposed system architecture", [
        "## Layers",
        "- **Data:** dataset registry (schema + modality per source)",
        "- **Branches:** tabular models; image CNN (later)",
        "- **Decision:** model selection; fusion head with modality masks (later)",
        "- **Explanation:** SHAP; Grad-CAM (later)",
        "- **Presentation:** web interface",
        "## Output",
        "Benign / Malignant + probability + explanation",
    ])

    workflow = figure_slide(prs, footer, "System Workflow", "fig_workflow.png", "Proposed system workflow", [
        "- **Data:** register datasets and validate schemas  →  **Pre-process:** clean, encode labels, scale, split.",
        "- **Train & evaluate:** compare the identified algorithms on the same protocol  →  select the model.",
        "- **Explain & deliver:** SHAP explanations for each prediction, shown together in the web interface.",
    ])

    modules = table_slide(prs, footer, "Module Design", "Modules of the proposed system", [
        ["Module", "Responsibility", "Phase"],
        ["Dataset registry", "Declare datasets, schema_id, modality and file paths", "Design → Review 03"],
        ["Data validation / provenance", "Check labels, duplicates and one schema per dataset", "Design → Review 03"],
        ["Tabular pre-processing", "Label mapping, scaling, stratified split", "Design → Review 03"],
        ["Model zoo & evaluator", "Train identified algorithms; compute metrics; select model", "Design → Review 03"],
        ["Explainer", "SHAP local / global explanations (LIME optional)", "Design → Review 03"],
        ["Web interface", "Input features; show prediction and explanation", "Design → Review 03"],
        ["Image encoder", "Resize / normalise images; CNN feature extractor", "Later phase"],
        ["Fusion head", "Combine tabular and image features with modality masks", "Later phase"],
    ], [0.27, 0.53, 0.20], size=8.5, row_h=0.64)

    dfd0 = figure_slide(prs, footer, "DFD — Level 0 (Context Diagram)", "fig_dfd_level0.png",
                        "DFD Level 0 — context diagram", [
        "## External entities",
        "- **Clinician / reviewer:** sends features, gets prediction + explanation",
        "- **Public datasets:** WDBC, WBCD, BUSI",
        "- **Web UI:** shows the result",
        "- **Artifacts:** saved models and reports",
        "## Process 0",
        "The whole framework as a single process.",
    ])

    dfd1 = figure_slide(prs, footer, "DFD — Level 1 (Major Processes)", "fig_dfd_level1.png",
                        "DFD Level 1 — major processes", [
        "## Processes",
        "- 1.0 Ingest & validate data",
        "- 2.0 Pre-process tabular / image",
        "- 3.0 Train & compare models",
        "- 4.0 Explain (SHAP)",
        "- 5.0 Present via UI",
        "## Data stores",
        "- D1 Dataset registry",
        "- D2 Processed data",
        "- D3 Model store",
    ])

    usecase = figure_slide(prs, footer, "UML — Use Case Diagram", "fig_uml_usecase.png", "UML use case diagram", [
        "## Actors",
        "- **User / reviewer**",
        "- **Developer / admin**",
        "## Main use cases",
        "- Enter features and get prediction",
        "- View SHAP explanation",
        "- Compare models",
        "- Register datasets, train and evaluate models",
    ])

    cls = figure_slide(prs, footer, "UML — Class Diagram", "fig_uml_class.png", "UML class diagram (logical design)", [
        "## Core classes",
        "- **DatasetRegistry:** schema, modality, paths",
        "- **DataValidator:** labels, duplicates",
        "- **TabularTrainer:** training + metrics",
        "- **Explainer:** SHAP local / global",
        "- **StreamlitApp:** prediction view",
        "- **ImageEncoder, FusionHead:** later phase",
        "## Design principle",
        "Modular, so image and fusion parts plug in later.",
    ])

    seq = figure_slide(prs, footer, "UML — Sequence Diagram", "fig_uml_sequence.png",
                       "UML sequence diagram — predict and explain", [
        "## Predict & explain flow",
        "- User submits features in the UI.",
        "- UI sends them to the pre-processor (scaling).",
        "- Model returns class + probability.",
        "- Explainer computes SHAP values.",
        "- UI shows prediction with top contributing features.",
    ])

    conclusion = text_slide(prs, footer, "Conclusion", [
        "## Work completed in Review 02 (Analysis & Design)",
        "- Problem analysed and research gaps translated into **design decisions**.",
        "- **Functional and non-functional requirements** specified, with hardware/software requirements.",
        "- **Tools and technologies identified:** Python, scikit-learn, XGBoost/LightGBM/CatBoost, SHAP, Streamlit "
        "(PyTorch/TensorFlow and Grad-CAM for the image phase).",
        "- **Algorithms identified:** LR, DT, RF, SVM, KNN, boosting family, MLP; CNN for images; SHAP / LIME / Grad-CAM for XAI.",
        "- **Design strategy completed:** system architecture, workflow, module design, DFD Level 0 & 1, "
        "UML use case, class and sequence diagrams.",
        "",
        "## Next phase (Review 03 — Implementation)",
        "Implement the tabular pipeline and SHAP explanations, build the web interface, and start the BUSI image branch.",
    ])

    refs = text_slide(prs, footer, "References", [
        "[1] T. Khater et al., “An Explainable Artificial Intelligence Model for the Classification of Breast Cancer,” IEEE Access, 2023.",
        "[2] J. Ridha, K. Saddami, M. Riswan and R. Roslidar, “An Explainable Artificial Intelligence Framework for Breast Cancer Detection,” IJEEEMI, vol. 7, no. 2, 2025.",
        "[3] Y. Zou and P. Miao, “Explainable AI-enabled hybrid deep learning architecture for breast cancer detection,” Frontiers in Immunology, vol. 16, 2025.",
        "[4] M. R. Alom et al., “An explainable AI-driven deep neural network for accurate breast cancer detection from histopathological and ultrasound images,” Scientific Reports, 2025.",
        "[5] M. S. H. Shaon et al., “A comparative study of machine learning models with LASSO and SHAP feature selection for breast cancer prediction,” Healthcare Analytics, vol. 6, 2024.",
        "[6] W. H. Wolberg, W. N. Street and O. L. Mangasarian, “Breast Cancer Wisconsin (Diagnostic) Data Set,” UCI Machine Learning Repository.",
        "[7] W. Al-Dhabyani et al., “Dataset of breast ultrasound images,” Data in Brief, vol. 28, 2020.",
        "[8] S. M. Lundberg and S.-I. Lee, “A Unified Approach to Interpreting Model Predictions,” NeurIPS, 2017.",
        "[9] R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization,” ICCV, 2017.",
    ], size=8.5)

    o = outlines
    order = [
        title,
        o[0], intro,
        o[1], lit, gaps,
        o[2], problem, objectives,
        o[3], fr, nfr,
        o[4], tools, stack,
        o[5], algos, evaluation,
        o[6], arch, workflow, modules,
        o[7], dfd0, dfd1, usecase, cls, seq,
        o[8], conclusion,
        refs,
    ]
    # New slides were appended after the Review 1 slides, so their part names
    # cannot collide with the ones we keep; drop the unused Review 1 slides now.
    _delete_slides(prs, {R1_TITLE, R1_LIT_SUMMARY, *R1_OUTLINES} | set(range(n_r1, len(prs.slides))))
    _drop_dangling_slide_links(prs)
    _reorder(prs, order)
    prs.part.rename_slide_parts([sld.get(qn("r:id")) for sld in prs.slides._sldIdLst])
    _fix_page_totals(prs)

    OUT_REPO.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_REPO))
    shutil.copy2(OUT_REPO, OUT_DL)
    print("Wrote", OUT_REPO)
    print("Wrote", OUT_DL)
    print("Slides:", len(prs.slides))


if __name__ == "__main__":
    build()
