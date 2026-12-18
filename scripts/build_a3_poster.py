"""Build the GITAM A3 research poster (Capstone Review 02) on a clean computed grid.

Uses the A4 template only for the GITAM logo; slide size is true A3 (29.7 × 42 cm)
with larger type and figures so the poster reads clearly when printed.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path.home() / "Downloads" / "A4 Poster Template.pptx"
DESIGN = ROOT / "artifacts" / "design"
OUT_REPO = ROOT / "docs" / "reports" / "Capstone_A3_Research_Poster.pptx"
OUT_DL = Path.home() / "Downloads" / "Capstone_A3_Research_Poster.pptx"

TEAL = RGBColor(0x0D, 0x5F, 0x5F)
TEAL_DARK = RGBColor(0x0A, 0x4A, 0x4A)
INK = RGBColor(0x14, 0x20, 0x33)
MUTED = RGBColor(0x5A, 0x6A, 0x7C)
PANEL = RGBColor(0xFF, 0xFC, 0xF7)
PANEL_LINE = RGBColor(0xD7, 0xCD, 0xC0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
STRIP = RGBColor(0xEF, 0xE8, 0xDE)

PAGE_W = 29.7
PAGE_H = 42.0
MARGIN = 1.15
GAP = 0.45
COL_W = (PAGE_W - 2 * MARGIN - GAP) / 2
LEFT_X = MARGIN
RIGHT_X = MARGIN + COL_W + GAP
HEAD_H = 0.9
PAD = 0.28


def _clear_slide_keep_logo(slide):
    logo_blob = None
    for shape in list(slide.shapes):
        if shape.shape_type == 13 and logo_blob is None:  # PICTURE
            logo_blob = shape.image.blob
        shape._element.getparent().remove(shape._element)
    return logo_blob


def _rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Cm(x), Cm(y), Cm(w), Cm(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(0.75)
    s.shadow.inherit = False
    if s.has_text_frame:
        s.text_frame.text = ""
    return s


def _text(slide, x, y, w, h, lines, size=8, bold=False, color=INK, align=PP_ALIGN.LEFT,
          anchor=MSO_ANCHOR.TOP, italic=False, font="Calibri", spacing_after=1.5, bullet=False):
    tb = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Cm(0.12)
    tf.margin_top = tf.margin_bottom = Cm(0.06)
    tf.vertical_anchor = anchor
    if isinstance(lines, str):
        lines = [lines]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing_after)
        p.line_spacing = 1.05
        run_bold = bold
        txt = line
        # allow "**Heading:** rest" mini-markup -> bold prefix
        if txt.startswith("**") and "**" in txt[2:]:
            end = txt.index("**", 2)
            head = txt[2:end]
            rest = txt[end + 2:]
            r1 = p.add_run()
            r1.text = head
            r1.font.bold = True
            r1.font.size = Pt(size)
            r1.font.name = font
            r1.font.color.rgb = color
            r2 = p.add_run()
            r2.text = rest
            r2.font.size = Pt(size)
            r2.font.name = font
            r2.font.color.rgb = color
            r2.font.italic = italic
            continue
        r = p.add_run()
        r.text = txt
        r.font.size = Pt(size)
        r.font.bold = run_bold
        r.font.italic = italic
        r.font.name = font
        r.font.color.rgb = color
    return tb


def _panel(slide, x, y, w, h, title):
    """Rounded panel with a teal header band. Returns (content_x, content_y, content_w, content_h)."""
    _rect(slide, x, y, w, h, PANEL, line=PANEL_LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.04
    band = _rect(slide, x, y, w, HEAD_H, TEAL)
    tf = band.text_frame
    tf.margin_left = Cm(0.3)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.name = "Calibri"
    r.font.color.rgb = WHITE
    return x + PAD, y + HEAD_H + 0.12, w - 2 * PAD, h - HEAD_H - 0.24


def _picture(slide, path: Path, x, y, max_w, max_h):
    """Fit picture inside (max_w x max_h) preserving aspect; centered horizontally."""
    if not path.exists():
        return None
    from PIL import Image

    with Image.open(path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w = max_w
    h = w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    px = x + (max_w - w) / 2
    return slide.shapes.add_picture(str(path), Cm(px), Cm(y), Cm(w), Cm(h))


def _mini_table(slide, x, y, w, rows, col_fracs, size=7.5, header_fill=TEAL):
    nrows, ncols = len(rows), len(rows[0])
    row_h = 0.72
    tbl_shape = slide.shapes.add_table(nrows, ncols, Cm(x), Cm(y), Cm(w), Cm(row_h * nrows))
    table = tbl_shape.table
    for ci, frac in enumerate(col_fracs):
        table.columns[ci].width = Cm(w * frac)
    for ri, row in enumerate(rows):
        table.rows[ri].height = Cm(row_h)
        for ci, val in enumerate(row):
            cell = table.cell(ri, ci)
            cell.margin_left = cell.margin_right = Cm(0.08)
            cell.margin_top = cell.margin_bottom = Cm(0.03)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(size)
            r.font.name = "Calibri"
            if ri == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_fill
                r.font.bold = True
                r.font.color.rgb = WHITE
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if ri % 2 else RGBColor(0xF6, 0xF1, 0xEA)
                r.font.color.rgb = INK
    return row_h * nrows


def _logo_from_template():
    if not TEMPLATE.exists():
        return None
    t = Presentation(str(TEMPLATE))
    return _clear_slide_keep_logo(t.slides[0])


def build():
    prs = Presentation()
    prs.slide_width = Cm(PAGE_W)
    prs.slide_height = Cm(PAGE_H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    logo_blob = _logo_from_template()

    # ---------------- Header band ----------------
    HEADER_H = 3.7
    _rect(slide, 0, 0, PAGE_W, HEADER_H, TEAL)
    _rect(slide, 0, HEADER_H, PAGE_W, 0.08, TEAL_DARK)

    if logo_blob:
        import io

        pic = slide.shapes.add_picture(io.BytesIO(logo_blob), Cm(PAGE_W - MARGIN - 3.35), Cm(0.35), height=Cm(3.0))
        # white rounded backing for logo legibility
        back = _rect(slide, PAGE_W - MARGIN - 3.55, 0.25, 3.7, 3.25, WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        back.adjustments[0] = 0.12
        # move backing behind picture
        back._element.getparent().remove(back._element)
        slide.shapes._spTree.insert(2, back._element)

    title_w = PAGE_W - 2 * MARGIN - 4.2
    _text(
        slide, MARGIN, 0.28, title_w, 1.55,
        "An Explainable AI Framework for Early Breast Cancer Detection and Classification "
        "Using Advanced Machine Learning and Deep Learning Algorithms",
        size=16, bold=True, color=WHITE, anchor=MSO_ANCHOR.TOP, spacing_after=0,
    )
    _text(
        slide, MARGIN, 1.9, title_w, 0.55,
        "Team: Name 1 (Regd. No) • Name 2 (Regd. No) • Name 3 (Regd. No) • Name 4 (Regd. No)   |   Guide: [Faculty Name], [Designation]",
        size=10.5, color=WHITE, spacing_after=0,
    )
    _text(
        slide, MARGIN, 2.5, title_w, 0.55,
        "Department of Computer Science & Engineering  •  GITAM School of Technology  •  GITAM (Deemed to be University), Visakhapatnam",
        size=10, color=RGBColor(0xDF, 0xF1, 0xEE), spacing_after=0,
    )
    _text(
        slide, MARGIN, 3.1, title_w, 0.5,
        "Capstone Project — Review 02 (Analysis & Design)",
        size=10.5, bold=True, color=RGBColor(0xFF, 0xD8, 0xBC), spacing_after=0,
    )

    # ---------------- Sub strip ----------------
    STRIP_Y = HEADER_H + 0.08 + 0.22
    STRIP_H = 0.85
    _rect(slide, MARGIN, STRIP_Y, PAGE_W - 2 * MARGIN, STRIP_H, STRIP, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.3
    _text(
        slide, MARGIN + 0.15, STRIP_Y + 0.02, PAGE_W - 2 * MARGIN - 0.3, STRIP_H,
        "**Capstone Review 02 — Analysis & Design.**  This poster covers problem analysis, proposed system design, "
        "workflow / architecture / DFD / UML, and identification of tools, technologies and algorithms.",
        size=11, anchor=MSO_ANCHOR.MIDDLE, spacing_after=0,
    )

    TOP = STRIP_Y + STRIP_H + 0.4

    # ---------------- Footer ----------------
    FOOT_H = 0.8
    FOOT_Y = PAGE_H - FOOT_H
    _rect(slide, 0, FOOT_Y, PAGE_W, FOOT_H, TEAL)
    _text(
        slide, MARGIN, FOOT_Y + 0.02, PAGE_W - 2 * MARGIN, FOOT_H,
        "GITAM School of Technology  |  Capstone Review 02 (Analysis & Design)  •  github.com/Pritz395/capstone  •  Academic prototype — not a clinical device",
        size=9.5, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, spacing_after=0,
    )

    # ---------------- References (full width, bottom) ----------------
    REF_H = 3.4
    REF_Y = FOOT_Y - 0.3 - REF_H
    cx, cy, cw, ch = _panel(slide, MARGIN, REF_Y, PAGE_W - 2 * MARGIN, REF_H, "REFERENCES")
    half = (cw - 0.3) / 2
    _text(slide, cx, cy, half, ch, [
        "[1] T. Khater et al., “An Explainable Artificial Intelligence Model for the Classification of Breast Cancer,” IEEE Access, 2023.",
        "[2] M. S. H. Shaon et al., “A comparative study of ML models with LASSO and SHAP feature selection for breast cancer prediction,” Healthcare Analytics, 2024.",
        "[3] M. R. Alom et al., “An explainable AI-driven deep neural network for breast cancer detection from histopathological and ultrasound images,” Sci. Reports, 2025.",
    ], size=9, spacing_after=2)
    _text(slide, cx + half + 0.4, cy, half, ch, [
        "[4] Y. Zou and P. Miao, “Explainable AI-enabled hybrid deep learning architecture for breast cancer detection,” Front. Immunol., 2025.",
        "[5] J. Ridha et al., “An Explainable Artificial Intelligence Framework for Breast Cancer Detection,” IJEEEMI, vol. 7, no. 2, 2025.",
        "[6] W. H. Wolberg et al., WDBC / WBCD datasets, UCI ML Repository; W. Al-Dhabyani et al., BUSI ultrasound dataset.",
    ], size=9, spacing_after=2)

    BOTTOM = REF_Y - 0.4  # columns must end here
    AVAIL = BOTTOM - TOP

    # ---------------- LEFT COLUMN ----------------
    # heights (cm) — tuned to sum to AVAIL with 4 gaps
    L_GAP = 0.4
    h_abs, h_intro, h_obj, h_algo = 6.2, 4.1, 5.8, 8.4
    h_concl = AVAIL - (h_abs + h_intro + h_obj + h_algo) - 4 * L_GAP

    y = TOP
    cx, cy, cw, ch = _panel(slide, LEFT_X, y, COL_W, h_abs, "ABSTRACT")
    _text(slide, cx, cy, cw, ch, [
        "Breast cancer outcomes improve with early, reliable classification, yet many high-accuracy ML/DL models are black boxes. "
        "We propose an explainable AI framework that classifies tumours as Benign or Malignant from clinical / tabular features "
        "and, in later phases, medical images — with human-readable explanations for each decision.",
        "This Analysis & Design checkpoint defines the problem, reviews related work, states objectives and requirements, "
        "and presents the system architecture, workflow, DFDs, UML views, and the tools / algorithms selected for implementation.",
    ], size=11, spacing_after=4)
    y += h_abs + L_GAP

    cx, cy, cw, ch = _panel(slide, LEFT_X, y, COL_W, h_intro, "INTRODUCTION & RESEARCH GAP")
    _text(slide, cx, cy, cw, ch, [
        "**Context: **Diagnosis relies on expert reading of cytology features and imaging; AI can give a consistent second opinion.",
        "**Literature: **Wisconsin tabular ML reaches ~97–99 %; CNNs on ultrasound / histopathology reach ~90–97 %; SHAP, LIME and Grad-CAM are added for trust.",
        "**Gap: **(1) interpretability of strong models, (2) tabular and image pipelines kept in silos, (3) explanations rarely reach an end-user interface.",
    ], size=10.5, spacing_after=3)
    y += h_intro + L_GAP

    cx, cy, cw, ch = _panel(slide, LEFT_X, y, COL_W, h_obj, "OBJECTIVES")
    _text(slide, cx, cy, cw, ch, [
        "1. Review ML / DL / XAI literature on breast-cancer detection and identify the research gap.",
        "2. Analyse the problem and define functional / non-functional requirements for an explainable classifier.",
        "3. Design a Benign / Malignant framework that supports tabular data first and medical images later.",
        "4. Identify ML / DL algorithms, explainability methods and tools for the tabular and image branches.",
        "5. Produce workflow, architecture, DFD and UML design artefacts for Review 02.",
        "6. Specify the CNN encoder and missing-modality fusion path for subsequent implementation phases.",
    ], size=10.5, spacing_after=2.5)
    y += h_obj + L_GAP

    cx, cy, cw, ch = _panel(slide, LEFT_X, y, COL_W, h_algo, "PROPOSED FRAMEWORK & ARCHITECTURE")
    _text(slide, cx, cy, cw, 2.7, [
        "**Tabular branch (designed): **clinical features → scaling → model zoo {LR, DT, RF, SVM, KNN, XGBoost, LightGBM, CatBoost, MLP} → selected model → SHAP → web UI.",
        "**Image / fusion (designed next): **image → CNN encoder → z_img; tabular → adapter → z_tab; fusion head with modality masks → one prediction; Grad-CAM for images.",
    ], size=10.5, spacing_after=3)
    _picture(slide, DESIGN / "fig_architecture.png", cx, cy + 2.85, cw, ch - 2.95)
    y += h_algo + L_GAP

    cx, cy, cw, ch = _panel(slide, LEFT_X, y, COL_W, h_concl, "CONCLUSION & NEXT STEPS")
    _text(slide, cx, cy, cw, ch, [
        "**Takeaway: **Analysis & Design for Review 02 is complete: requirements, architecture, DFDs, UML and tool / algorithm identification are documented.",
        "**Next (implementation): **tabular model training and evaluation → SHAP explanations → web UI → BUSI CNN → fusion with modality masks.",
        "**Scope note: **academic decision-support prototype; not a clinical device. Public tabular and image datasets are unpaired.",
    ], size=10.5, spacing_after=3)

    # ---------------- RIGHT COLUMN ----------------
    R_GAP = 0.4
    h_meth = 8.8
    h_res = 11.5
    h_design = AVAIL - h_meth - h_res - 2 * R_GAP

    y = TOP
    cx, cy, cw, ch = _panel(slide, RIGHT_X, y, COL_W, h_meth, "METHODOLOGY")
    _text(slide, cx, cy, cw, 3.6, [
        "**Planned data sources: **WDBC (tabular FNA features), WBCD (ordinal cytology scores), BUSI (ultrasound images). Each dataset keeps its own schema; schemas are never fake-merged.",
        "**Evaluation design: **stratified train/test split; scaler fit on train only; metrics: Accuracy, Precision, Recall, Specificity, F1, ROC-AUC.",
        "**Tools (identified): **Python, scikit-learn, XGBoost / LightGBM / CatBoost, SHAP, Streamlit, pandas, YAML dataset registry.",
    ], size=10.5, spacing_after=3)
    _picture(slide, DESIGN / "fig_workflow.png", cx, cy + 3.75, cw, ch - 3.9)
    y += h_meth + R_GAP

    cx, cy, cw, ch = _panel(slide, RIGHT_X, y, COL_W, h_res, "ALGORITHMS & TOOLS IDENTIFIED")
    th = _mini_table(
        slide, cx, cy, cw,
        [
            ["Algorithm / Method", "Type", "Role in design"],
            ["Logistic Regression, Decision Tree, KNN", "Classical ML", "Baselines for comparison"],
            ["Random Forest, SVM", "Ensemble / kernel", "Primary tabular candidates"],
            ["XGBoost / LightGBM / CatBoost", "Gradient boosting", "High-capacity tabular learners"],
            ["MLP (64→32, ReLU)", "Tabular DL", "Neural comparator"],
            ["SHAP (+ LIME); Grad-CAM (images)", "XAI", "Explain predictions"],
            ["CNN / ResNet / EfficientNet", "Image DL", "BUSI branch (later phase)"],
        ],
        [0.42, 0.24, 0.34], size=10,
    )
    _text(slide, cx, cy + th + 0.15, cw, 1.35, [
        "Selection rationale: cover classical, ensemble and neural tabular models; pair tree models with SHAP; "
        "keep image CNN and Grad-CAM as designed extensions under the same Benign / Malignant output contract.",
    ], size=10, spacing_after=0, color=MUTED)
    _picture(slide, DESIGN / "fig_tech_stack_bars.png", cx, cy + th + 1.7, cw, ch - th - 1.85)
    y += h_res + R_GAP

    cx, cy, cw, ch = _panel(slide, RIGHT_X, y, COL_W, h_design, "DESIGN STRATEGY — DFD & UML")
    _text(slide, cx, cy, cw, 1.0, [
        "Context DFD (left) and predict-and-explain sequence (right); Level-1 DFD, use-case and class diagrams are in the report.",
    ], size=10, spacing_after=0, color=MUTED)
    half = (cw - 0.3) / 2
    _picture(slide, DESIGN / "fig_dfd_level0.png", cx, cy + 1.1, half, ch - 1.2)
    _picture(slide, DESIGN / "fig_uml_sequence.png", cx + half + 0.3, cy + 1.1, half, ch - 1.2)

    OUT_REPO.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_REPO))
    shutil.copy2(OUT_REPO, OUT_DL)
    print("Wrote", OUT_REPO)
    print("Wrote", OUT_DL)


if __name__ == "__main__":
    build()
