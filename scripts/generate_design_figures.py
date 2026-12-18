"""Generate Review-2 design figures for the report and Streamlit UI."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "design"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "bg": "#f3efe8",
    "box": "#fffcf7",
    "border": "#142033",
    "accent": "#0d5f5f",
    "accent2": "#c45c2a",
    "muted": "#5a6a7c",
    "tab": "#d7f1e3",
    "img": "#cfe8e2",
    "xai": "#ffd8bc",
}


def _setup(ax, title: str):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_facecolor(COLORS["bg"])
    ax.set_title(title, fontsize=13, fontweight="bold", color=COLORS["border"], pad=10)


def _box(ax, x, y, w, h, text, fc=None, ec=None, fontsize=8):
    fc = fc or COLORS["box"]
    ec = ec or COLORS["border"]
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.2, edgecolor=ec, facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=COLORS["border"], wrap=True)


def _arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=1.4),
    )


def fig_tech_stack_bars():
    """Horizontal bars: selected stack emphasis for Review 2."""
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    items = [
        ("scikit-learn (core ML)", 95),
        ("SHAP (XAI)", 90),
        ("Streamlit (UI)", 85),
        ("XGBoost / LightGBM / CatBoost", 80),
        ("pandas / numpy", 78),
        ("MLP (tabular DL)", 70),
        ("Dataset registry (YAML)", 75),
        ("CNN / ResNet / EfficientNet (planned)", 45),
        ("Grad-CAM (planned)", 40),
        ("Fusion head (designed)", 35),
    ]
    labels = [i[0] for i in items][::-1]
    vals = [i[1] for i in items][::-1]
    colors = [COLORS["accent"] if v >= 60 else COLORS["accent2"] for v in vals]

    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, height=0.65, edgecolor=COLORS["border"], linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Design emphasis (core stack vs planned extension)", fontsize=9, color=COLORS["muted"])
    ax.set_title("Figure: Tools / Technology Stack Selection", fontsize=12, fontweight="bold")
    for yi, v in zip(y, vals):
        ax.text(v + 1.5, yi, f"{v}", va="center", fontsize=8, color=COLORS["muted"])
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = OUT / "fig_tech_stack_bars.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    return path


def fig_workflow():
    fig, ax = plt.subplots(figsize=(10, 3.8), facecolor=COLORS["bg"])
    _setup(ax, "Figure: System Workflow (Analysis & Design)")
    ax.set_ylim(0, 4)
    ax.set_xlim(0, 12)
    steps = [
        (0.3, "1. Datasets\nWDBC/WBCD/BUSI"),
        (2.3, "2. Preprocess\nscale / validate"),
        (4.3, "3. Train\nML / DL models"),
        (6.3, "4. Evaluate\nmetrics / ROC"),
        (8.3, "5. Explain\nSHAP / XAI"),
        (10.2, "6. UI\nStreamlit"),
    ]
    for x, t in steps:
        _box(ax, x, 1.2, 1.7, 1.5, t, fc=COLORS["tab"], fontsize=7.5)
    for i in range(len(steps) - 1):
        _arrow(ax, steps[i][0] + 1.7, 1.95, steps[i + 1][0], 1.95)
    ax.text(6, 0.45, "Tabular branch first · image CNN and fusion added in later phases",
            ha="center", fontsize=8, color=COLORS["muted"])
    path = OUT / "fig_workflow.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    return path


def fig_architecture():
    fig, ax = plt.subplots(figsize=(9.5, 7.2), facecolor=COLORS["bg"])
    _setup(ax, "Figure: Proposed System Architecture")

    _box(ax, 2.5, 8.6, 5, 0.9, "User Input (tabular and/or image)", fc=COLORS["xai"], fontsize=9)
    _arrow(ax, 5, 8.6, 5, 8.15)

    _box(ax, 0.4, 6.4, 4.0, 1.5, "TABULAR BRANCH\nWDBC / WBCD\nSchema adapters → ML / MLP\nz_tab", fc=COLORS["tab"], fontsize=8)
    _box(ax, 5.6, 6.4, 4.0, 1.5, "IMAGE BRANCH\nBUSI (+ BreakHis later)\nCNN / ResNet / EfficientNet\nz_img  (later phase)", fc=COLORS["img"], fontsize=8)
    _arrow(ax, 2.4, 6.4, 4.2, 5.5)
    _arrow(ax, 7.6, 6.4, 5.8, 5.5)

    _box(ax, 2.8, 4.4, 4.4, 1.1, "FUSION HEAD\n(missing-modality masks)\n(later phase)", fc=COLORS["box"], fontsize=8)
    _arrow(ax, 5, 4.4, 5, 3.85)

    _box(ax, 2.8, 2.9, 4.4, 0.85, "Output: Benign / Malignant + probability", fc=COLORS["xai"], fontsize=8)
    _arrow(ax, 3.5, 2.9, 2.2, 2.2)
    _arrow(ax, 6.5, 2.9, 7.8, 2.2)

    _box(ax, 0.5, 1.1, 3.4, 1.0, "SHAP (tabular XAI)\nlocal + global", fc=COLORS["tab"], fontsize=8)
    _box(ax, 6.1, 1.1, 3.4, 1.0, "Grad-CAM (image XAI)\nlater phase", fc=COLORS["img"], fontsize=8)

    _box(ax, 0.4, 0.15, 9.2, 0.7,
         "Data layer: dataset registry with provenance · schemas never fake-merged",
         fc="#efe8de", fontsize=7.5)
    path = OUT / "fig_architecture.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    return path


def fig_dfd0():
    fig, ax = plt.subplots(figsize=(8.5, 5.5), facecolor=COLORS["bg"])
    _setup(ax, "Figure: DFD Level 0 — Context Diagram")

    # external entities
    for (x, y, t) in [
        (0.4, 7.2, "Clinician /\nReviewer"),
        (7.8, 7.2, "Public\nDatasets"),
        (0.4, 1.5, "Web UI\n(Streamlit)"),
        (7.8, 1.5, "Artifacts\n(models/metrics)"),
    ]:
        ax.add_patch(Rectangle((x, y), 1.8, 1.3, fill=True, facecolor="#ebe3d8",
                               edgecolor=COLORS["border"], linewidth=1.2))
        ax.text(x + 0.9, y + 0.65, t, ha="center", va="center", fontsize=8)

    # process circle
    circ = Circle((5, 5), 1.35, facecolor=COLORS["tab"], edgecolor=COLORS["border"], lw=1.5)
    ax.add_patch(circ)
    ax.text(5, 5, "0\nExplainable Breast\nCancer Framework", ha="center", va="center", fontsize=8)

    _arrow(ax, 2.2, 7.6, 3.9, 5.9)
    ax.text(2.7, 7.0, "feature values\n/ review queries", fontsize=6.5, color=COLORS["muted"])
    _arrow(ax, 7.8, 7.6, 6.1, 5.9)
    ax.text(6.6, 7.0, "raw samples", fontsize=6.5, color=COLORS["muted"])
    _arrow(ax, 3.9, 4.1, 2.2, 2.8)
    ax.text(2.5, 3.6, "prediction +\nexplanation", fontsize=6.5, color=COLORS["muted"])
    _arrow(ax, 6.1, 4.1, 7.8, 2.8)
    ax.text(6.5, 3.5, "saved models\n& reports", fontsize=6.5, color=COLORS["muted"])

    path = OUT / "fig_dfd_level0.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    return path


def fig_dfd1():
    fig, ax = plt.subplots(figsize=(10, 6.5), facecolor=COLORS["bg"])
    _setup(ax, "Figure: DFD Level 1 — Major Processes")

    procs = [
        (0.4, 5.0, "1.0\nIngest &\nValidate Data"),
        (3.5, 5.0, "2.0\nPreprocess\nTabular/Image"),
        (6.6, 5.0, "3.0\nTrain &\nCompare Models"),
        (2.0, 2.0, "4.0\nExplain\n(SHAP)"),
        (5.5, 2.0, "5.0\nPresent via\nUI"),
    ]
    for x, y, t in procs:
        _box(ax, x, y, 2.4, 1.6, t, fc=COLORS["tab"], fontsize=7.5)

    # data stores
    stores = [
        (0.3, 7.5, "D1 Dataset Registry"),
        (3.7, 7.5, "D2 Processed Data"),
        (7.1, 7.5, "D3 Model Store"),
    ]
    for x, y, t in stores:
        _box(ax, x, y, 2.5, 0.8, t, fc="#efe8de", fontsize=7)

    _arrow(ax, 1.5, 7.5, 1.5, 6.6)
    _arrow(ax, 2.8, 5.8, 3.5, 5.8)
    _arrow(ax, 5.9, 5.8, 6.6, 5.8)
    _arrow(ax, 7.8, 5.0, 7.8, 4.0)
    _arrow(ax, 7.5, 4.0, 6.7, 3.6)
    _arrow(ax, 4.4, 5.0, 3.2, 3.6)
    _arrow(ax, 4.4, 2.8, 5.5, 2.8)

    ax.text(5, 0.5, "Flows: raw data → clean features → trained models → explanations → user",
            ha="center", fontsize=8, color=COLORS["muted"])
    path = OUT / "fig_dfd_level1.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    return path


def fig_uml_usecase():
    fig, ax = plt.subplots(figsize=(9, 6), facecolor=COLORS["bg"])
    _setup(ax, "Figure: UML Use Case Diagram")

    # actors
    ax.plot(1.0, 5.0, "o", markersize=18, color=COLORS["accent"])
    ax.plot([1.0, 1.0], [4.75, 3.9], color=COLORS["border"], lw=1.5)
    ax.plot([0.7, 1.3], [4.5, 4.5], color=COLORS["border"], lw=1.5)
    ax.plot([1.0, 0.75], [3.9, 3.3], color=COLORS["border"], lw=1.5)
    ax.plot([1.0, 1.25], [3.9, 3.3], color=COLORS["border"], lw=1.5)
    ax.text(1.0, 2.9, "User /\nReviewer", ha="center", fontsize=8)

    ax.plot(1.0, 8.0, "o", markersize=18, color=COLORS["accent2"])
    ax.plot([1.0, 1.0], [7.75, 7.0], color=COLORS["border"], lw=1.5)
    ax.text(1.0, 6.6, "Developer", ha="center", fontsize=8)

    # system boundary
    ax.add_patch(FancyBboxPatch((2.3, 1.2), 7.0, 7.5, boxstyle="round,pad=0.02",
                                facecolor="#fffcf7", edgecolor=COLORS["border"], lw=1.3, linestyle="--"))
    ax.text(5.8, 8.4, "Explainable Breast Cancer Framework", ha="center", fontsize=9, fontweight="bold")

    cases = [
        (3.0, 7.0, "Load / enter\npatient features"),
        (6.2, 7.0, "Predict Benign\n/ Malignant"),
        (3.0, 5.0, "View SHAP\nexplanation"),
        (6.2, 5.0, "Compare model\nleaderboard"),
        (3.0, 3.0, "Register /\nmanage datasets"),
        (6.2, 3.0, "Train / rebuild\nartifacts"),
        (4.6, 1.6, "Review architecture\n& design docs"),
    ]
    for x, y, t in cases:
        # oval via ellipse approx with FancyBbox
        _box(ax, x, y, 2.4, 1.05, t, fc=COLORS["tab"], fontsize=7)

    # associations
    for y in [7.4, 5.4, 3.4]:
        ax.plot([1.3, 3.0], [5.0 if y > 4 else 5.0, y + 0.5], color=COLORS["muted"], lw=0.8)
    ax.plot([1.3, 3.0], [5.0, 7.5], color=COLORS["muted"], lw=0.8)
    ax.plot([1.3, 3.0], [5.0, 5.5], color=COLORS["muted"], lw=0.8)
    ax.plot([1.3, 3.0], [5.0, 3.5], color=COLORS["muted"], lw=0.8)
    ax.plot([1.3, 4.6], [5.0, 2.1], color=COLORS["muted"], lw=0.8)
    ax.plot([1.3, 6.2], [7.7, 7.5], color=COLORS["muted"], lw=0.8)
    ax.plot([1.3, 6.2], [7.5, 3.5], color=COLORS["muted"], lw=0.8)

    path = OUT / "fig_uml_usecase.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    return path


def fig_uml_class():
    fig, ax = plt.subplots(figsize=(9.5, 6.2), facecolor=COLORS["bg"])
    _setup(ax, "Figure: UML Class Diagram (Logical Design)")

    classes = [
        (0.3, 6.5, 2.8, 2.2, "DatasetRegistry\n─────────\n+dataset_id\n+schema_id\n+modality\n─────────\n+load()"),
        (3.5, 6.5, 2.8, 2.2, "DataValidator\n─────────\n+rules\n+report\n─────────\n+validate()\n+summarise()"),
        (6.7, 6.5, 2.8, 2.2, "TabularTrainer\n─────────\n+models\n+metrics\n─────────\n+train()\n+evaluate()"),
        (0.3, 3.2, 2.8, 2.2, "ImageEncoder\n─────────\n+backbone\n─────────\n+encode()\n(later phase)"),
        (3.5, 3.2, 2.8, 2.2, "Explainer\n─────────\n+shap_values\n─────────\n+local()\n+global()"),
        (6.7, 3.2, 2.8, 2.2, "StreamlitApp\n─────────\n+features\n+prediction\n─────────\n+predict()\n+render()"),
        (3.5, 0.5, 2.8, 1.8, "FusionHead\n─────────\n+z_tab + z_img\n─────────\n+forward()\n(later phase)"),
    ]
    for x, y, w, h, t in classes:
        _box(ax, x, y, w, h, t, fc=COLORS["box"], fontsize=7)

    _arrow(ax, 1.7, 6.5, 1.7, 5.4)
    _arrow(ax, 4.9, 6.5, 4.9, 5.4)
    _arrow(ax, 8.1, 6.5, 8.1, 5.4)
    _arrow(ax, 4.9, 3.2, 4.9, 2.3)
    path = OUT / "fig_uml_class.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    return path


def fig_uml_sequence():
    fig, ax = plt.subplots(figsize=(9.5, 5.8), facecolor=COLORS["bg"])
    _setup(ax, "Figure: UML Sequence — Predict & Explain")
    ax.set_ylim(0, 10)
    actors = ["User", "UI", "Scaler", "Model(RF)", "SHAP"]
    xs = [1, 3, 5, 7, 9]
    for x, a in zip(xs, actors):
        ax.text(x, 9.4, a, ha="center", fontsize=8, fontweight="bold")
        ax.plot([x, x], [1.0, 9.0], color=COLORS["muted"], lw=0.9, linestyle="--")

    messages = [
        (1, 3, 8.4, "enter/load features"),
        (3, 5, 7.4, "transform(X)"),
        (5, 7, 6.4, "scaled X"),
        (3, 7, 5.4, "predict_proba(Xs)"),
        (7, 3, 4.4, "label + probability"),
        (3, 9, 3.4, "explain(Xs)"),
        (9, 3, 2.4, "feature contributions"),
        (3, 1, 1.4, "render result + SHAP bars"),
    ]
    for x1, x2, y, label in messages:
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=1.2))
        ax.text((x1 + x2) / 2, y + 0.2, label, ha="center", fontsize=6.5, color=COLORS["border"])

    path = OUT / "fig_uml_sequence.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    return path


def main():
    paths = [
        fig_tech_stack_bars(),
        fig_workflow(),
        fig_architecture(),
        fig_dfd0(),
        fig_dfd1(),
        fig_uml_usecase(),
        fig_uml_class(),
        fig_uml_sequence(),
    ]
    print("Wrote:")
    for p in paths:
        print(" ", p)


if __name__ == "__main__":
    main()
