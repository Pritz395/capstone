"""Generate design figures for the Review 02 deck, Word report and Streamlit UI.

Solid boxes = built and running. Dashed boxes = designed, not built yet.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle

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
    "store": "#efe8de",
    "planned": "#f6f1ea",
}


def _setup(ax, title: str, xlim=10, ylim=10):
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, ylim)
    ax.axis("off")
    ax.set_facecolor(COLORS["bg"])
    ax.set_title(title, fontsize=13, fontweight="bold", color=COLORS["border"], pad=10)


def _box(ax, x, y, w, h, text, fc=None, fontsize=8, planned=False, bold_first=False):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.2,
        edgecolor=COLORS["muted"] if planned else COLORS["border"],
        facecolor=COLORS["planned"] if planned else (fc or COLORS["box"]),
        linestyle=(0, (4, 3)) if planned else "solid",
    )
    ax.add_patch(patch)
    color = COLORS["muted"] if planned else COLORS["border"]
    if bold_first and "\n" in text:
        head, rest = text.split("\n", 1)
        ax.text(x + w / 2, y + h / 2 + 0.03 * h * (rest.count("\n") + 1) * 3, head, ha="center", va="bottom",
                fontsize=fontsize, color=color, fontweight="bold")
        ax.text(x + w / 2, y + h / 2 + 0.02 * h, rest, ha="center", va="top", fontsize=fontsize - 0.5, color=color)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=color)


def _arrow(ax, x1, y1, x2, y2, label=None, planned=False, lx=0.0, ly=0.12, fontsize=6.5):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->",
            color=COLORS["muted"] if planned else COLORS["accent"],
            lw=1.3,
            linestyle=(0, (4, 3)) if planned else "solid",
        ),
    )
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", va="bottom",
                fontsize=fontsize, color=COLORS["muted"])


def _legend(ax, x, y):
    _box(ax, x, y, 0.5, 0.28, "", fc=COLORS["tab"])
    ax.text(x + 0.62, y + 0.14, "built", va="center", fontsize=7, color=COLORS["border"])
    _box(ax, x + 1.35, y, 0.5, 0.28, "", planned=True)
    ax.text(x + 1.97, y + 0.14, "planned", va="center", fontsize=7, color=COLORS["muted"])


def _save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    return path


def fig_tech_stack():
    """Layered stack: which tool does which job. No made-up scores."""
    fig, ax = plt.subplots(figsize=(10, 5.6), facecolor=COLORS["bg"])
    _setup(ax, "Figure: Technology Stack by Layer", xlim=10, ylim=7)
    layers = [
        ("Interface & hosting", [("Streamlit", False), ("Streamlit Community Cloud", False)]),
        ("Explainability", [("SHAP", False), ("LIME", False), ("Grad-CAM", True)]),
        ("Models", [("scikit-learn", False), ("XGBoost", False), ("LightGBM", False), ("CatBoost", False),
                    ("PyTorch CNN", True)]),
        ("Data", [("pandas", False), ("NumPy", False), ("PyYAML registry", False), ("Hugging Face (BUSI)", False)]),
        ("Foundation", [("Python 3.12", False), ("Matplotlib / Seaborn", False), ("Git / GitHub", False)]),
    ]
    row_h, gap, top = 0.95, 0.22, 6.2
    for i, (name, chips) in enumerate(layers):
        y = top - (i + 1) * row_h - i * gap
        ax.add_patch(Rectangle((0.2, y), 9.6, row_h, facecolor=COLORS["box"],
                               edgecolor=COLORS["border"], lw=1.0))
        ax.text(0.4, y + row_h / 2, name, va="center", fontsize=9, fontweight="bold", color=COLORS["accent"])
        cx = 2.55
        for label, planned in chips:
            w = 0.095 * len(label) + 0.4
            _box(ax, cx, y + 0.2, w, row_h - 0.4, label, fc=COLORS["tab"], fontsize=7.5, planned=planned)
            cx += w + 0.18
    _legend(ax, 7.3, 0.15)
    return _save(fig, "fig_tech_stack_bars.png")


def fig_workflow():
    fig, ax = plt.subplots(figsize=(11, 3.9), facecolor=COLORS["bg"])
    _setup(ax, "Figure: System Workflow (as implemented)", xlim=12.4, ylim=4)
    steps = [
        "1. Load data\nWDBC: 569 rows\n30 features",
        "2. Split\n80% train (455)\n20% test (114)",
        "3. Scale\nStandardScaler\n(fit on train only)",
        "4. Train\n9 models on the\nsame 455 rows",
        "5. Evaluate\non 114 unseen rows\nbest: RF 97.4%",
        "6. Explain + show\nSHAP reasons\nin Streamlit app",
    ]
    w, gap = 1.78, 0.28
    for i, t in enumerate(steps):
        x = 0.2 + i * (w + gap)
        _box(ax, x, 1.15, w, 1.75, t, fc=COLORS["tab"], fontsize=7.5)
        if i:
            _arrow(ax, x - gap, 2.02, x, 2.02)
    ax.text(6.2, 0.45, "Same steps run separately for WBCD (675 rows, 9 features).  "
            "Image branch (BUSI CNN) and fusion: designed, not built yet.",
            ha="center", fontsize=8, color=COLORS["muted"])
    return _save(fig, "fig_workflow.png")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(9.5, 7.4), facecolor=COLORS["bg"])
    _setup(ax, "Figure: System Architecture")

    _box(ax, 0.4, 8.6, 4.2, 0.85, "Input: 30 cell measurements\n(typed or sample loaded)", fc=COLORS["xai"])
    _box(ax, 5.4, 8.6, 4.2, 0.85, "Input: ultrasound image", planned=True)

    _box(ax, 0.4, 6.0, 4.2, 2.0,
         "TABULAR BRANCH\nWDBC and WBCD, trained separately\n9 models compared on each\n"
         "Deployed: Random Forest (300 trees)", fc=COLORS["tab"])
    _box(ax, 5.4, 6.0, 4.2, 2.0,
         "IMAGE BRANCH\nBUSI ultrasound (780 images)\nCNN (ResNet / EfficientNet)", planned=True)
    _arrow(ax, 2.5, 8.6, 2.5, 8.0)
    _arrow(ax, 7.5, 8.6, 7.5, 8.0, planned=True)

    _box(ax, 5.4, 4.4, 4.2, 1.0, "FUSION\ncombine both when both inputs exist", planned=True)
    _arrow(ax, 7.5, 6.0, 7.5, 5.4, planned=True)

    _box(ax, 2.2, 2.95, 5.6, 0.95, "Output: Benign / Malignant + probability\n(malignant if probability ≥ 50%)",
         fc=COLORS["xai"])
    _arrow(ax, 2.5, 6.0, 3.6, 3.9)
    _arrow(ax, 7.0, 4.4, 6.4, 3.9, planned=True)

    _box(ax, 0.4, 1.2, 4.2, 1.1, "SHAP\nwhich measurements pushed\ntowards malignant / benign", fc=COLORS["tab"])
    _box(ax, 5.4, 1.2, 4.2, 1.1, "Grad-CAM\nwhich image region mattered", planned=True)
    _arrow(ax, 3.6, 2.95, 2.5, 2.3)
    _arrow(ax, 6.4, 2.95, 7.5, 2.3, planned=True)

    _box(ax, 0.4, 0.2, 9.2, 0.65,
         "Data layer: registry of 3 datasets (2,024 samples). Each keeps its own columns — never merged.",
         fc=COLORS["store"], fontsize=7.5)
    _legend(ax, 6.9, 9.6)
    return _save(fig, "fig_architecture.png")


def fig_dfd0():
    fig, ax = plt.subplots(figsize=(9, 5.8), facecolor=COLORS["bg"])
    _setup(ax, "Figure: DFD Level 0 — Context Diagram")

    def entity(x, y, t, w=2.1):
        ax.add_patch(Rectangle((x, y), w, 1.3, facecolor="#ebe3d8", edgecolor=COLORS["border"], lw=1.2))
        ax.text(x + w / 2, y + 0.65, t, ha="center", va="center", fontsize=8)

    entity(0.1, 4.35, "User\n(clinician /\nreviewer)", w=1.7)
    entity(7.7, 7.2, "Public datasets\nWDBC, WBCD,\nBUSI")
    entity(7.7, 1.5, "Developer")

    ax.add_patch(Ellipse((5, 5), 3.3, 2.5, facecolor=COLORS["tab"], edgecolor=COLORS["border"], lw=1.5))
    ax.text(5, 5, "0\nBreast cancer\nclassification\nsystem", ha="center", va="center", fontsize=8.5)

    _arrow(ax, 1.8, 5.35, 3.4, 5.35, "30 measurements", ly=0.1)
    _arrow(ax, 3.4, 4.65, 1.8, 4.65, "prediction +\nSHAP reasons", ly=-0.62)
    _arrow(ax, 7.7, 7.6, 6.2, 6.0, "labelled samples", lx=-0.95, ly=0.05)
    _arrow(ax, 7.7, 2.4, 6.2, 4.0, "train / retrain", lx=0.85, ly=-0.1)
    _arrow(ax, 5.8, 3.85, 7.7, 1.9, "metrics +\nsaved models", lx=-0.75, ly=-0.75)
    return _save(fig, "fig_dfd_level0.png")


def fig_dfd1():
    fig, ax = plt.subplots(figsize=(10.5, 6.8), facecolor=COLORS["bg"])
    _setup(ax, "Figure: DFD Level 1 — Major Processes", xlim=10.5, ylim=10)

    def entity(x, y, t):
        ax.add_patch(Rectangle((x, y), 1.7, 1.2, facecolor="#ebe3d8", edgecolor=COLORS["border"], lw=1.2))
        ax.text(x + 0.85, y + 0.6, t, ha="center", va="center", fontsize=7.5)

    def store(x, y, t):
        ax.plot([x, x + 2.3], [y + 0.7, y + 0.7], color=COLORS["border"], lw=1.2)
        ax.plot([x, x + 2.3], [y, y], color=COLORS["border"], lw=1.2)
        ax.plot([x, x], [y, y + 0.7], color=COLORS["border"], lw=1.2)
        ax.add_patch(Rectangle((x, y), 2.3, 0.7, facecolor=COLORS["store"], edgecolor="none", zorder=0))
        ax.text(x + 0.12, y + 0.35, t, va="center", fontsize=7)

    entity(0.1, 7.3, "Public\ndatasets")
    entity(0.1, 1.6, "User")

    _box(ax, 2.4, 7.2, 2.2, 1.4, "1.0\nLoad &\nvalidate data", fc=COLORS["tab"], fontsize=7.5)
    _box(ax, 5.2, 7.2, 2.2, 1.4, "2.0\nSplit 80/20 &\nscale", fc=COLORS["tab"], fontsize=7.5)
    _box(ax, 8.0, 7.2, 2.3, 1.4, "3.0\nTrain 9 models\n& evaluate", fc=COLORS["tab"], fontsize=7.5)
    _box(ax, 3.4, 1.5, 2.3, 1.4, "4.0\nPredict\n(Random Forest)", fc=COLORS["tab"], fontsize=7.5)
    _box(ax, 7.0, 1.5, 2.3, 1.4, "5.0\nExplain\n(SHAP)", fc=COLORS["tab"], fontsize=7.5)

    store(2.35, 4.9, "D1  Dataset registry")
    store(5.15, 4.9, "D2  Train / test split")
    store(8.0, 4.9, "D3  Saved model + scaler")

    _arrow(ax, 1.8, 7.9, 2.4, 7.9, "raw rows", ly=0.08)
    _arrow(ax, 4.6, 7.9, 5.2, 7.9, "clean rows", ly=0.08)
    _arrow(ax, 7.4, 7.9, 8.0, 7.9)
    _arrow(ax, 3.5, 7.2, 3.5, 5.6, "catalogue", lx=0.45, ly=0)
    _arrow(ax, 6.3, 7.2, 6.3, 5.6, "455 / 114", lx=0.48, ly=0)
    _arrow(ax, 9.15, 7.2, 9.15, 5.6, "best model", lx=0.55, ly=0)
    _arrow(ax, 8.6, 4.9, 5.4, 2.9, "load model", lx=-0.2, ly=0.15)
    _arrow(ax, 9.3, 4.9, 8.6, 2.9, "model", lx=0.45, ly=0)
    _arrow(ax, 1.8, 2.5, 3.4, 2.5, "30 measurements", ly=0.08)
    _arrow(ax, 5.7, 2.2, 7.0, 2.2, "probability", ly=0.08)
    ax.annotate("", xy=(1.0, 1.6), xytext=(8.15, 1.5),
                arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=1.3,
                                connectionstyle="arc,angleA=-90,angleB=-90,armA=25,armB=25,rad=0"))
    ax.text(4.6, 0.55, "result + top reasons", ha="center", fontsize=6.5, color=COLORS["muted"])
    return _save(fig, "fig_dfd_level1.png")


def fig_uml_usecase():
    fig, ax = plt.subplots(figsize=(10, 6.2), facecolor=COLORS["bg"])
    _setup(ax, "Figure: UML Use Case Diagram", xlim=12, ylim=9)

    def actor(x, y, label, color):
        ax.add_patch(plt.Circle((x, y + 1.15), 0.22, color=color))
        ax.plot([x, x], [y + 0.93, y + 0.35], color=COLORS["border"], lw=1.5)
        ax.plot([x - 0.3, x + 0.3], [y + 0.75, y + 0.75], color=COLORS["border"], lw=1.5)
        ax.plot([x, x - 0.25], [y + 0.35, y - 0.1], color=COLORS["border"], lw=1.5)
        ax.plot([x, x + 0.25], [y + 0.35, y - 0.1], color=COLORS["border"], lw=1.5)
        ax.text(x, y - 0.45, label, ha="center", va="top", fontsize=8)

    actor(0.8, 3.8, "User /\nReviewer", COLORS["accent"])
    actor(11.2, 3.8, "Developer", COLORS["accent2"])

    ax.add_patch(FancyBboxPatch((2.0, 0.4), 8.0, 7.7, boxstyle="round,pad=0.02",
                                facecolor=COLORS["box"], edgecolor=COLORS["border"], lw=1.2, linestyle="--"))
    ax.text(6.0, 7.75, "Breast Cancer Classification System", ha="center", fontsize=9, fontweight="bold")

    user_cases = [
        (4.2, 6.8, "Enter or load\npatient measurements"),
        (4.2, 5.4, "Get Benign /\nMalignant prediction"),
        (4.2, 4.0, "View SHAP reasons"),
        (4.2, 2.6, "View model comparison"),
        (4.2, 1.2, "Read design &\nimplementation pages"),
    ]
    dev_cases = [
        (7.8, 5.4, "Fetch datasets &\nbuild corpus"),
        (7.8, 4.0, "Train & evaluate\nmodels"),
        (7.8, 2.6, "Deploy web app"),
    ]
    for x, y, t in user_cases + dev_cases:
        ax.add_patch(Ellipse((x, y), 3.0, 1.05, facecolor=COLORS["tab"], edgecolor=COLORS["border"], lw=1.1))
        ax.text(x, y, t, ha="center", va="center", fontsize=7.2)
    for x, y, _ in user_cases:
        ax.plot([1.15, x - 1.5], [4.6, y], color=COLORS["muted"], lw=0.8)
    for x, y, _ in dev_cases:
        ax.plot([10.85, x + 1.5], [4.6, y], color=COLORS["muted"], lw=0.8)
    ax.annotate("", xy=(4.2, 4.53), xytext=(4.2, 4.87),
                arrowprops=dict(arrowstyle="->", color=COLORS["muted"], lw=0.9, linestyle="--"))
    ax.text(4.35, 4.66, "«include»", fontsize=6, color=COLORS["muted"], va="center")
    return _save(fig, "fig_uml_usecase.png")


def fig_uml_class():
    fig, ax = plt.subplots(figsize=(10.5, 6.6), facecolor=COLORS["bg"])
    _setup(ax, "Figure: UML Class Diagram", xlim=10.5, ylim=10)

    def cls(x, y, w, h, name, attrs, methods, planned=False):
        edge = COLORS["muted"] if planned else COLORS["border"]
        ls = (0, (4, 3)) if planned else "solid"
        ax.add_patch(Rectangle((x, y), w, h, facecolor=COLORS["planned"] if planned else COLORS["box"],
                               edgecolor=edge, lw=1.2, linestyle=ls))
        head_h = 0.45
        ax.add_patch(Rectangle((x, y + h - head_h), w, head_h,
                               facecolor=COLORS["planned"] if planned else COLORS["tab"],
                               edgecolor=edge, lw=1.2, linestyle=ls))
        ax.text(x + w / 2, y + h - head_h / 2, name, ha="center", va="center", fontsize=7.8, fontweight="bold",
                color=edge)
        n_a = max(len(attrs), 1)
        attr_h = (h - head_h) * n_a / (n_a + len(methods))
        ax.plot([x, x + w], [y + h - head_h - attr_h] * 2, color=edge, lw=1.0, linestyle=ls)
        ax.text(x + 0.1, y + h - head_h - 0.08, "\n".join(attrs), va="top", fontsize=6.6, color=edge)
        ax.text(x + 0.1, y + h - head_h - attr_h - 0.08, "\n".join(methods), va="top", fontsize=6.6, color=edge)

    w = 2.8
    xs = [0.2, 3.85, 7.5]
    cls(xs[0], 7.0, w, 2.3, "DatasetSpec", ["dataset_id", "schema_id", "modality", "path"], ["—"])
    cls(xs[1], 7.0, w, 2.3, "DatasetRegistry", ["config (datasets.yaml)"],
        ["load_enabled()", "build_corpus_manifest()", "corpus_summary()"])
    cls(xs[2], 7.0, w, 2.3, "LoadedDataset", ["manifest", "features (X)", "labels (y)"], ["—"])
    cls(xs[0], 3.7, w, 2.4, "TabularSplit", ["X_train, X_test", "y_train, y_test", "scaler"],
        ["prepare_tabular_splits()"])
    cls(xs[1], 3.7, w, 2.4, "TabularTrainer", ["9 models", "metrics"],
        ["build_tabular_models()", "train_tabular_dataset()", "evaluate()"])
    cls(xs[2], 3.7, w, 2.4, "StreamlitApp", ["model, scaler", "feature_cols"],
        ["load_runtime()", "predict()", "render()"])
    cls(xs[2], 0.4, w, 2.3, "Explainer", ["TreeExplainer"], ["shap_contributions()"])
    cls(xs[0], 0.4, w, 2.3, "ImageEncoder", ["backbone (CNN)"], ["encode()", "predict_proba()"], planned=True)
    cls(xs[1], 0.4, w, 2.3, "FusionHead", ["tabular + image vectors"], ["predict()"], planned=True)

    _arrow(ax, 3.85, 8.15, 3.0, 8.15, "uses", ly=0.05)
    _arrow(ax, 6.65, 8.15, 7.5, 8.15, "creates", ly=0.05)
    _arrow(ax, 8.4, 7.0, 6.0, 6.1, "X, y", lx=1.0, ly=-0.38)
    _arrow(ax, 3.85, 4.9, 3.0, 4.9, "uses", ly=0.05)
    _arrow(ax, 6.65, 4.9, 7.5, 4.9, "model", ly=0.05)
    _arrow(ax, 8.9, 3.7, 8.9, 2.7, "calls", lx=0.35, ly=0)
    _arrow(ax, 3.0, 1.55, 3.85, 1.55, planned=True)
    _legend(ax, 0.2, 9.55)
    return _save(fig, "fig_uml_class.png")


def fig_uml_sequence():
    fig, ax = plt.subplots(figsize=(10, 6.0), facecolor=COLORS["bg"])
    _setup(ax, "Figure: UML Sequence — Predict & Explain")
    actors = ["User", "Streamlit UI", "Scaler", "Random Forest", "SHAP"]
    xs = [1, 3, 5, 7, 9]
    for x, a in zip(xs, actors):
        _box(ax, x - 0.8, 9.05, 1.6, 0.6, a, fc=COLORS["tab"], fontsize=7.5)
        ax.plot([x, x], [0.6, 9.05], color=COLORS["muted"], lw=0.9, linestyle="--")

    messages = [
        (1, 3, 8.3, "enter / load 30 measurements", False),
        (3, 5, 7.4, "transform(X)", False),
        (5, 3, 6.6, "scaled X", True),
        (3, 7, 5.7, "predict_proba(scaled X)", False),
        (7, 3, 4.9, "P(malignant), e.g. 0.95", True),
        (3, 9, 4.0, "shap_values(scaled X)", False),
        (9, 3, 3.2, "contribution per measurement", True),
        (3, 1, 1.4, "label + probability + top 8 reasons", True),
    ]
    for x1, x2, y, label, reply in messages:
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="->", color=COLORS["accent"], lw=1.2,
                                    linestyle=(0, (4, 3)) if reply else "solid"))
        ax.text((x1 + x2) / 2, y + 0.15, label, ha="center", fontsize=6.8, color=COLORS["border"])
    ax.text(3.15, 2.3, "UI: malignant if P ≥ 0.5", fontsize=6.8, color=COLORS["accent2"], style="italic")
    return _save(fig, "fig_uml_sequence.png")


def main():
    paths = [
        fig_tech_stack(),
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
