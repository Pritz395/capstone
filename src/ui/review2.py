"""Streamlit pages for Capstone Review 02 — Analysis & Design."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "artifacts" / "design"
REPORT = ROOT / "docs" / "reports" / "Capstone_Project_Report_Analysis_and_Design.docx"


def _img(name: str, caption: str):
    path = DESIGN / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Missing figure `{name}`. Run: `python scripts/generate_design_figures.py`")


def render_review2() -> None:
    st.markdown(
        '<div class="week-pill">Review 02 · Analysis &amp; Design checkpoint</div>',
        unsafe_allow_html=True,
    )
    st.markdown("# Project Report — Analysis & Design")
    st.markdown(
        '<p class="sub">This view mirrors the Word report for Capstone Review 02: '
        "problem → literature → objectives → existing/proposed systems → "
        "<strong>architecture / DFD / UML</strong> → <strong>tools &amp; algorithms</strong>.</p>",
        unsafe_allow_html=True,
    )

    if REPORT.exists():
        st.success(f"Word report ready: `{REPORT.relative_to(ROOT)}`")
    else:
        st.info("Generate the Word file with: `python scripts/build_project_report.py`")

    tabs = st.tabs(
        [
            "1 Abstract",
            "2 Intro",
            "3 Literature",
            "4 Problem & Objectives",
            "5 Existing",
            "6 Proposed",
            "7 Architecture / DFD / UML",
            "8 Tools & Algorithms",
        ]
    )

    with tabs[0]:
        st.subheader("Abstract")
        st.write(
            "This project proposes an **Explainable AI framework** for early breast cancer "
            "detection and classification using ML and DL. Review 02 documents the problem "
            "analysis, literature, requirements, system architecture, DFDs, UML and the "
            "identified tools / algorithms. Image CNN and multimodal fusion are **designed** "
            "for later implementation phases."
        )

    with tabs[1]:
        st.subheader("Introduction")
        st.write(
            "Breast cancer classification benefits from computational support, but black-box models "
            "reduce trust. Our title is justified as a **framework** (data → models → XAI → UI), "
            "not a single opaque score. Academic prototype only — not a clinical device."
        )
        st.markdown(
            """
            **Available systems / need**
            - Tabular Wisconsin ML systems exist but often stop at accuracy.
            - Image CNNs exist but are usually separate from clinical tabular pipelines.
            - Need: one explainable Benign/Malignant framework that can grow to images.
            """
        )

    with tabs[2]:
        st.subheader("Literature Review")
        lit = pd.DataFrame(
            [
                {
                    "Author": "Khater et al. 2023",
                    "Dataset": "WBC+WDBC",
                    "Method": "ML+ANN+SHAP",
                    "Result": "~98.6% ANN",
                    "Gap": "Tabular only",
                },
                {
                    "Author": "Shaon et al. 2024",
                    "Dataset": "Tabular amalgam",
                    "Method": "LASSO/SHAP+meta",
                    "Result": "~99.82%",
                    "Gap": "No CNN",
                },
                {
                    "Author": "Alom et al. 2025",
                    "Dataset": "BreakHis+BUSI",
                    "Method": "DenseNet+Grad-CAM",
                    "Result": "~94% / ~90%",
                    "Gap": "No tabular fusion",
                },
                {
                    "Author": "Zou & Miao 2025",
                    "Dataset": "Ultrasound",
                    "Method": "Hybrid CNN+Grad-CAM++",
                    "Result": "~97%",
                    "Gap": "Image only",
                },
                {
                    "Author": "Ridha et al. 2025",
                    "Dataset": "Thermal DMR",
                    "Method": "U-Net+EfficientNet+LIME",
                    "Result": "~91.7% val",
                    "Gap": "Different modality",
                },
            ]
        )
        st.dataframe(lit, width="stretch", hide_index=True)
        st.caption(
            "Synthesis: strong accuracy exists; interpretability and multimodal unification remain gaps."
        )

    with tabs[3]:
        st.subheader("Problem Identification & Objectives")
        st.markdown("**Problem:** Early Benign/Malignant classification with interpretable AI across heterogeneous datasets.")
        st.markdown(
            """
            **Objectives**
            1. Review ML/DL/XAI literature and identify gaps  
            2. Analyse requirements for an explainable classifier  
            3. Design a Benign/Malignant framework (tabular first, images later)  
            4. Identify algorithms, XAI methods and tools  
            5. Produce workflow, architecture, DFD and UML artefacts  
            6. Specify CNN + fusion path for later phases  
            """
        )

    with tabs[4]:
        st.subheader("Existing System & Drawbacks")
        st.write(
            "Existing systems: Wisconsin tabular ML; image CNNs with Grad-CAM; XAI surveys. "
            "Often modality-siloed, accuracy-centric, weak UI packaging."
        )
        st.markdown(
            """
            **Drawbacks**
            - Black-box predictions  
            - Tabular vs image pipelines rarely unified  
            - Invalid dataset merging risk  
            - Explanations not always user-facing  
            """
        )

    with tabs[5]:
        st.subheader("Proposed System")
        st.write(
            "Explainable multimodal framework: registry → modality branches → (future fusion) → "
            "Benign/Malignant + XAI + UI. Tabular branch designed first; image/fusion designed next."
        )
        _img("fig_workflow.png", "Figure: System workflow")

    with tabs[6]:
        st.subheader("Design Strategy — Architecture / DFD / UML")
        st.caption("These diagrams are the Review 02 design deliverables (also embedded in the Word report).")
        c1, c2 = st.columns(2)
        with c1:
            _img("fig_architecture.png", "System architecture")
            _img("fig_dfd_level0.png", "DFD Level 0")
            _img("fig_uml_usecase.png", "UML use case")
        with c2:
            _img("fig_dfd_level1.png", "DFD Level 1")
            _img("fig_uml_class.png", "UML class (logical)")
            _img("fig_uml_sequence.png", "UML sequence (predict & explain)")

    with tabs[7]:
        st.subheader("Tools / Technology / Algorithms (5 marks focus)")
        st.write(
            "Bar chart = relative emphasis of each technology in the **design**. "
            "Solid boxes are in use now; dashed boxes are planned for the image branch."
        )
        _img("fig_tech_stack_bars.png", "Technology stack selection")

        st.markdown("#### Selected stack")
        tools = pd.DataFrame(
            [
                {"Category": "Language", "Choice": "Python 3.10+", "Why": "ML ecosystem + rapid UI"},
                {"Category": "ML framework", "Choice": "scikit-learn", "Why": "Models, metrics, scaling"},
                {"Category": "Boosting", "Choice": "XGBoost / LightGBM / CatBoost", "Why": "Strong tabular learners"},
                {"Category": "Tabular DL", "Choice": "MLP (64→32, ReLU)", "Why": "Neural comparator"},
                {"Category": "XAI", "Choice": "SHAP (+ LIME)", "Why": "Explain predictions"},
                {"Category": "UI", "Choice": "Streamlit", "Why": "Demonstration interface"},
                {"Category": "Data layer", "Choice": "pandas + YAML registry", "Why": "Schema isolation"},
                {"Category": "Image DL (later)", "Choice": "CNN / ResNet / EfficientNet", "Why": "BUSI branch"},
                {"Category": "Image XAI (later)", "Choice": "Grad-CAM", "Why": "Region explanations"},
            ]
        )
        st.dataframe(tools, width="stretch", hide_index=True)

        st.markdown("#### Algorithms identified")
        algos = pd.DataFrame(
            [
                {"Algorithm": "Logistic Regression", "Role": "Linear baseline"},
                {"Algorithm": "Decision Tree", "Role": "Interpretable baseline"},
                {"Algorithm": "Random Forest", "Role": "Primary tabular candidate"},
                {"Algorithm": "SVM", "Role": "Kernel comparator"},
                {"Algorithm": "KNN", "Role": "Instance-based comparator"},
                {"Algorithm": "XGBoost / LightGBM / CatBoost", "Role": "Boosting family"},
                {"Algorithm": "MLP", "Role": "Tabular deep learning"},
            ]
        )
        st.dataframe(algos, width="stretch", hide_index=True)
