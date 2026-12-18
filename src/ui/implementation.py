"""Streamlit page: end-to-end implementation, model architecture and training settings."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
TRAINING = ARTIFACTS / "training"

PIPELINE = """
digraph G {
  rankdir=TB; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#142033"];
  edge [color="#0d5f5f"];

  subgraph cluster_data {
    label="1. Data layer (registry + provenance)"; fontname="Helvetica"; color="#b7d7d2";
    wdbc [label="WDBC\\n569 rows · 30 features", fillcolor="#d7f1e3"];
    wbcd [label="WBCD\\n675 rows · 9 features", fillcolor="#d7f1e3"];
    busi [label="BUSI\\n780 ultrasound images", fillcolor="#f1ebe3"];
  }

  split [label="2. Stratified 80/20 split (seed 42)\\nWDBC: 455 train / 114 test", fillcolor="#fffcf7"];
  scale [label="3. StandardScaler\\nfit on train only (no leakage)", fillcolor="#fffcf7"];
  zoo [label="4. Train 9 models on the same split\\nLR · DT · RF · SVM · KNN\\nXGBoost · LightGBM · CatBoost · MLP", fillcolor="#e4f2f0"];
  eval [label="5. Evaluate on held-out 114\\nAccuracy · Precision · Recall\\nSpecificity · F1 · ROC-AUC", fillcolor="#fffcf7"];
  pick [label="6. Select deployed model\\nRandom Forest (97.4%)", fillcolor="#ffd8bc"];
  shap [label="7. Explain\\nSHAP TreeExplainer (per prediction)", fillcolor="#e4f2f0"];
  ui [label="8. Streamlit UI\\nPredict + Why this prediction?", fillcolor="#ffd8bc"];
  cnn [label="Image branch (designed)\\nCNN + Grad-CAM — not trained", fillcolor="#f1ebe3", style="rounded,dashed,filled"];

  wdbc -> split; wbcd -> split [label=" separate run", fontsize=9];
  split -> scale -> zoo -> eval -> pick -> shap -> ui;
  busi -> cnn [style=dashed];
}
"""


def _load_details() -> dict | None:
    path = TRAINING / "training_details.json"
    return json.loads(path.read_text()) if path.exists() else None


def render_implementation() -> None:
    st.markdown(
        '<div class="week-pill">Implementation · what was actually built and how it was trained</div>',
        unsafe_allow_html=True,
    )
    st.markdown("# Implementation & Training Details")
    st.markdown(
        '<p class="sub">End-to-end pipeline from raw data to the explained prediction, '
        "with the real training settings read from the saved models.</p>",
        unsafe_allow_html=True,
    )

    details = _load_details()
    if details is None:
        st.warning("Run `python scripts/export_training_details.py` to generate training details.")
        return

    tabs = st.tabs(["1 Pipeline", "2 Models & epochs", "3 Neural network", "4 Results", "5 Scope"])

    with tabs[0]:
        st.subheader("End-to-end pipeline")
        st.graphviz_chart(PIPELINE, width="stretch")
        st.markdown(
            """
            - **Each dataset is trained separately.** WDBC (30 features) and WBCD (9 features)
              measure different things, so their columns are never merged.
            - **Same split for every model.** All 9 models see the same 455 training rows and are
              scored on the same 114 unseen rows, so the comparison is fair.
            - **Scaler fitted on training data only.** Test rows never influence preprocessing.
            - **Deployed model = Random Forest.** RF and SVM tied at 97.4%; RF was chosen because
              SHAP explains tree models exactly and quickly.
            """
        )

    with tabs[1]:
        ds = st.radio("Dataset", ["wdbc", "wbcd"], horizontal=True, format_func=str.upper, key="impl_ds")
        d = details[ds]
        st.subheader(f"Training configuration — {ds.upper()}")
        st.caption(
            f"{d['n_samples']} samples · {d['n_features']} features · "
            f"{d['train_size']} train / {d['test_size']} test"
        )
        st.dataframe(
            pd.DataFrame(d["models"]).rename(
                columns={"model": "Model", "family": "Family", "training": "Configuration", "epochs": "Epochs / rounds"}
            ),
            width="stretch",
            hide_index=True,
        )
        st.info(
            "**Epochs only apply to the MLP.** Classical models (LR, DT, RF, SVM, KNN) fit in one pass "
            "with no epochs. Boosting models use rounds (each round adds one tree). "
            "Iterative training with epochs, a loss function and an optimizer is the neural network."
        )

    with tabs[2]:
        ds = st.radio("Dataset", ["wdbc", "wbcd"], horizontal=True, format_func=str.upper, key="impl_ds_mlp")
        m = details[ds]["mlp"]
        st.subheader(f"MLP architecture — {ds.upper()}")
        layers = m["layers"]
        st.markdown(
            f"**Input {layers[0]}** → **Dense {layers[1]} (ReLU)** → **Dense {layers[2]} (ReLU)** "
            f"→ **Output 1 ({m['output_activation']})**"
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Epochs run", m["epochs_run"])
        c2.metric("Batch size", m["batch_size"])
        c3.metric("Learning rate", m["learning_rate"])
        c4.metric("Parameters", f"{m['trainable_params']:,}")
        st.dataframe(
            pd.DataFrame(
                [
                    ("Optimizer", m["optimizer"].capitalize()),
                    ("Loss function", m["loss"]),
                    ("Hidden activation", m["activation"].upper()),
                    ("Output activation", m["output_activation"]),
                    ("L2 regularisation (alpha)", m["l2_alpha"]),
                    ("Batches per epoch", m["batches_per_epoch"]),
                    ("Epoch cap", m["max_epochs"]),
                    ("Stopping rule", m["stop_rule"]),
                    ("Loss: first → last epoch", f"{m['loss_first']:.4f} → {m['loss_last']:.4f}"),
                ],
                columns=["Setting", "Value"],
            ).astype(str),
            width="stretch",
            hide_index=True,
        )
        img = TRAINING / f"mlp_loss_{ds}.png"
        if img.exists():
            st.image(str(img), caption="Training loss per epoch", width="stretch")

    with tabs[3]:
        st.subheader("Held-out results (WDBC)")
        lb = ARTIFACTS / "wdbc" / "leaderboard.csv"
        if lb.exists():
            df = pd.read_csv(lb)
            for col in df.columns[1:]:
                df[col] = df[col].map(lambda x: f"{x:.4f}")
            st.dataframe(df, width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        for col, name, cap in [
            (c1, "confusion_matrices.png", "Confusion matrices"),
            (c2, "roc_curves.png", "ROC curves"),
        ]:
            path = ARTIFACTS / "wdbc" / name
            if path.exists():
                col.image(str(path), caption=cap, width="stretch")

    with tabs[4]:
        st.subheader("What is built vs. planned")
        st.dataframe(
            pd.DataFrame(
                [
                    ("Tabular pipeline (WDBC + WBCD)", "Built", "9 models each, held-out evaluation"),
                    ("SHAP explanations", "Built", "Per-prediction + global importance"),
                    ("Live web demo", "Built", "Streamlit, deployed"),
                    ("2,024-sample corpus", "Built", "Provenance layer; not one training table"),
                    ("Hyperparameter tuning / k-fold CV", "Not yet", "Single fixed split, default-ish settings"),
                    ("BUSI image CNN + Grad-CAM", "Designed", "Image branch skeleton only"),
                    ("Multimodal fusion", "Designed", "Architecture documented"),
                ],
                columns=["Component", "Status", "Notes"],
            ),
            width="stretch",
            hide_index=True,
        )
