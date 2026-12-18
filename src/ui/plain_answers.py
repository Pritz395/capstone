"""Streamlit page: plain-language answers to the questions evaluators actually ask."""

from __future__ import annotations

import pandas as pd
import streamlit as st

STEPS = [
    ("1. Get the data", "Downloaded the Wisconsin Diagnostic dataset (WDBC): 569 patients, 30 numbers each, "
     "plus a label saying benign or malignant (decided by doctors).", "No", "Just collecting data."),
    ("2. Clean the data", "Dropped the ID column, turned labels into 0 (benign) and 1 (malignant). "
     "No missing values in WDBC.", "No", "Plain data handling."),
    ("3. Split train / test", "80% for training (455 patients), 20% kept hidden for testing (114). "
     "Stratified = both parts keep the same benign/malignant mix.", "No", "Standard practice so the test is fair."),
    ("4. Scale the numbers", "Area is in the hundreds, smoothness is around 0.1. Scaling puts every column "
     "on the same range. Learned from training data only.", "No", "Simple maths (subtract mean, divide by spread)."),
    ("5. Train 9 models", "Each model looks at the 455 training patients and learns its own rule for "
     "separating benign from malignant.", "Yes", "This is the machine learning part: the rules are learned "
     "from examples, nobody writes them by hand."),
    ("6. Test the models", "Each model predicts the 114 hidden patients. We compare its answers with the "
     "real labels.", "No", "Scoring only."),
    ("7. Pick one model", "Random Forest and SVM tied at 97.4%. We picked Random Forest because it is easy "
     "to explain with SHAP.", "No", "A human decision."),
    ("8. Explain each prediction", "SHAP shows how much each measurement pushed this patient towards "
     "malignant or benign.", "Partly", "It explains the trained model; it does not learn anything new."),
    ("9. Website", "Streamlit app: enter the 30 numbers, get a prediction and the reasons.", "No", "Just the interface."),
]

QA = [
    ("Is it classification or regression?",
     "**Classification.** The output is one of two classes: benign or malignant. "
     "Regression would predict a number (like tumour size). "
     "Note: *Logistic Regression* is one of our 9 models, but despite the name it is a **classifier**."),
    ("Is it multimodal?",
     "**No, not right now.** Every trained model uses only numbers from a table. "
     "We downloaded an ultrasound image dataset (BUSI, 780 images) but **no image model is trained yet**. "
     "Multimodal (table + images together) is our planned design, not something that runs today."),
    ("What data goes in?",
     "30 numbers per patient. A doctor takes a tiny sample of the lump with a needle (fine-needle aspiration), "
     "it is photographed under a microscope, and software measures the cell nuclei: "
     "radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, "
     "fractal dimension. Each is given as mean, standard error and worst (largest) → 10 × 3 = 30. "
     "**We do not process the microscope images.** The numbers already come in the dataset."),
    ("What is the train/test ratio?",
     "**80 / 20**, stratified, random seed 42. "
     "WDBC: 455 train, 114 test. WBCD: 540 train, 135 test. "
     "The test patients are never seen during training."),
    ("How does it decide benign vs malignant?",
     "The deployed model is a **Random Forest = 300 decision trees**. Each tree is a chain of yes/no "
     "questions learned from training data, for example: *“Is the worst nucleus area above about 875?”* "
     "→ *“Are there many concave points?”* → … → benign or malignant. "
     "All 300 trees vote. The probability is the share of trees voting malignant. "
     "**If 50% or more say malignant, the answer is malignant.** "
     "Example from the demo: 286 of 300 trees said malignant → 95.33%."),
    ("How accurate is it, really?",
     "On the 114 hidden WDBC patients (72 benign, 42 malignant): **111 correct, 3 wrong**. "
     "All 72 benign were correct (no false alarms). 39 of 42 cancers were caught; **3 cancers were missed**. "
     "That is 97.4% accuracy and 92.9% recall. Recall matters most here, because missing a cancer is worse "
     "than a false alarm."),
    ("What epochs did you use?",
     "**Epochs only apply to the neural network (MLP).** It trained for **186 epochs** on WDBC "
     "(255 on WBCD), batch size 200, Adam optimizer, learning rate 0.001. "
     "It stopped on its own when the loss stopped improving. "
     "The deployed Random Forest has **no epochs**; it builds 300 trees in one go. "
     "XGBoost, LightGBM and CatBoost use 300 *rounds* (one new tree per round), not epochs."),
    ("Is there deep learning?",
     "Only a **small neural network** (MLP): 30 inputs → 64 → 32 → 1 output, about 4,100 weights. "
     "**No CNN, no ResNet, no image deep learning yet.**"),
    ("What does SHAP do, in simple words?",
     "The model starts from the average answer (37.5% malignant, the share of cancers in training data). "
     "SHAP splits the gap between that average and this patient's answer across the 30 measurements. "
     "Example: 37.5% → 95.3%. Large worst area, worst concave points and worst perimeter "
     "pushed it up the most."),
    ("Did you use the 2,024 samples for training?",
     "**No, not as one dataset.** 2,024 = WDBC 569 + WBCD 675 + BUSI 780. These have different columns "
     "(30 numbers, 9 scores, images), so they cannot be merged. WDBC and WBCD each trained their own models; "
     "BUSI images are only catalogued."),
    ("Why not just use accuracy?",
     "Because missing a cancer (false negative) is much worse than a false alarm. So we also report recall, "
     "specificity, precision, F1 and ROC-AUC."),
    ("What did you NOT do yet?",
     "No hyperparameter tuning (fixed settings), no k-fold cross-validation (one 80/20 split), "
     "no image model, no fusion of tables and images, no clinical testing. "
     "It is a student prototype, not a medical device."),
]


def render_plain_answers() -> None:
    st.markdown('<div class="week-pill">Start here · plain answers</div>', unsafe_allow_html=True)
    st.markdown("# What we built, in plain words")
    st.markdown(
        '<p class="sub">A program that learns from 455 past patients to tell whether a breast lump is '
        "<strong>benign or malignant</strong> from 30 cell measurements, then shows which measurements "
        "drove the answer. Tested on 114 patients it never saw: 111 correct.</p>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Task", "Classification")
    c2.metric("Train / test", "80 / 20")
    c3.metric("Multimodal?", "Not yet")
    c4.metric("Test result", "111 / 114")

    st.markdown("### Every step we completed — and which ones are actually AI")
    st.dataframe(
        pd.DataFrame(STEPS, columns=["Step", "What we did", "AI?", "Why"]),
        width="stretch",
        hide_index=True,
    )

    st.markdown("### Questions evaluators ask")
    for q, a in QA:
        with st.expander(q):
            st.markdown(a)
