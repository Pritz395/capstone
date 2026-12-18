"""Export real training settings (epochs, iterations, hyperparameters) from saved models.

Writes artifacts/training/ so the Streamlit app can show them without
unpickling scikit-learn models on the cloud runtime.

    python scripts/export_training_details.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "artifacts" / "training"


def _mlp_details(mlp, n_train: int) -> dict:
    batch = mlp.batch_size if mlp.batch_size != "auto" else min(200, n_train)
    n_params = sum(c.size for c in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
    layers = [mlp.coefs_[0].shape[0], *mlp.hidden_layer_sizes, 1]
    return {
        "layers": layers,
        "activation": mlp.activation,
        "output_activation": "sigmoid" if mlp.out_activation_ == "logistic" else mlp.out_activation_,
        "loss": "binary cross-entropy (log-loss)",
        "optimizer": mlp.solver,
        "learning_rate": mlp.learning_rate_init,
        "l2_alpha": mlp.alpha,
        "batch_size": int(batch),
        "batches_per_epoch": int(-(-n_train // batch)),
        "max_epochs": mlp.max_iter,
        "epochs_run": int(mlp.n_iter_),
        "stop_rule": (
            f"stopped when training loss improved by less than {mlp.tol} "
            f"for {mlp.n_iter_no_change} epochs in a row"
        ),
        "validation_early_stopping": bool(mlp.early_stopping),
        "trainable_params": int(n_params),
        "loss_first": float(mlp.loss_curve_[0]),
        "loss_last": float(mlp.loss_curve_[-1]),
        "loss_curve": [float(x) for x in mlp.loss_curve_],
    }


def _plot_loss(curve: list[float], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(range(1, len(curve) + 1), curve, color="#0d5f5f", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss (log-loss)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def export(dataset: str) -> dict:
    model_dir = ROOT / "models" / "tabular" / dataset
    meta = json.loads((ROOT / "artifacts" / dataset / "run_meta.json").read_text())
    n_train = int(meta["train_size"])

    def load(name):
        return joblib.load(model_dir / f"{name}.joblib")

    mlp = _mlp_details(load("mlp"), n_train)
    rf = load("random_forest")
    lr = load("logistic_regression")
    xgb = load("xgboost")
    lgbm = load("lightgbm")
    cat = load("catboost")

    models = [
        {"model": "Logistic Regression", "family": "Linear", "training": f"lbfgs solver, converged in {int(lr.n_iter_[0])} iterations (max 2000)", "epochs": "—"},
        {"model": "Decision Tree", "family": "Tree", "training": "Single tree, grown until leaves are pure (no depth limit)", "epochs": "—"},
        {"model": "Random Forest", "family": "Bagging ensemble", "training": f"{len(rf.estimators_)} trees, bootstrap samples, deepest tree = {max(e.get_depth() for e in rf.estimators_)} levels", "epochs": "—"},
        {"model": "SVM", "family": "Kernel", "training": "RBF kernel, C=1.0, Platt scaling for probabilities", "epochs": "—"},
        {"model": "KNN", "family": "Instance-based", "training": "k=5 neighbours, Euclidean distance (no training step)", "epochs": "—"},
        {"model": "XGBoost", "family": "Boosting", "training": f"{xgb.get_booster().num_boosted_rounds()} boosting rounds, lr 0.05, max depth 4, subsample 0.9", "epochs": "300 rounds"},
        {"model": "LightGBM", "family": "Boosting", "training": f"{lgbm.booster_.num_trees()} boosting rounds, lr 0.05", "epochs": "300 rounds"},
        {"model": "CatBoost", "family": "Boosting", "training": f"{cat.tree_count_} iterations, lr 0.05, depth 6", "epochs": "300 iterations"},
        {"model": "MLP (neural net)", "family": "Deep learning (tabular)", "training": f"{' → '.join(map(str, mlp['layers']))}, ReLU, Adam lr {mlp['learning_rate']}, batch {mlp['batch_size']}", "epochs": f"{mlp['epochs_run']} epochs (cap {mlp['max_epochs']})"},
    ]

    _plot_loss(mlp["loss_curve"], f"MLP training loss — {dataset.upper()}", OUT / f"mlp_loss_{dataset}.png")
    return {
        "dataset": dataset,
        "n_samples": int(meta["n_samples"]),
        "n_features": int(meta["n_features"]),
        "train_size": n_train,
        "test_size": int(meta["test_size"]),
        "best_model": meta["best_model"],
        "mlp": {k: v for k, v in mlp.items() if k != "loss_curve"},
        "models": models,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    details = {ds: export(ds) for ds in ("wdbc", "wbcd")}
    (OUT / "training_details.json").write_text(json.dumps(details, indent=2))
    for ds, d in details.items():
        print(f"{ds}: MLP {d['mlp']['epochs_run']} epochs, {d['mlp']['trainable_params']} params")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
