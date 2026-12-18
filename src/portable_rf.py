"""NumPy copy of the deployed Random Forest.

Streamlit Cloud's Python 3.14 runtime cannot unpickle scikit-learn Tree
objects (Tree.__cinit__ TypeError). This bundle is the same forest, stored
as arrays, so prediction still runs when joblib fails.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class PortableScaler:
    def __init__(self, mean: np.ndarray, scale: np.ndarray):
        self.mean_ = np.asarray(mean, dtype=np.float64)
        self.scale_ = np.asarray(scale, dtype=np.float64)

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64)
        return (arr - self.mean_) / self.scale_


class PortableRandomForest:
    def __init__(self, bundle: dict):
        self.feature = np.asarray(bundle["feature"])
        self.threshold = np.asarray(bundle["threshold"])
        self.left = np.asarray(bundle["left"])
        self.right = np.asarray(bundle["right"])
        self.value = np.asarray(bundle["value"])
        self.offsets = np.asarray(bundle["offsets"])
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        total = np.zeros((len(X), self.value.shape[1]), dtype=np.float64)
        n_trees = len(self.offsets) - 1
        for i in range(n_trees):
            start = int(self.offsets[i])
            stop = int(self.offsets[i + 1])
            total += _tree_proba(
                X,
                self.feature[start:stop],
                self.threshold[start:stop],
                self.left[start:stop],
                self.right[start:stop],
                self.value[start:stop],
            )
        return total / n_trees

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)


def _tree_proba(X, feature, threshold, left, right, value) -> np.ndarray:
    n = len(X)
    node = np.zeros(n, dtype=np.int32)
    # Walk until every row is a leaf. Trees here are shallow (~30 nodes).
    for _ in range(len(feature)):
        is_leaf = left[node] < 0
        if bool(is_leaf.all()):
            break
        feat_idx = feature[node].copy()
        feat_idx[is_leaf] = 0
        go_left = X[np.arange(n), feat_idx] <= threshold[node]
        nxt = np.where(go_left, left[node], right[node])
        node = np.where(is_leaf, node, nxt)
    counts = value[node]
    denom = counts.sum(axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return counts / denom


def export_bundle(model, scaler, path: Path) -> None:
    features, thresholds, lefts, rights, values = [], [], [], [], []
    offsets = [0]
    for est in model.estimators_:
        tree = est.tree_
        features.append(tree.feature.astype(np.int16))
        thresholds.append(tree.threshold.astype(np.float64))
        lefts.append(tree.children_left.astype(np.int32))
        rights.append(tree.children_right.astype(np.int32))
        values.append(tree.value[:, 0, :].astype(np.float64))
        offsets.append(offsets[-1] + tree.node_count)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        feature=np.concatenate(features),
        threshold=np.concatenate(thresholds),
        left=np.concatenate(lefts),
        right=np.concatenate(rights),
        value=np.concatenate(values),
        offsets=np.asarray(offsets, dtype=np.int32),
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    )


def load_bundle(path: Path) -> tuple[PortableRandomForest, PortableScaler]:
    bundle = np.load(path)
    model = PortableRandomForest(bundle)
    scaler = PortableScaler(bundle["scaler_mean"], bundle["scaler_scale"])
    return model, scaler
