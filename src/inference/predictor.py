"""Loads a trained HistGradientBoostingClassifier (joblib) and turns each live feature
vector X_t into class probabilities and a signal.

Single rows bypass ``HistGradientBoostingClassifier.predict_proba``: its input
validation and thread dispatch cost far more than the trees. At load time every tree
is flattened into shared node arrays (leaves point to themselves), so one row walks
all trees at once in at most ``max depth`` vectorised steps; the summed leaf values
plus the baseline go through a softmax, which is what sklearn computes. Rows with
NaN, which these features do not produce, fall back to sklearn.
Probability columns follow the trainer's sorted labels: DOWN (-1), FLAT (0), UP (1).

Model files are pickles: only load files you trained yourself or otherwise trust.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import joblib
import numpy as np

from ..features.calculator import MODEL_FEATURE_INDEX, MODEL_FEATURES

Signal = Literal["LONG", "SHORT", "FLAT"]
NUM_CLASSES: Final = 3


def signal_for(p_down: float, p_up: float, threshold: float) -> Signal:
    """The one place probabilities become a signal, shared by live inference and replay."""
    if p_up > threshold:
        return "LONG"
    if p_down > threshold:
        return "SHORT"
    return "FLAT"


@dataclass(frozen=True, slots=True)
class Prediction:
    p_down: float
    p_flat: float
    p_up: float
    signal: Signal
    latency_us: float


class SignalPredictor:
    def __init__(self, model_path: Path, threshold: float = 0.70) -> None:
        if not 0.5 <= threshold < 1.0:
            raise ValueError("threshold must be in [0.5, 1.0) so LONG and SHORT are exclusive")
        if not model_path.is_file():
            raise FileNotFoundError(f"Model not found: {model_path}. Train one with src.pipeline.trainer")
        try:
            artifact = joblib.load(model_path)
            self._model = artifact["model"]
            names = tuple(artifact["features"])
            n_classes = len(self._model.classes_)
            self._flatten(self._model)
        except Exception as exc:  # unpickling can raise nearly anything for a foreign file
            raise ValueError(f"{model_path} is not a model saved by src.pipeline.trainer: {exc}") from exc
        self.threshold = threshold
        self.model_path = model_path

        if names != MODEL_FEATURES:
            raise ValueError(
                f"{model_path} was trained on features {names}, but the calculator produces "
                f"{MODEL_FEATURES}. Retrain the model."
            )
        if n_classes != NUM_CLASSES:
            raise ValueError(f"{model_path} has {n_classes} classes, expected {NUM_CLASSES}")

        self._row = np.empty(len(MODEL_FEATURES), dtype=np.float64)
        self.predict_proba(np.zeros(MODEL_FEATURE_INDEX.max() + 1))  # warm up

    def _flatten(self, model) -> None:
        """Concatenate all trees' nodes; build per-tree roots and the class each tree adds to."""
        feature, threshold, left, right, value, roots, tree_class = [], [], [], [], [], [], []
        offset, depth = 0, 0
        for iteration in model._predictors:
            for k, tree in enumerate(iteration):
                nodes = tree.nodes
                if nodes["is_categorical"].any():
                    raise ValueError("categorical splits are not supported")
                n = len(nodes)
                leaf = nodes["is_leaf"].astype(bool)
                own = np.arange(offset, offset + n)
                feature.append(np.where(leaf, 0, nodes["feature_idx"]))
                threshold.append(np.where(leaf, np.inf, nodes["num_threshold"]))  # leaves always "go left" ...
                left.append(np.where(leaf, own, nodes["left"] + offset))  # ... to themselves
                right.append(np.where(leaf, own, nodes["right"] + offset))
                value.append(np.where(leaf, nodes["value"], 0.0))
                roots.append(offset)
                tree_class.append(k)
                depth = max(depth, int(nodes["depth"].max()))
                offset += n
        self._feature = np.concatenate(feature).astype(np.intp)
        self._threshold = np.concatenate(threshold).astype(np.float64)
        self._left = np.concatenate(left).astype(np.intp)
        self._right = np.concatenate(right).astype(np.intp)
        self._value = np.concatenate(value).astype(np.float64)
        self._roots = np.array(roots, dtype=np.intp)
        self._tree_class = np.array(tree_class, dtype=np.intp)
        self._depth = depth
        self._baseline = np.asarray(model._baseline_prediction, dtype=np.float64).ravel()

    def _proba_one(self, row: np.ndarray) -> np.ndarray:
        node = self._roots
        for _ in range(self._depth):
            go_left = row[self._feature[node]] <= self._threshold[node]
            node = np.where(go_left, self._left[node], self._right[node])
        raw = self._baseline + np.bincount(self._tree_class, weights=self._value[node], minlength=NUM_CLASSES)
        raw = np.exp(raw - raw.max())
        return raw / raw.sum()

    def predict_proba(self, features: np.ndarray) -> Prediction:
        """``features`` is the live vector aligned with LIVE_FEATURE_NAMES."""
        start = time.perf_counter_ns()
        np.take(features, MODEL_FEATURE_INDEX, out=self._row)
        if np.isnan(self._row).any():
            p_down, p_flat, p_up = self._model.predict_proba(self._row[None, :])[0]
        else:
            p_down, p_flat, p_up = self._proba_one(self._row)
        signal = signal_for(p_down, p_up, self.threshold)
        latency_us = (time.perf_counter_ns() - start) / 1e3
        return Prediction(float(p_down), float(p_flat), float(p_up), signal, latency_us)

    def predict_batch(self, model_features: np.ndarray) -> np.ndarray:
        """Probabilities (n, 3: DOWN, FLAT, UP) for rows already in MODEL_FEATURES order."""
        return self._model.predict_proba(model_features)
