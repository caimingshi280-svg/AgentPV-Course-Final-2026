"""Sklearn diagnostic baselines for Phase 2 (Hard, FP32-equivalent).

Random Forest and Histogram Gradient Boosting on flattened ``(T*F,)``
windows. XGBoost is not pinned in ``requirements/ml.txt``; HGB is the
in-tree boosting stand-in. Both consume the same train-only FeatureStats
as the neural models.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from api.schemas import SystemType
from training.data import FeatureStats, LabelMap, label_map_for

_N_JOBS = -1


def _flatten_std(x: np.ndarray, stats: FeatureStats) -> np.ndarray:
    z = stats.apply(np.asarray(x, dtype=np.float32))
    return z.reshape(z.shape[0], -1)


@dataclass
class SklearnPredictor:
    """Predictor protocol wrapper around a fitted sklearn classifier."""

    clf: object
    stats: FeatureStats
    system_type: SystemType
    label_classes: tuple[str, ...]
    in_channels: int
    artefact_path: Path

    def run_logits(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 3:
            raise ValueError(f"expected (B, T, F), got {x.shape}")
        flat = _flatten_std(x, self.stats)
        if hasattr(self.clf, "predict_proba"):
            proba = np.asarray(self.clf.predict_proba(flat), dtype=np.float64)
            return np.log(np.clip(proba, 1e-9, 1.0)).astype(np.float32)
        pred = np.asarray(self.clf.predict(flat))
        n_classes = len(self.label_classes)
        logits = np.full((pred.shape[0], n_classes), -20.0, dtype=np.float32)
        for i, p in enumerate(pred):
            logits[i, int(p)] = 0.0
        return logits


def fit_random_forest(
    x_train: np.ndarray,
    y_ids: np.ndarray,
    *,
    stats: FeatureStats,
    system_type: SystemType,
    label_map: LabelMap,
    artefact_path: Path,
    seed: int = 42,
) -> SklearnPredictor:
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        n_jobs=_N_JOBS,
        random_state=seed,
    )
    clf.fit(_flatten_std(x_train, stats), y_ids)
    artefact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "stats": stats.to_dict()}, artefact_path)
    return SklearnPredictor(
        clf=clf,
        stats=stats,
        system_type=system_type,
        label_classes=tuple(label_map.classes),
        in_channels=int(x_train.shape[-1]),
        artefact_path=artefact_path,
    )


def fit_hist_gbdt(
    x_train: np.ndarray,
    y_ids: np.ndarray,
    *,
    stats: FeatureStats,
    system_type: SystemType,
    label_map: LabelMap,
    artefact_path: Path,
    seed: int = 42,
) -> SklearnPredictor:
    clf = HistGradientBoostingClassifier(
        max_depth=8,
        learning_rate=0.08,
        max_iter=200,
        random_state=seed,
    )
    clf.fit(_flatten_std(x_train, stats), y_ids)
    artefact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "stats": stats.to_dict()}, artefact_path)
    return SklearnPredictor(
        clf=clf,
        stats=stats,
        system_type=system_type,
        label_classes=tuple(label_map.classes),
        in_channels=int(x_train.shape[-1]),
        artefact_path=artefact_path,
    )


def default_label_map(system_type: SystemType) -> LabelMap:
    return label_map_for(system_type)
