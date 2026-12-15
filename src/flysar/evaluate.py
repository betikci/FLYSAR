"""Shared tuning/scoring harness used for every model.

Tuning is nested per seed: a seed's hyperparameters are chosen with that seed's
validation rows only. Never pool validation scores across seeds to pick one
config: different seeds draw different splits, so one seed's validation rows are
another seed's test rows.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from .data import GasDataset
from .models import MODELS
from .splits import Split


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-F1 over the gases present in y_true (batches 3-5 have no toluene)."""
    return float(f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0))


def val_score(ds: GasDataset, split: Split, name: str, params: dict, seed: int) -> float:
    """Fit on split.train, score on split.val. Does not read split.test."""
    model = MODELS[name].make(seed, params).fit(ds.X[split.train], ds.y[split.train])
    return macro_f1(ds.y[split.val], model.predict(ds.X[split.val]))


def select(configs: list[dict], scores: list[float]) -> tuple[dict, float]:
    """Best config; ties go to the earliest (simplest) one."""
    i = int(np.argmax(scores))
    return configs[i], float(scores[i])


def cv_score(ds: GasDataset, rows: np.ndarray, name: str, params: dict, seed: int, folds: int = 5) -> float:
    """Pooled out-of-fold macro-F1 inside ``rows`` only (few-shot tuning)."""
    X, y = ds.X[rows], ds.y[rows]
    pred = np.empty_like(y)
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        pred[te] = MODELS[name].make(seed, params).fit(X[tr], y[tr]).predict(X[te])
    return macro_f1(y, pred)


def usable_configs(name: str, n_train: int) -> list[dict]:
    """Drop configs that cannot be fitted on n_train rows (PCA components > rows)."""
    return [c for c in MODELS[name].configs() if name != "pca_knn" or c["n"] <= n_train]
