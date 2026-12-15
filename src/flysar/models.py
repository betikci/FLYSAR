"""Model registry: every model is a Z-score pipeline plus a small tuning grid.

The scaler sits inside the pipeline, so it is always fitted on training rows only.
Grids are ordered simplest/smallest first; ties in validation score go to the
earlier entry.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.svm import SVC

from .flyhash import FlyHashClassifier
from .lsh import SignLSH
from .preprocess import make_prep

MAIN_MODEL = "flyhash_linear"
N_KC = 2000          # fixed by the plan; not tuned
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
K_GRID = [1, 3, 5]


@dataclass(frozen=True)
class ModelSpec:
    build: Callable[..., object]   # build(seed, **params) -> unfitted final steps (list)
    grid: dict[str, list]

    def configs(self) -> list[dict]:
        return [dict(zip(self.grid, v)) for v in itertools.product(*self.grid.values())]

    def make(self, seed: int, params: dict, prep: str = "z") -> Pipeline:
        return make_pipeline(*make_prep(prep), *self.build(seed, **params))


def _logreg(C):
    return LogisticRegression(C=C, max_iter=5000)


def _knn(k):
    return KNeighborsClassifier(n_neighbors=k)


def _fly(head):
    return lambda seed, **p: [FlyHashClassifier(head=head, n_kc=N_KC, random_state=seed, **p)]


FLY_ENC = dict(wta_frac=[0.05, 0.10], n_inputs=[6, 12, 24])

MODELS: dict[str, ModelSpec] = {
    # FlyHash
    "flyhash_linear": ModelSpec(_fly("linear"), dict(**FLY_ENC, C=C_GRID)),
    "flyhash_knn": ModelSpec(_fly("knn"), dict(**FLY_ENC, n_neighbors=K_GRID)),
    # LSH with the same code length as FlyHash (2000 bits) ...
    "lsh2000_linear": ModelSpec(lambda s, C: [SignLSH(N_KC, s), _logreg(C)], dict(C=C_GRID)),
    "lsh2000_knn": ModelSpec(lambda s, k: [SignLSH(N_KC, s), _knn(k)], dict(k=K_GRID)),
    # ... and with as many bits as FlyHash has active cells at 10% (200), the
    # matching used in the original FlyHash paper.
    "lsh200_linear": ModelSpec(lambda s, C: [SignLSH(200, s), _logreg(C)], dict(C=C_GRID)),
    "lsh200_knn": ModelSpec(lambda s, k: [SignLSH(200, s), _knn(k)], dict(k=K_GRID)),
    # No hashing: shows whether the expansion adds anything.
    "raw_linear": ModelSpec(lambda s, C: [_logreg(C)], dict(C=C_GRID)),
    "raw_knn": ModelSpec(lambda s, k: [_knn(k)], dict(k=K_GRID)),
    "pca_knn": ModelSpec(lambda s, n, k: [PCA(n, random_state=s), _knn(k)],
                         dict(n=[5, 10, 20, 40], k=K_GRID)),
    "svm_rbf": ModelSpec(lambda s, C, gamma: [SVC(C=C, gamma=gamma)],
                         dict(C=[1.0, 10.0, 100.0, 1000.0], gamma=[0.001, 0.01, 0.1, "scale"])),
    "random_forest": ModelSpec(
        lambda s, **p: [RandomForestClassifier(random_state=s, n_jobs=1, **p)],
        dict(n_estimators=[100, 300], max_features=["sqrt", 0.3], min_samples_leaf=[1, 3])),
    "mlp": ModelSpec(
        lambda s, h, alpha: [MLPClassifier((h,), alpha=alpha, max_iter=1000, random_state=s)],
        dict(h=[32, 64, 128], alpha=[1e-4, 1e-2, 1.0])),
}
