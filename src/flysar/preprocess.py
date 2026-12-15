"""Input preprocessing options shared by FlyHash and every rival model (Phase 4B).

z        Z-score per feature (Phases 2-4)
log      signed log, then Z-score: compresses the huge range of raw responses
z_l2     Z-score, then scale each reading to unit length
pattern  signed log, subtract each feature type's mean over the 16 sensors, then
         Z-score: removes overall response strength, keeps the pattern across sensors
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import FunctionTransformer, Normalizer, StandardScaler

PREPS = ("z", "log", "z_l2", "pattern")


def signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))


def sensor_pattern(X):
    """X is (n, 16 sensors x 8 feature types), features of one sensor consecutive."""
    S = signed_log(X).reshape(len(X), -1, 8)
    return (S - S.mean(axis=1, keepdims=True)).reshape(len(X), -1)


def make_prep(name: str) -> list:
    if name == "z":
        return [StandardScaler()]
    if name == "log":
        return [FunctionTransformer(signed_log), StandardScaler()]
    if name == "z_l2":
        return [StandardScaler(), Normalizer()]
    if name == "pattern":
        return [FunctionTransformer(sensor_pattern), StandardScaler()]
    raise ValueError(f"unknown preprocessing {name!r}")
