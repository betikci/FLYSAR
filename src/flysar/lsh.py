"""Classic sign-random-projection LSH, the direct rival of FlyHash (plan, Faz 3)."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class SignLSH(TransformerMixin, BaseEstimator):
    """bit_j = 1 if x . g_j > 0, with dense Gaussian g_j. Output is 0/1 float32.

    On 0/1 codes squared Euclidean distance equals Hamming distance, so a
    Euclidean k-NN on the output is a Hamming k-NN.
    """

    def __init__(self, n_bits: int = 2000, random_state: int | None = None):
        self.n_bits = n_bits
        self.random_state = random_state

    def fit(self, X, y=None) -> "SignLSH":
        rng = np.random.default_rng(self.random_state)
        self.G_ = rng.standard_normal((X.shape[1], self.n_bits)).astype(np.float32)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X) -> np.ndarray:
        return (np.asarray(X, dtype=np.float32) @ self.G_ > 0).astype(np.float32)
