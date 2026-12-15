"""FlyHash encoder and classifier (plan, Faz 2). NumPy only, apart from the optional
logistic-regression head.

Fly olfactory circuit (Dasgupta, Stevens & Navlakha, Science 2017):
  1. Expansion: each of m Kenyon cells (KC) sums a small random subset of the d
     input channels -> sparse binary projection matrix, d -> m with m >> d.
  2. Winner-take-all (APL inhibition): only the top ``wta_frac`` most active KCs
     fire (1), all others are silent (0).
The result is a sparse binary "tag" with exactly k = round(wta_frac * m) ones.

Because every tag has exactly k ones, Hamming distance is 2k - 2*overlap, so the
nearest neighbour in Hamming distance is the one with the largest overlap
(dot product of the tags). We use overlap directly.

Inputs are expected to be standardised already (Z-score fitted on train only).

Note: per-sample mean centering (used in some FlyHash descriptions) is a no-op
here. Every KC sums exactly ``n_inputs`` channels, so subtracting a row's mean
shifts all KC activations of that row by the same amount and the WTA winners do
not change. Phase 2 tuning confirmed identical scores, so the option was removed.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

HEADS = ("knn", "prototype", "linear")
WIRINGS = ("sum", "signed", "sensor")
OUTPUTS = ("binary", "value", "excess")
N_FEATURE_TYPES = 8   # dataset layout: 16 sensors x 8 consecutive features


class FlyHash:
    """Sparse random expansion + winner-take-all encoder.

    Defaults give standard FlyHash. Phase 4B extensions:
    wiring="signed":  inputs are weighted +1/-1 at random, so KCs see differences.
    wiring="sensor":  each KC reads one feature type from n_inputs sensors, +1/-1.
    output="value":   winners keep their activation instead of becoming 1.
    output="excess":  winners keep activation minus the strongest loser's
                      activation (graded APL inhibition), so codes change smoothly.
    Graded codes are divided by the mean absolute winner value seen in ``fit``.
    """

    def __init__(self, n_kc: int = 2000, wta_frac: float = 0.05, n_inputs: int = 12,
                 random_state: int | None = None, wiring: str = "sum", output: str = "binary"):
        self.n_kc = n_kc
        self.wta_frac = wta_frac
        self.n_inputs = n_inputs
        self.random_state = random_state
        self.wiring = wiring
        self.output = output

    @property
    def k_active(self) -> int:
        return max(1, int(round(self.wta_frac * self.n_kc)))

    def fit(self, X: np.ndarray) -> "FlyHash":
        d = X.shape[1]
        if not 1 <= self.n_inputs <= d:
            raise ValueError(f"n_inputs must be in [1, {d}], got {self.n_inputs}")
        if self.wiring not in WIRINGS or self.output not in OUTPUTS:
            raise ValueError(f"unknown wiring/output: {self.wiring!r}, {self.output!r}")
        rng = np.random.default_rng(self.random_state)
        if self.wiring == "sensor":
            n_sensors, rest = divmod(d, N_FEATURE_TYPES)
            if rest or self.n_inputs > n_sensors:
                raise ValueError("sensor wiring needs d = sensors x 8 and n_inputs <= sensors")
            sensors = np.argsort(rng.random((self.n_kc, n_sensors)), axis=1)[:, : self.n_inputs]
            idx = sensors * N_FEATURE_TYPES + rng.integers(N_FEATURE_TYPES, size=(self.n_kc, 1))
        else:
            # Each KC samples n_inputs distinct input channels.
            idx = np.argsort(rng.random((self.n_kc, d)), axis=1)[:, : self.n_inputs]
        weights = 1.0 if self.wiring == "sum" else rng.choice([-1.0, 1.0], size=idx.shape)
        W = np.zeros((d, self.n_kc), dtype=np.float32)
        W[idx, np.arange(self.n_kc)[:, None]] = weights
        self.W_ = W
        self.n_features_in_ = d
        self.scale_ = 1.0
        if self.output != "binary":
            H = self.transform(X)
            self.scale_ = float(np.abs(H).sum() / (len(H) * self.k_active)) or 1.0
        return self

    def activations(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32) @ self.W_

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Codes of shape (n, n_kc) with k_active winners per row (bool if binary)."""
        A = self.activations(X)
        k = self.k_active
        if self.output != "binary":
            order = np.argpartition(-A, k, axis=1)     # position k holds the strongest loser
            top, rows = order[:, :k], np.arange(len(A))[:, None]
            V = A[rows, top]
            if self.output == "excess":
                V = V - A[rows, order[:, k:k + 1]]
            H = np.zeros_like(A)
            H[rows, top] = V / self.scale_
            return H
        top = np.argpartition(-A, k - 1, axis=1)[:, :k]
        H = np.zeros(A.shape, dtype=bool)
        H[np.arange(len(A))[:, None], top] = True
        return H

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class FlyHashClassifier(ClassifierMixin, BaseEstimator):
    """FlyHash encoding followed by one of three heads.

    head="knn":       k nearest neighbours by tag overlap (= Hamming distance).
    head="prototype": one mean tag per class; predict the class with highest cosine.
    head="linear":    multinomial logistic regression on the binary tags.
    """

    def __init__(self, head: str = "knn", n_kc: int = 2000, wta_frac: float = 0.05,
                 n_inputs: int = 12, n_neighbors: int = 1,
                 C: float = 1.0, random_state: int | None = None,
                 wiring: str = "sum", output: str = "binary"):
        self.head = head
        self.n_kc = n_kc
        self.wta_frac = wta_frac
        self.n_inputs = n_inputs
        self.n_neighbors = n_neighbors
        self.C = C
        self.random_state = random_state
        self.wiring = wiring
        self.output = output

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FlyHashClassifier":
        if self.head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}, got {self.head!r}")
        if self.head != "linear" and self.output != "binary":
            raise ValueError("graded outputs are only supported with the linear head")
        y = np.asarray(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self.encoder_ = FlyHash(self.n_kc, self.wta_frac, self.n_inputs,
                                self.random_state, self.wiring, self.output).fit(X)
        H = self.encoder_.transform(X)
        self.n_features_in_ = X.shape[1]

        if self.head == "knn":
            self.train_tags_ = H
            self.train_y_ = y_enc
        elif self.head == "prototype":
            P = np.vstack([H[y_enc == c].mean(axis=0) for c in range(len(self.classes_))])
            self.prototypes_ = (P / np.linalg.norm(P, axis=1, keepdims=True)).astype(np.float32)
        else:
            self.linear_ = LogisticRegression(C=self.C, max_iter=2000).fit(H.astype(np.float32), y_enc)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.encoder_.transform(X)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Per-class scores, shape (n, n_classes); higher = more likely."""
        H = self.encoder_.transform(X).astype(np.float32)
        n_cls = len(self.classes_)
        if self.head == "knn":
            overlap = H @ self.train_tags_.T.astype(np.float32)      # (n, n_train)
            k = min(self.n_neighbors, overlap.shape[1])
            nn = np.argpartition(-overlap, k - 1, axis=1)[:, :k]
            votes = np.zeros((len(H), n_cls), dtype=np.float32)
            rows = np.arange(len(H))[:, None]
            # weight by overlap so ties between classes are broken by similarity
            np.add.at(votes, (np.broadcast_to(rows, nn.shape), self.train_y_[nn]),
                      overlap[rows, nn] / self.encoder_.k_active)
            return votes
        if self.head == "prototype":
            return H @ self.prototypes_.T / np.sqrt(self.encoder_.k_active)
        return self.linear_.decision_function(H)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        s = self.decision_function(X)
        if self.head == "linear":
            return self.linear_.predict_proba(self.encoder_.transform(X).astype(np.float32))
        if self.head == "knn":
            tot = s.sum(axis=1, keepdims=True)
            return np.divide(s, tot, out=np.full_like(s, 1 / s.shape[1]), where=tot > 0)
        e = np.exp((s - s.max(axis=1, keepdims=True)) * 20.0)  # softmax over cosines
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def model_nbytes(self) -> int:
        """Bytes needed to store the model for inference (bit-packed where binary)."""
        d, m = self.encoder_.W_.shape
        size = d * m // 8                     # binary projection matrix, bit-packed
        if self.wiring != "sum":
            size *= 2                         # plus one sign bit per entry
        if self.head == "knn":
            size += self.train_tags_.size // 8 + self.train_y_.size  # packed tags + uint8 labels
        elif self.head == "prototype":
            size += self.prototypes_.nbytes
        else:
            size += self.linear_.coef_.astype(np.float32).nbytes + self.linear_.intercept_.astype(np.float32).nbytes
        return int(size)
