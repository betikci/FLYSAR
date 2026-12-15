"""Reproducible split scenarios (plan, Faz 1). No random splits across time.

1. within_period: train/val/test drawn only from the early batches.
2. drift:         train/val on the early batches, every later batch is its own test set.
3. few_shot:      k training samples per gas, drawn from the within-period train pool.

All functions return integer index arrays into the full dataset.
Scaling statistics must be fitted on ``train`` only (see ``fit_scaler``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .data import GasDataset

EARLY_BATCHES = (1, 2)


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    # drift scenario: batch id -> test indices for that batch
    test_by_batch: dict[int, np.ndarray] = field(default_factory=dict)


def _early_idx(ds: GasDataset, early: tuple[int, ...]) -> np.ndarray:
    return np.flatnonzero(np.isin(ds.batch, early))


def within_period(ds: GasDataset, seed: int, early: tuple[int, ...] = EARLY_BATCHES,
                  val_frac: float = 0.2, test_frac: float = 0.2) -> Split:
    """Stratified (by gas) train/val/test inside the early batches."""
    idx = _early_idx(ds, early)
    trval, test = train_test_split(idx, test_size=test_frac, stratify=ds.y[idx], random_state=seed)
    rel_val = val_frac / (1 - test_frac)
    train, val = train_test_split(trval, test_size=rel_val, stratify=ds.y[trval], random_state=seed)
    return Split(np.sort(train), np.sort(val), np.sort(test))


def drift(ds: GasDataset, seed: int, early: tuple[int, ...] = EARLY_BATCHES,
          val_frac: float = 0.2) -> Split:
    """Train/val on early batches; each later batch is a separate test set."""
    idx = _early_idx(ds, early)
    train, val = train_test_split(idx, test_size=val_frac, stratify=ds.y[idx], random_state=seed)
    later = sorted(set(np.unique(ds.batch)) - set(early))
    by_batch = {int(b): np.flatnonzero(ds.batch == b) for b in later}
    test = np.concatenate(list(by_batch.values()))
    return Split(np.sort(train), np.sort(val), np.sort(test), by_batch)


def few_shot(ds: GasDataset, k: int, seed: int, early: tuple[int, ...] = EARLY_BATCHES) -> Split:
    """k training samples per gas from the within-period train pool; same val/test as within_period."""
    base = within_period(ds, seed, early)
    rng = np.random.default_rng(seed)
    picks = []
    for g in np.unique(ds.y[base.train]):
        pool = base.train[ds.y[base.train] == g]
        if len(pool) < k:
            raise ValueError(f"gas {g} has only {len(pool)} train samples, need k={k}")
        picks.append(rng.choice(pool, size=k, replace=False))
    return Split(np.sort(np.concatenate(picks)), base.val, base.test)


def low_conc_mask(ds: GasDataset, early: tuple[int, ...] = EARLY_BATCHES, q: float = 0.25) -> np.ndarray:
    """True for early-batch rows at or below their own gas's q-quantile concentration.

    Per gas, because gases were measured over different ranges: one global cut-off
    would mostly select particular gases instead of weak signals.
    """
    mask = np.zeros(len(ds), dtype=bool)
    idx = _early_idx(ds, early)
    for g in np.unique(ds.y[idx]):
        rows = idx[ds.y[idx] == g]
        mask[rows] = ds.conc[rows] <= np.quantile(ds.conc[rows], q)
    return mask


def unseen_low_conc(ds: GasDataset, seed: int, early: tuple[int, ...] = EARLY_BATCHES,
                    val_frac: float = 0.2) -> Split:
    """Train/val on the stronger early samples only; test on all weak early samples."""
    low = low_conc_mask(ds, early)
    idx = _early_idx(ds, early)
    strong = idx[~low[idx]]
    train, val = train_test_split(strong, test_size=val_frac, stratify=ds.y[strong], random_state=seed)
    return Split(np.sort(train), np.sort(val), np.flatnonzero(low))


def pseudo_low_conc(ds: GasDataset, seed: int, early: tuple[int, ...] = EARLY_BATCHES) -> Split:
    """Development copy of unseen_low_conc that never touches its weak (final) rows.

    Inside that scenario's training rows, the weakest 25% per gas become ``val``.
    """
    rows = unseen_low_conc(ds, seed, early).train
    weak = np.zeros(len(rows), dtype=bool)
    for g in np.unique(ds.y[rows]):
        m = ds.y[rows] == g
        weak[m] = ds.conc[rows[m]] <= np.quantile(ds.conc[rows[m]], 0.25)
    return Split(rows[~weak], rows[weak], np.empty(0, dtype=np.int64))


def fit_scaler(ds: GasDataset, train_idx: np.ndarray) -> StandardScaler:
    """Z-score scaler fitted on training rows only (no leakage)."""
    return StandardScaler().fit(ds.X[train_idx])
