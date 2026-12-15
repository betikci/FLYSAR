"""Loader for the UCI "Gas Sensor Array Drift Dataset at Different Concentrations" (UCI id 270).

Each line of ``batchN.dat`` looks like::

    <gas>;<concentration_ppmv> 1:<f1> 2:<f2> ... 128:<f128>

16 MOX sensors x 8 features each = 128 features. Batches 1-10 span 36 months.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "drift_conc"
CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "drift_conc.npz"

N_FEATURES = 128
N_BATCHES = 10

# Label ids in the raw files are 1-based; we store them 0-based.
GAS_NAMES = ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene")

# Months covered by each batch (from the dataset description).
BATCH_MONTHS = {
    1: "1-2", 2: "3-10", 3: "11-13", 4: "14-15", 5: "16",
    6: "17-20", 7: "21", 8: "22-23", 9: "24-30", 10: "36",
}


@dataclass(frozen=True)
class GasDataset:
    X: np.ndarray       # (n, 128) float64 raw features
    y: np.ndarray       # (n,) int64 gas id, 0..5
    conc: np.ndarray    # (n,) float64 concentration in ppmv
    batch: np.ndarray   # (n,) int64 batch id, 1..10

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, idx: np.ndarray) -> "GasDataset":
        return GasDataset(self.X[idx], self.y[idx], self.conc[idx], self.batch[idx])


def parse_batch_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse one batch file into (X, y, conc)."""
    X_rows, ys, concs = [], [], []
    with open(path) as fh:
        for line_no, line in enumerate(fh, 1):
            parts = line.split()
            if not parts:
                continue
            label, conc = parts[0].split(";")
            row = np.empty(N_FEATURES)
            seen = np.zeros(N_FEATURES, dtype=bool)
            for tok in parts[1:]:
                k, v = tok.split(":")
                j = int(k) - 1
                row[j] = float(v)
                seen[j] = True
            if not seen.all():
                raise ValueError(f"{path}:{line_no}: missing features {np.flatnonzero(~seen) + 1}")
            X_rows.append(row)
            ys.append(int(label) - 1)
            concs.append(float(conc))
    return np.vstack(X_rows), np.asarray(ys, dtype=np.int64), np.asarray(concs)


def load_raw(raw_dir: Path = RAW_DIR) -> GasDataset:
    Xs, ys, cs, bs = [], [], [], []
    for b in range(1, N_BATCHES + 1):
        X, y, c = parse_batch_file(raw_dir / f"batch{b}.dat")
        Xs.append(X); ys.append(y); cs.append(c)
        bs.append(np.full(len(y), b, dtype=np.int64))
    return GasDataset(np.vstack(Xs), np.concatenate(ys), np.concatenate(cs), np.concatenate(bs))


def load(cache: Path = CACHE_PATH, raw_dir: Path = RAW_DIR) -> GasDataset:
    """Load the dataset, using a cached .npz when available."""
    if cache.exists():
        d = np.load(cache)
        return GasDataset(d["X"], d["y"], d["conc"], d["batch"])
    ds = load_raw(raw_dir)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=ds.X, y=ds.y, conc=ds.conc, batch=ds.batch)
    return ds
