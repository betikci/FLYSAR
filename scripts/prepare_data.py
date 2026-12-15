"""Phase 1: parse the raw dataset, cache it, run sanity checks, print a summary."""

from __future__ import annotations

import sys

import numpy as np

from flysar import data, splits


def main() -> int:
    if data.CACHE_PATH.exists():
        data.CACHE_PATH.unlink()  # always rebuild from raw here
    ds = data.load()
    print(f"Loaded {len(ds)} samples, {ds.X.shape[1]} features -> {data.CACHE_PATH.relative_to(data.PROJECT_ROOT)}")

    problems = []
    if len(ds) != 13910:
        problems.append(f"expected 13910 samples, got {len(ds)}")
    if not np.isfinite(ds.X).all():
        problems.append("non-finite feature values")
    if set(np.unique(ds.y)) != set(range(6)):
        problems.append(f"unexpected labels {np.unique(ds.y)}")

    # Samples per batch x gas
    print("\nSamples per batch (rows) and gas (columns):")
    header = "batch  months  " + " ".join(f"{g[:7]:>7}" for g in data.GAS_NAMES) + "   total"
    print(header)
    for b in range(1, data.N_BATCHES + 1):
        m = ds.batch == b
        counts = [int(((ds.y == g) & m).sum()) for g in range(6)]
        print(f"{b:>5}  {data.BATCH_MONTHS[b]:>6}  " + " ".join(f"{c:>7}" for c in counts) + f"   {int(m.sum()):>5}")

    print("\nConcentration range (ppmv) per gas:")
    for g, name in enumerate(data.GAS_NAMES):
        c = ds.conc[ds.y == g]
        print(f"  {name:<13} min {c.min():>7.1f}  median {np.median(c):>7.1f}  max {c.max():>7.1f}  levels {len(np.unique(c))}")

    seed = 0
    w = splits.within_period(ds, seed)
    d = splits.drift(ds, seed)
    f = splits.few_shot(ds, k=10, seed=seed)
    print(f"\nSplits (seed={seed}, early batches={splits.EARLY_BATCHES}):")
    print(f"  within_period: train {len(w.train)}, val {len(w.val)}, test {len(w.test)}")
    print(f"  drift:         train {len(d.train)}, val {len(d.val)}, "
          + ", ".join(f"b{b}={len(ix)}" for b, ix in d.test_by_batch.items()))
    print(f"  few_shot k=10: train {len(f.train)}, val {len(f.val)}, test {len(f.test)}")

    if problems:
        print("\nPROBLEMS:", *problems, sep="\n  ")
        return 1
    print("\nAll sanity checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
