"""Phase 6: t-SNE of early-batch samples, z-scored features vs FlyHash codes.

Illustration only: no model is chosen or scored from this picture. One panel per
gas (that gas coloured, the rest grey) so that six colours are not needed.
Output: results/figures/tsne.png
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from flysar import data, splits
from flysar.flyhash import FlyHash
from flysar.models import MAIN_MODEL, N_KC
from report_phase4 import FIG, INK, MUTED

SEED = 0


def main() -> None:
    ds = data.load()
    rows = np.flatnonzero(np.isin(ds.batch, splits.EARLY_BATCHES))
    y = ds.y[rows]
    Z = StandardScaler().fit_transform(ds.X[rows])
    p = json.loads((data.PROJECT_ROOT / "results" / "phase3_selected.json").read_text())[MAIN_MODEL][str(SEED)]
    H = FlyHash(N_KC, p["wta_frac"], p["n_inputs"], random_state=SEED).fit_transform(Z).astype(np.float32)

    fig, axes = plt.subplots(2, 6, figsize=(13, 4.8), dpi=150)
    for row, (X, label) in enumerate(((Z, "Z-scored features"), (H, "FlyHash codes"))):
        xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(X)
        for g, ax in enumerate(axes[row]):
            ax.scatter(*xy[y != g].T, s=4, c="#d4d4d4", linewidths=0)
            ax.scatter(*xy[y == g].T, s=4, c="#257de0", linewidths=0)
            ax.set_xticks([]); ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if row == 0:
                ax.set_title(data.GAS_NAMES[g], fontsize=10, color=INK)
        axes[row, 0].set_ylabel(label, color=MUTED)
    fig.text(0.01, 0.005, f"t-SNE, batches 1-2, {len(rows)} samples, seed {SEED}. Distances between "
             "clusters are not meaningful.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "tsne.png")
    plt.close(fig)
    print(f"wrote {FIG / 'tsne.png'}")


if __name__ == "__main__":
    main()
