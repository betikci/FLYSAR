"""Phase 2: EXPLORATORY search over FlyHash hyperparameters on validation splits.

Do not use flyhash_best.json for test scores: it pools seeds, and one seed's
validation rows are another seed's test rows. Final settings are chosen per seed
by scripts/run_baselines.py.

Scenario: within_period (early batches 1-2). The test split is never touched here.
Each config is scored as mean macro-F1 over several seeds; one seed changes both
the data split and the random projection.

Outputs:
  results/phase2_tuning.csv   every config x seed
  results/flyhash_best.json   best config per head
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier

from flysar import data, splits
from flysar.flyhash import FlyHashClassifier

SEEDS = (0, 1, 2)
OUT = data.PROJECT_ROOT / "results"

ENCODER_GRID = dict(
    n_kc=[500, 1000, 2000, 4000],
    wta_frac=[0.02, 0.05, 0.10],
    n_inputs=[6, 12, 24, 48],
)
KNN_K = [1, 3, 5]
LINEAR_GRID = dict(n_kc=[1000, 2000, 4000], wta_frac=[0.05, 0.10], n_inputs=[12, 24], C=[0.1, 1.0, 10.0])


def grid(d: dict) -> list[dict]:
    keys = list(d)
    return [dict(zip(keys, v)) for v in itertools.product(*d.values())]


def prepared(ds, seed):
    s = splits.within_period(ds, seed)
    sc = splits.fit_scaler(ds, s.train)
    return sc.transform(ds.X[s.train]), ds.y[s.train], sc.transform(ds.X[s.val]), ds.y[s.val]


def run(cfg: dict, seed: int, Xtr, ytr, Xva, yva) -> dict:
    clf = FlyHashClassifier(**cfg, random_state=seed).fit(Xtr, ytr)
    f1 = f1_score(yva, clf.predict(Xva), average="macro")
    return {**cfg, "seed": seed, "val_macro_f1": f1, "model_kb": clf.model_nbytes() / 1024}


def main() -> None:
    ds = data.load()
    folds = {s: prepared(ds, s) for s in SEEDS}

    jobs = []
    for enc in grid(ENCODER_GRID):
        jobs += [dict(head="prototype", **enc)]
        jobs += [dict(head="knn", n_neighbors=k, **enc) for k in KNN_K]
    jobs += [dict(head="linear", **cfg) for cfg in grid(LINEAR_GRID)]
    print(f"{len(jobs)} configs x {len(SEEDS)} seeds = {len(jobs) * len(SEEDS)} fits")

    t0 = time.time()
    rows = Parallel(n_jobs=-1)(delayed(run)(cfg, s, *folds[s]) for cfg in jobs for s in SEEDS)
    print(f"done in {time.time() - t0:.0f}s")

    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "phase2_tuning.csv", index=False)

    param_cols = ["head", "n_kc", "wta_frac", "n_inputs", "n_neighbors", "C"]
    agg = (df.fillna({"n_neighbors": -1, "C": -1})
             .groupby(param_cols, dropna=False)
             .agg(f1_mean=("val_macro_f1", "mean"), f1_std=("val_macro_f1", "std"),
                  model_kb=("model_kb", "mean"))
             .reset_index().sort_values("f1_mean", ascending=False))

    best = {}
    pd.set_option("display.width", 160)
    for head in ("knn", "prototype", "linear"):
        top = agg[agg["head"] == head].head(5)
        print(f"\nTop 5 — head={head}")
        print(top.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        r = top.iloc[0].to_dict()
        cfg = {"n_kc": int(r["n_kc"]), "wta_frac": float(r["wta_frac"]), "n_inputs": int(r["n_inputs"])}
        if head == "knn":
            cfg["n_neighbors"] = int(r["n_neighbors"])
        if head == "linear":
            cfg["C"] = float(r["C"])
        best[head] = {"params": cfg, "val_macro_f1_mean": round(r["f1_mean"], 4),
                      "val_macro_f1_std": round(r["f1_std"], 4), "model_kb": round(r["model_kb"], 1)}

    # Sensitivity: how much do the main encoder knobs matter? (prototype + knn heads)
    print("\nMean val macro-F1 by single knob (knn + prototype heads, all other knobs averaged):")
    sub = agg[agg["head"].isin(["knn", "prototype"])]
    for knob in ("n_kc", "wta_frac", "n_inputs"):
        print(f"  {knob:<12}", sub.groupby(knob)["f1_mean"].mean().round(3).to_dict())

    # One labelled reference point, NOT a Phase 3 baseline: plain 1-NN on Z-scored features.
    ref = [f1_score(yva, KNeighborsClassifier(1).fit(Xtr, ytr).predict(Xva), average="macro")
           for Xtr, ytr, Xva, yva in folds.values()]
    print(f"\nReference (raw Z-score 1-NN, same splits): val macro-F1 {np.mean(ref):.3f} ± {np.std(ref, ddof=1):.3f}")
    best["_reference_raw_1nn"] = {"val_macro_f1_mean": round(float(np.mean(ref)), 4)}

    with open(OUT / "flyhash_best.json", "w") as fh:
        json.dump(best, fh, indent=2)
    print(f"\nSaved {OUT.relative_to(data.PROJECT_ROOT)}/phase2_tuning.csv and flyhash_best.json")


if __name__ == "__main__":
    main()
