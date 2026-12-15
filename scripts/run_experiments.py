"""Phase 4: final test scores in four conditions. Test rows are scored once per
(model, seed) with hyperparameters chosen without them.

within    within-period test split; also split into weak / stronger samples
unseen_low  no weak samples in train/val; test on all weak samples
drift     train on batches 1-2, test on each of batches 3-10
few_shot  k samples per gas, tuned by 5-fold CV inside those samples only

Models are fitted on train only (validation rows are not added back).
Outputs: results/phase4_scores.csv, results/phase4_confusion.json
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from flysar import data, splits
from flysar.evaluate import cv_score, macro_f1, select, usable_configs, val_score
from flysar.models import MODELS

SEEDS = range(10)
FEW_SEEDS = range(30)
SHOTS = (5, 10, 25)
OUT = data.PROJECT_ROOT / "results"


def run(ds, low, cond, name, seed, k=None):
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if cond == "few_shot":
            s = splits.few_shot(ds, k, seed)
            cfgs = usable_configs(name, len(s.train) * 4 // 5)
            scores = [cv_score(ds, s.train, name, c, seed) for c in cfgs]
        else:
            s = {"within": splits.within_period, "unseen_low": splits.unseen_low_conc,
                 "drift": splits.drift}[cond](ds, seed)
            cfgs = MODELS[name].configs()
            scores = [val_score(ds, s, name, c, seed) for c in cfgs]
        params, tuned = select(cfgs, scores)
        pred = MODELS[name].make(seed, params).fit(ds.X[s.train], ds.y[s.train]).predict(ds.X[s.test])
    y = ds.y[s.test]
    groups = {"all": np.ones(len(y), bool)}
    if cond == "within":
        groups |= {"weak": low[s.test], "stronger": ~low[s.test]}
    if cond == "drift":
        groups |= {f"b{b}": ds.batch[s.test] == b for b in s.test_by_batch}
    if cond == "few_shot":
        groups = {f"k{k}": groups["all"]}
    base = dict(condition=cond, model=name, seed=seed, params=json.dumps(params), tuning_f1=tuned,
                nonconverged=sum(issubclass(w.category, ConvergenceWarning) for w in caught))
    rows = [dict(**base, group=g, n=int(m.sum()), f1=macro_f1(y[m], pred[m])) for g, m in groups.items()]
    cm = confusion_matrix(y, pred, labels=range(6)) if cond != "few_shot" else None
    return rows, (cond, name, cm)


def main() -> None:
    ds = data.load()
    low = splits.low_conc_mask(ds)
    jobs = [(c, n, s) for n in MODELS for c in ("within", "unseen_low", "drift") for s in SEEDS]
    jobs += [("few_shot", n, s, k) for n in MODELS for k in SHOTS for s in FEW_SEEDS]
    t = time.time()
    res = Parallel(n_jobs=-1)(delayed(run)(ds, low, *j) for j in jobs)
    print(f"{len(jobs)} tuned models in {time.time() - t:.0f}s")
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    df.to_csv(OUT / "phase4_scores.csv", index=False)
    cms = {}
    for _, (c, n, cm) in res:
        if cm is not None:
            cms.setdefault(c, {}).setdefault(n, np.zeros((6, 6), int))
            cms[c][n] += cm
    (OUT / "phase4_confusion.json").write_text(
        json.dumps({c: {n: m.tolist() for n, m in d.items()} for c, d in cms.items()}))
    print("non-converged fits:", df.drop_duplicates(["condition", "model", "seed", "params", "tuning_f1"])
          .groupby("model").nonconverged.sum().loc[lambda x: x > 0].to_dict())


if __name__ == "__main__":
    main()
