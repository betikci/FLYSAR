"""Phase 4B search. Uses DEVELOPMENT data only; final rows are blanked to NaN.

Task   train                         development            final (not used here)
drift  80% of batches 1-2            batches 3-6            batches 7-10
weak   stronger early samples        weakest 25% of those   weakest 25% of early samples

Development and final rows are the same for every seed and never overlap, so it is
safe to pool seeds when choosing a config (unlike the within-period splits).

Stage 1: full grid at 2000 cells, 3 seeds. Stage 2: best 8 encoders per task,
1000-8000 cells, 10 seeds. Rivals: own grid x every preprocessing, 10 seeds.
Outputs: results/phase4b_dev.csv, results/phase4b_selected.json
"""

from __future__ import annotations

import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from flysar import data, splits
from flysar.evaluate import macro_f1
from flysar.lsh import SignLSH
from flysar.models import MODELS, ModelSpec, _logreg
from flysar.preprocess import PREPS
from flysar.flyhash import FlyHashClassifier

OUT = data.PROJECT_ROOT / "results"
DEV_BATCHES, FINAL_BATCHES = (3, 4, 5, 6), (7, 8, 9, 10)
TASKS = ("drift", "weak")
CS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

FLY = ModelSpec(lambda s, **p: [FlyHashClassifier(head="linear", random_state=s, **p)], {})
RIVALS = {
    "raw_linear": ModelSpec(MODELS["raw_linear"].build, dict(C=[1e-4, *CS, 1000.0])),
    "lsh_linear": ModelSpec(lambda s, n_bits, C: [SignLSH(n_bits, s), _logreg(C)],
                            dict(n_bits=[1000, 2000, 4000, 8000], C=CS)),
    **{n: MODELS[n] for n in ("svm_rbf", "random_forest", "mlp", "raw_knn")},
}
SPECS = {"flyhash": FLY, **RIVALS}


def dev_score(ds, task, seed, model, prep, params) -> float:
    if task == "drift":
        tr = splits.drift(ds, seed).train
        groups = [np.flatnonzero(ds.batch == b) for b in DEV_BATCHES]
    else:
        s = splits.pseudo_low_conc(ds, seed)
        tr, groups = s.train, [s.val]
    m = SPECS[model].make(seed, params, prep).fit(ds.X[tr], ds.y[tr])
    return float(np.mean([macro_f1(ds.y[g], m.predict(ds.X[g])) for g in groups]))


def blank_final(ds, task):
    """Any accidental use of final rows would raise on NaN input."""
    X = ds.X.copy()
    X[np.isin(ds.batch, FINAL_BATCHES)] = np.nan
    if task == "weak":
        X[splits.low_conc_mask(ds)] = np.nan
    return data.GasDataset(X, ds.y, ds.conc, ds.batch)


def job(ds, stage, task, seed, model, prep, params):
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f1 = dev_score(ds, task, seed, model, prep, params)
    return dict(stage=stage, task=task, seed=seed, model=model, prep=prep,
                params=json.dumps(params), dev_f1=f1)


def run(dss, jobs, label):
    t = time.time()
    r = Parallel(n_jobs=-1, batch_size=8)(delayed(job)(dss[j[1]], *j) for j in jobs)
    print(f"{label}: {len(jobs)} fits in {time.time() - t:.0f}s", flush=True)
    return pd.DataFrame(r)


def rank(df):
    return (df.groupby(["task", "model", "prep", "params"], sort=False).dev_f1.agg(["mean", "std"])
            .reset_index().sort_values("mean", ascending=False, kind="stable"))


def main() -> None:
    full = data.load()
    dss = {t: blank_final(full, t) for t in TASKS}
    g = dict(wiring=["sum", "signed", "sensor"], output=["binary", "value", "excess"],
             wta_frac=[0.05, 0.1, 0.2, 0.3], n_inputs=[3, 6, 12], n_kc=[2000], C=CS)
    cfgs = [dict(zip(g, v)) for v in itertools.product(*g.values())]
    s1 = run(dss, [(1, t, s, "flyhash", p, c) for c in cfgs for p in PREPS for t in TASKS for s in range(3)],
             "stage 1")
    r1 = rank(s1)

    jobs = []
    for t in TASKS:
        enc, seen = [], set()
        for _, r in r1[r1.task == t].iterrows():
            c = json.loads(r.params)
            key = (r.prep, *[c[k] for k in ("wiring", "output", "wta_frac", "n_inputs")])
            if key not in seen:
                seen.add(key); enc.append((r.prep, c))
            if len(enc) == 8:
                break
        jobs += [(2, t, s, "flyhash", p, {**c, "n_kc": m, "C": C}) for p, c in enc
                 for m in (1000, 2000, 4000, 8000) for C in CS for s in range(10)]
    s2 = run(dss, jobs, "stage 2")
    rv = run(dss, [(2, t, s, n, p, c) for n, m in RIVALS.items() for c in m.configs()
                   for p in PREPS for t in TASKS for s in range(10)], "rivals")
    pd.concat([s1, s2, rv]).to_csv(OUT / "phase4b_dev.csv", index=False)

    # Ablation rows: best stage-1 config under a restriction; same search budget rules.
    r1 = r1.join(pd.json_normalize(r1.params.map(json.loads)).set_index(r1.index))
    std = (r1.prep == "z", r1.wiring == "sum", r1.output == "binary")
    restrict = {"standard": std[0] & std[1] & std[2], "+prep": std[1] & std[2],
                "+wiring": std[0] & std[2], "+output": std[0] & std[1],
                "+prep+wiring": std[2], "+prep+output": std[1], "+wiring+output": std[0]}
    r2, selected = rank(pd.concat([s2, rv])), {}
    for t in TASKS:
        selected[t] = {}
        for label, mask in restrict.items():
            b = r1[mask & (r1.task == t)].iloc[0]
            selected[t][f"flyhash {label}"] = dict(model="flyhash", prep=b.prep, params=json.loads(b.params),
                                                   dev_f1=round(b["mean"], 4))
        for n in SPECS:
            b = r2[(r2.task == t) & (r2.model == n)].iloc[0]
            selected[t]["flyhash OPTIMIZED" if n == "flyhash" else n] = dict(
                model=n, prep=b.prep, params=json.loads(b.params), dev_f1=round(b["mean"], 4))
        print(f"\n== {t}: selected on development data")
        for k, v in selected[t].items():
            print(f"  {k:<26} {v['dev_f1']:.3f}  prep={v['prep']:<8} {v['params']}")
        sub = r1[r1.task == t]
        for knob in ("prep", "wiring", "output", "wta_frac", "n_inputs"):
            print(f"  best dev F1 by {knob}:", sub.groupby(knob)["mean"].max().round(3).to_dict())
    (OUT / "phase4b_selected.json").write_text(json.dumps(selected, indent=1))


if __name__ == "__main__":
    main()
