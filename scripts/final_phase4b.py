"""Phase 4B final evaluation: scores the frozen choices once. No tuning here.

Task    train                          final test
drift   80% of batches 1-2             batches 7-10, mean of per-batch macro-F1
weak    stronger early samples         weakest 25% of early samples

Fixed before any final score was computed: every entry of
results/phase4b_selected.json, seeds 0-9; the main comparison is
"flyhash OPTIMIZED" against each other entry, paired by seed.
Refuses to run if the score file already exists.
Outputs: results/phase4b_final_scores.csv, results/phase4b_final_summary.csv
"""

from __future__ import annotations

import hashlib
import json
import warnings

import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from flysar import data, splits
from flysar.evaluate import macro_f1
from optimize_flyhash import FINAL_BATCHES, SPECS

OUT = data.PROJECT_ROOT / "results"
SCORES = OUT / "phase4b_final_scores.csv"
MAIN = "flyhash OPTIMIZED"
SEEDS = range(10)


def final_split(ds, task, seed):
    """(training rows, {group name: test rows})."""
    if task == "drift":
        s = splits.drift(ds, seed)
        return s.train, {f"b{b}": s.test_by_batch[b] for b in FINAL_BATCHES}
    s = splits.unseen_low_conc(ds, seed)
    return s.train, {"weak": s.test}


def job(ds, task, label, c, seed):
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        train, groups = final_split(ds, task, seed)
        m = SPECS[c["model"]].make(seed, c["params"], c["prep"]).fit(ds.X[train], ds.y[train])
        scores = {g: macro_f1(ds.y[r], m.predict(ds.X[r])) for g, r in groups.items()}
    bad = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    return [dict(task=task, entry=label, seed=seed, group=g, f1=f, nonconverged=bad)
            for g, f in scores.items()]


def main() -> None:
    if SCORES.exists():
        raise SystemExit(f"{SCORES} exists: the final evaluation is run once only")
    raw = (OUT / "phase4b_selected.json").read_bytes()
    print("selection sha256:", hashlib.sha256(raw).hexdigest())
    ds = data.load()
    jobs = [(t, k, c, s) for t, v in json.loads(raw).items() for k, c in v.items() for s in SEEDS]
    rows = Parallel(n_jobs=-1)(delayed(job)(ds, *j) for j in jobs)
    df = pd.DataFrame([r for batch in rows for r in batch])
    df.to_csv(SCORES, index=False)

    seed = df.groupby(["task", "entry", "seed"], sort=False).f1.mean()
    out = []
    for task in df.task.unique():
        w = seed[task].unstack("entry")
        for e in w:
            d = w[MAIN] - w[e]
            out.append(dict(task=task, entry=e, mean=w[e].mean(), std=w[e].std(),
                            main_minus_entry=d.mean(), wins=int((d > 0).sum()), losses=int((d < 0).sum())))
    tab = pd.DataFrame(out).sort_values(["task", "mean"], ascending=[True, False])
    tab.to_csv(OUT / "phase4b_final_summary.csv", index=False)
    print(tab.round(3).to_string(index=False))

    drift = df[df.task == "drift"].groupby(["entry", "group"]).f1.mean().unstack()
    print("\nDrift by batch\n" + drift[[f"b{b}" for b in FINAL_BATCHES]].round(3).to_string())
    print("\nnon-converged fits:", df.groupby(["task", "entry"]).nonconverged.sum().loc[lambda x: x > 0].to_dict())


if __name__ == "__main__":
    main()
