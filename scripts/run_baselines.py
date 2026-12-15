"""Phase 3: tune every model per seed on the within-period validation split.

The test split is not scored here; that is Phase 4.
Outputs: results/phase3_validation.csv (all runs), results/phase3_selected.json
(chosen hyperparameters per model and seed, input to Phase 4).
"""

from __future__ import annotations

import json
import time
import warnings

import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from flysar import data, splits
from flysar.evaluate import select, val_score
from flysar.models import MAIN_MODEL, MODELS

SEEDS = range(10)
OUT = data.PROJECT_ROOT / "results"


def job(ds, split, name, i, params, seed):
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t = time.perf_counter()
        f1 = val_score(ds, split, name, params, seed)
        dt = time.perf_counter() - t
    return dict(model=name, seed=seed, config=i, params=json.dumps(params), val_macro_f1=f1,
                seconds=dt, converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught))


def main() -> None:
    ds = data.load()
    sp = {s: splits.within_period(ds, s) for s in SEEDS}
    jobs = [(n, i, p, s) for n, m in MODELS.items() for i, p in enumerate(m.configs()) for s in SEEDS]
    print(f"{len(MODELS)} models, {len(jobs)} fits")
    t0 = time.time()
    df = pd.DataFrame(Parallel(n_jobs=-1)(delayed(job)(ds, sp[s], n, i, p, s) for n, i, p, s in jobs))
    print(f"done in {time.time() - t0:.0f}s; non-converged fits: "
          f"{df.loc[~df.converged, 'model'].value_counts().to_dict() or 0}")
    OUT.mkdir(exist_ok=True)
    df.drop(columns="seconds").to_csv(OUT / "phase3_validation.csv", index=False)

    chosen, rows = {}, []
    for name, spec in MODELS.items():
        chosen[name] = {}
        for s in SEEDS:
            g = df[(df.model == name) & (df.seed == s)].sort_values("config")
            params, f1 = select(spec.configs(), g.val_macro_f1.tolist())
            chosen[name][str(s)] = params
            rows.append(dict(model=name, seed=s, f1=f1))
    (OUT / "phase3_selected.json").write_text(json.dumps(chosen, indent=1))

    wide = pd.DataFrame(rows).pivot(index="seed", columns="model", values="f1")
    diff = wide.rsub(wide[MAIN_MODEL], axis=0)  # main model minus other, same split
    print(pd.DataFrame({"val_f1": wide.mean(), "std": wide.std(),
                        "main_minus_this": diff.mean(), "diff_std": diff.std(),
                        "main_wins": (diff > 0).sum(), "main_losses": (diff < 0).sum(),
                        "n_configs": {n: len(m.configs()) for n, m in MODELS.items()}})
          .sort_values("val_f1", ascending=False).round(4).to_string())


if __name__ == "__main__":
    main()
