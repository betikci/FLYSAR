"""Phase 5: model size and single-sample inference time on one machine, one core.

Every model is fitted on the within-period training rows of seeds 0-9 with the
settings already chosen for that seed (phase3_selected.json). The two optimised
FlyHash settings from phase4b_selected.json are fitted on the same rows; they are
timed only, no new accuracy score is computed.

time  one predict() call on one raw sample, preprocessing included;
      100 calls per seed = 1,000 calls per model
size  pickle_kb: the fitted scikit-learn pipeline as this code stores it
      compact_kb: FlyHash only, bit-packed lower bound (not implemented, and
      without the scaler's statistics)

Outputs: results/phase5_efficiency.csv, results/figures/efficiency.png
"""

from __future__ import annotations

import json
import os
import pickle
import platform
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from flysar import data, splits
from flysar.models import MAIN_MODEL, MODELS
from optimize_flyhash import SPECS
from report_phase4 import FIG, GRID, INK, MUTED

OUT = data.PROJECT_ROOT / "results"
SEEDS = range(10)
CALLS_PER_SEED = 100


def pin_to_fastest_core() -> int:
    def mhz(c):
        f = Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")
        return int(f.read_text()) if f.exists() else 0
    core = max(sorted(os.sched_getaffinity(0)), key=mhz)
    os.sched_setaffinity(0, {core})
    return core


def measure(model, X, rng):
    model.predict(X[:1])                       # warm-up
    ms = []
    for i in rng.integers(len(X), size=CALLS_PER_SEED):
        x = X[i:i + 1]
        t = time.perf_counter()
        model.predict(x)
        ms.append((time.perf_counter() - t) * 1000)
    return ms


def plot(tab: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), dpi=150)
    for ax, col, title in ((axes[0], "pickle_kb", "Model size (KB, pickle)"),
                           (axes[1], "ms_median", "Time per sample (ms, median)")):
        t = tab.sort_values(col, ascending=False)
        y = np.arange(len(t))
        color = ["#257de0" if m.startswith("flyhash") else "#8a8a8a" for m in t.model]
        ax.scatter(t[col], y, s=64, c=color, zorder=3, edgecolors="white", linewidths=1)
        for yi, v in zip(y, t[col]):
            ax.annotate(f"{v:,.0f}" if v >= 100 else f"{v:.2g}", (v, yi), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=7, color=MUTED)
        ax.set_yticks(y, t.model, fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(t[col].min() / 1.5, t[col].max() * 3.5)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, which="both")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    fig.text(0.01, 0.005, "Blue: FlyHash variants. Log scales. One CPU core.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "efficiency.png")
    plt.close(fig)


def main() -> None:
    core = pin_to_fastest_core()
    ds = data.load()
    p3 = json.loads((OUT / "phase3_selected.json").read_text())
    p4b = json.loads((OUT / "phase4b_selected.json").read_text())
    entries = [(n, lambda s, n=n: MODELS[n].make(s, p3[n][str(s)])) for n in MODELS]
    for task in ("drift", "weak"):
        c = p4b[task]["flyhash OPTIMIZED"]
        entries.append((f"flyhash optimised ({task})",
                        lambda s, c=c: SPECS["flyhash"].make(s, c["params"], c["prep"])))

    scores = pd.read_csv(OUT / "phase4_scores.csv")
    f1 = scores[(scores.condition == "within") & (scores.group == "all")].groupby("model").f1.mean()
    rows = []
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, make in entries:
            rng = np.random.default_rng(0)
            ms, sizes, compact = [], [], []
            for seed in SEEDS:
                s = splits.within_period(ds, seed)
                m = make(seed).fit(ds.X[s.train], ds.y[s.train])
                sizes.append(len(pickle.dumps(m)) / 1024)
                if name.startswith("flyhash"):
                    compact.append(m[-1].model_nbytes() / 1024)
                ms += measure(m, ds.X[s.test], rng)
            rows.append(dict(model=name, within_f1=round(f1[name], 3) if name in f1 else np.nan,
                             pickle_kb=np.mean(sizes), compact_kb=np.mean(compact) if compact else np.nan,
                             ms_median=np.median(ms), ms_mean=np.mean(ms), ms_p95=np.percentile(ms, 95),
                             n_train=len(s.train)))
            print(f"{name}: done", flush=True)
    tab = pd.DataFrame(rows).sort_values("ms_median")
    tab.to_csv(OUT / "phase5_efficiency.csv", index=False, float_format="%.4g")
    print(tab.to_string(index=False))
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    print(f"\n{cpu}; core {core}; {platform.platform()}; Python {platform.python_version()}; "
          f"main model: {MAIN_MODEL}")
    plot(tab)


if __name__ == "__main__":
    main()
