"""Tables and figures from results/phase4_scores.csv."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from flysar import data
from flysar.models import MAIN_MODEL

OUT = data.PROJECT_ROOT / "results"
FIG = OUT / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Fixed in advance: main model, strongest Phase 3 rival, no-hash control, direct hash rival.
SERIES = {"flyhash_linear": ("FlyHash + linear", "#257de0", "o"),
          "svm_rbf": ("SVM (RBF)", "#f47230", "s"),
          "raw_linear": ("Linear, no hashing", "#00b894", "^"),
          "lsh2000_linear": ("LSH 2000 + linear", "#f2a600", "D")}


def style(ax, title, xlabel):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel("Test macro-F1", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def lines(ax, df, groups, labels):
    for i, (m, (name, col, mk)) in enumerate(SERIES.items()):
        g = df[df.model == m].groupby("group").f1
        x = np.arange(len(groups)) + (i - 1.5) * 0.06
        ax.errorbar(x, g.mean()[groups], g.std()[groups], color=col, marker=mk, ms=7, lw=2,
                    elinewidth=1, mec="white", mew=1, label=name)
    ax.set_xticks(range(len(groups)), labels)


def main() -> None:
    df = pd.read_csv(OUT / "phase4_scores.csv")
    df["test"] = df.condition + ":" + df.group
    order = ["within:all", "within:stronger", "within:weak", "unseen_low:all", "drift:mean3-10",
             "few_shot:k5", "few_shot:k10", "few_shot:k25"]
    # Drift headline = unweighted mean of the 8 batch scores, so batch 7 and 10 do not dominate.
    per = df[(df.condition == "drift") & (df.group != "all")]
    mean = per.groupby(["model", "seed"], as_index=False).f1.mean().assign(test="drift:mean3-10")
    allr = pd.concat([df, mean])
    tab = allr.pivot_table(index="model", columns="test", values="f1", aggfunc=["mean", "std"])
    txt = tab["mean"][order].map("{:.3f}".format) + " ± " + tab["std"][order].map("{:.3f}".format)
    txt = txt.loc[tab["mean"].sort_values("drift:mean3-10", ascending=False).index]
    txt.to_csv(OUT / "phase4_summary.csv")
    pd.set_option("display.width", 250)
    print(txt.to_string())

    print(f"\n{MAIN_MODEL} minus other, paired by seed: mean (wins/losses)")
    res = {}
    for t in order:
        w = allr[allr.test == t].pivot(index="seed", columns="model", values="f1")
        d = w.rsub(w[MAIN_MODEL], axis=0).drop(columns=MAIN_MODEL)
        res[t] = {m: f"{d[m].mean():+.3f} ({(d[m] > 0).sum()}/{(d[m] < 0).sum()})" for m in d}
    print(pd.DataFrame(res).to_string())

    batches = [f"b{b}" for b in range(3, 11)]
    print("\nDrift by batch (mean test macro-F1)")
    print(per.pivot_table(index="model", columns="group", values="f1")[batches].round(3).to_string())

    FIG.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=150)
    lines(ax, per, batches, [f"{b}\n(m {data.BATCH_MONTHS[b]})" for b in range(3, 11)])
    style(ax, "Macro-F1 on later batches after training on batches 1-2", "Test batch (months)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncols=4, fontsize=8, loc="lower left", labelcolor=INK)
    fig.text(0.01, 0.005, "Mean ± SD over 10 seeds. Batches 3-5 contain no toluene.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(FIG / "drift.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
    lines(ax, df[df.condition == "few_shot"], ["k5", "k10", "k25"], ["5", "10", "25"])
    style(ax, "Macro-F1 by number of training samples per gas", "Training samples per gas")
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.text(0.01, 0.005, "Mean ± SD over 30 draws. Axis does not start at zero.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(FIG / "few_shot.png"); plt.close(fig)

    weak = pd.concat([
        df[(df.condition == "within") & (df.group == g)].assign(group=g) for g in ("stronger", "weak")
    ] + [df[(df.condition == "unseen_low") & (df.group == "all")].assign(group="unseen")])
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
    lines(ax, weak, ["stronger", "weak", "unseen"],
          ["Stronger samples", "Weakest 25%\n(seen in training)", "Weakest 25%\n(never seen)"])
    style(ax, "Macro-F1 by signal strength", "Test samples")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    fig.text(0.01, 0.005, "Mean ± SD over 10 seeds. Three test groups, not a continuous concentration curve.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(FIG / "weak_signal.png"); plt.close(fig)

    cms = json.loads((OUT / "phase4_confusion.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), dpi=150)
    for ax, (c, title) in zip(axes, [("within", "Same period"), ("drift", "Batches 3-10 (drift)")]):
        cm = np.array(cms[c][MAIN_MODEL], float)
        cm /= cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(6, 6):
            if cm[i, j] >= 0.005:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 0.55 else INK)
        ax.set_xticks(range(6), data.GAS_NAMES, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(6), data.GAS_NAMES, fontsize=8)
        ax.set_title(f"FlyHash + linear: {title}", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Predicted", color=MUTED); ax.set_ylabel("True (rows sum to 1)", color=MUTED)
        ax.tick_params(length=0); ax.spines[:].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "confusion.png"); plt.close(fig)


if __name__ == "__main__":
    main()
