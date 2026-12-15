# FlyHash: a Drosophila-inspired gas classifier for e-nose data

FlyHash copies the fruit fly's smell circuit: it expands a sensor reading into many
sparse units and keeps only the most active ones. This project builds a 6-gas
classifier on it and measures how it compares with standard models.

The motivation is low-power smell sensing on search-and-rescue drones. This is a
**classification study only**. It makes no claim about detecting people.

## Summary

- On data from the same period, FlyHash reaches 0.971 macro-F1. That is 1.2
  points below the best model (raw k-NN, 0.983).
- On weak signals, sensor drift and few training samples, standard FlyHash did
  **not** meet its goals.
- Tuning FlyHash for this task improved it clearly, but a linear model without any
  hashing still did better on the final test.
- FlyHash is about 49 times faster than Random Forest at the same F1. A plain linear
  model is faster, smaller and more accurate than both.

## Task and method

| | |
|---|---|
| Input | one reading: 16 MOX sensors x 8 features = 128 values |
| Output | ethanol, ethylene, ammonia, acetaldehyde, acetone or toluene |
| Data | 13,910 samples in 10 batches over 36 months |
| Pipeline | preprocessing, FlyHash (128 to 2,000 units, winner-take-all), logistic regression |
| Metric | macro-F1, mean ± SD over seeds |

Compared with: linear, k-NN, PCA + k-NN, classic LSH, RBF SVM, Random Forest and a
small MLP. Splits are by batch and concentration, never random across time.
Batches 3-5 contain no toluene, so their scores cover five gases.

## Results

### Phase 4: standard FlyHash (settings chosen per seed on validation data)

| Model | Same period | Weak, seen in training | Weak, never seen | Drift (batches 3-10) | 10 samples per gas |
|---|---|---|---|---|---|
| **FlyHash + linear** | 0.971 ± 0.010 | 0.917 ± 0.036 | 0.496 ± 0.101 | 0.517 ± 0.039 | 0.869 ± 0.044 |
| FlyHash + k-NN | 0.970 ± 0.011 | 0.909 ± 0.041 | 0.546 ± 0.083 | 0.482 ± 0.016 | 0.854 ± 0.044 |
| Linear, no hashing | 0.979 ± 0.009 | 0.970 ± 0.025 | 0.789 ± 0.042 | 0.632 ± 0.017 | 0.915 ± 0.041 |
| SVM (RBF) | 0.981 ± 0.011 | 0.972 ± 0.033 | 0.548 ± 0.068 | 0.551 ± 0.069 | 0.898 ± 0.035 |
| MLP | 0.974 ± 0.009 | 0.929 ± 0.042 | 0.680 ± 0.037 | 0.592 ± 0.030 | 0.901 ± 0.029 |
| LSH 2000 + linear | 0.974 ± 0.008 | 0.932 ± 0.029 | 0.538 ± 0.065 | 0.573 ± 0.031 | 0.890 ± 0.035 |
| Random Forest | 0.971 ± 0.009 | 0.932 ± 0.031 | 0.364 ± 0.056 | 0.513 ± 0.018 | 0.797 ± 0.048 |
| Raw k-NN | 0.983 ± 0.007 | 0.950 ± 0.031 | 0.497 ± 0.014 | 0.550 ± 0.014 | 0.853 ± 0.038 |

"Weak" means the lowest 25% of concentrations for each gas. All models:
[`results/phase4_summary.csv`](results/phase4_summary.csv).

![Macro-F1 on later batches](results/figures/drift.png)
![Macro-F1 by signal strength](results/figures/weak_signal.png)
![Macro-F1 by number of training samples](results/figures/few_shot.png)
![Confusion matrices of FlyHash + linear](results/figures/confusion.png)

### Phase 4B: optimised FlyHash

Preprocessing, wiring, output type, size and sparsity were searched on development
data only (drift: batches 3-6; weak signal: a stand-in cut from the stronger
samples). Rivals were given the same preprocessing options. The chosen settings were
then scored once on the final data.

| Model | Drift (batches 7-10) | Weak, never seen |
|---|---|---|
| Standard FlyHash | 0.367 ± 0.033 | 0.489 ± 0.070 |
| **Optimised FlyHash** | **0.438 ± 0.032** | **0.800 ± 0.018** |
| Linear, no hashing | 0.467 ± 0.018 | 0.832 ± 0.020 |
| Raw k-NN | 0.332 ± 0.013 | 0.831 ± 0.012 |
| MLP | 0.428 ± 0.034 | 0.793 ± 0.010 |
| LSH + linear | 0.381 ± 0.029 | 0.804 ± 0.010 |
| SVM (RBF) | 0.357 ± 0.029 | 0.785 ± 0.030 |
| Random Forest | 0.340 ± 0.023 | 0.657 ± 0.021 |

Optimised FlyHash beat standard FlyHash on all 10 seeds in both tasks. It lost to the
linear model on 9 of 10. Its lead on the drift development data did not carry over
to the final data. These numbers are not comparable with the Phase 4 drift column,
which averages batches 3-10.

### Phase 5: size and speed

Measured on an Intel Core Ultra 7 155H, one core, one sample per call, 1,000 calls
per model, preprocessing included. Models were trained on 1,013 samples.

| Model | Same-period F1 | Size (KB, pickle) | Median ms per sample |
|---|---|---|---|
| Linear, no hashing | 0.979 | 10 | 0.17 |
| SVM (RBF) | 0.981 | 160 | 0.17 |
| **FlyHash + linear** | 0.971 | 1,051 (78 bit-packed*) | 0.20 |
| LSH 2000 + linear | 0.974 | 1,051 | 0.20 |
| MLP | 0.974 | 191 | 0.21 |
| Raw k-NN | 0.983 | 1,025 | 0.36 |
| FlyHash + k-NN | 0.970 | 2,991 (280 bit-packed*) | 0.51 |
| Random Forest | 0.971 | 1,627 | 9.71 |

\* A calculated lower bound for FlyHash. The code does not store the model this way,
and the figure leaves out the scaler's statistics. It must not be compared with the
pickle sizes of other models.

The goal "smaller and faster than Random Forest at similar F1" is **met**. Against
the other models FlyHash has no size or speed advantage as implemented. The times
include Python and scikit-learn overhead, so they do not predict speed on a
microcontroller. All rows: [`results/phase5_efficiency.csv`](results/phase5_efficiency.csv).

![Model size and time per sample](results/figures/efficiency.png)

### What FlyHash codes look like

![t-SNE of raw features and FlyHash codes](results/figures/tsne.png)

By eye, FlyHash codes keep much the same grouping as the z-scored features. This
picture is an illustration, not evidence of accuracy.

## Goals

The goals were fixed before the experiments.

| Goal | Result |
|---|---|
| Same-period F1 about 5 points from the best SVM or Random Forest | met |
| Smaller loss on weak signals than the rivals | not met |
| Drift curve equal to or better than the rivals | not met |
| Higher F1 than the rivals with 10 samples per gas | not met |
| Smaller and faster than Random Forest at similar F1 | met |

## Limitations

- The data are pure gases measured in a laboratory. There are no human or casualty
  odours.
- Drone conditions are not modelled: rotor airflow, intermittent plumes, and the
  seconds that sensors need to respond and recover.
- A real search-and-rescue system would need field data, human VOC markers and tests
  against unknown background odours.
- Batches 7-10 had already been scored in Phase 4 before the Phase 4B final test, so
  that test is not completely untouched.
- The SD across seeds shows variation from splits and random projections, not from
  new data.
- Optimised FlyHash had a much larger search than any rival.
- The planned extra analysis with synthetic Gaussian noise was not done, and the
  weak-signal figure has three groups rather than a concentration curve.
- Nothing was measured on a Raspberry Pi or a microcontroller.
- The work has had no independent review.

## Reproduce

1. Download the dataset from
   [UCI id 270](https://archive.ics.uci.edu/dataset/270/gas+sensor+array+drift+dataset+at+different+concentrations)
   and put `batch1.dat` to `batch10.dat` in `data/raw/drift_conc/`.
2. Install and test:

```bash
uv sync
uv run pytest
```

3. Rebuild the figures from the saved scores and re-measure speed:

```bash
uv run python scripts/benchmark.py
```

`--full` reruns the experiments first and overwrites `results/`. The one-shot final
test is skipped while `results/phase4b_final_scores.csv` exists. Timings change
from run to run and between machines.

| Script | Step |
|---|---|
| `prepare_data.py` | load and check the data |
| `tune_flyhash.py` | Phase 2: FlyHash design choice |
| `run_baselines.py` | Phase 3: rival models |
| `run_experiments.py`, `report_phase4.py` | Phase 4: experiments, tables, figures |
| `optimize_flyhash.py`, `final_phase4b.py` | Phase 4B: search and final test |
| `measure_efficiency.py` | Phase 5: size and speed |
| `plot_embeddings.py` | Phase 6: t-SNE |

The full work plan (in Turkish) is in [`docs/`](docs/).

## References

- Dasgupta, S., Stevens, C. F., & Navlakha, S. (2017). A neural algorithm for a
  fundamental computing problem. *Science*, 358, 793-796.
  [doi:10.1126/science.aam9868](https://doi.org/10.1126/science.aam9868)
- Vergara, A. (2012). Gas Sensor Array Drift Dataset at Different Concentrations.
  UCI Machine Learning Repository.
  [doi:10.24432/C5MK6M](https://doi.org/10.24432/C5MK6M)

The UCI page lists the dataset as CC BY 4.0 and also says it is for research use
only, with commercial use excluded. Check those terms before any commercial use.
The data are not included in this repository.
