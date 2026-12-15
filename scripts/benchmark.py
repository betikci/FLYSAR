"""One entry point for the tables and figures.

    python scripts/benchmark.py          rebuild tables and figures from saved scores,
                                         re-measure efficiency
    python scripts/benchmark.py --full   also rerun the experiments first (overwrites
                                         results/; about an hour on 22 cores)

The one-shot final evaluation is skipped while its score file exists.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
RESULTS = SCRIPTS.parent / "results"
EXPERIMENTS = ["prepare_data", "tune_flyhash", "run_baselines", "run_experiments",
               "optimize_flyhash", "final_phase4b"]
REPORTS = ["report_phase4", "measure_efficiency", "plot_embeddings"]


def main() -> None:
    full = "--full" in sys.argv[1:]
    for name in (EXPERIMENTS if full else []) + REPORTS:
        if name == "final_phase4b" and (RESULTS / "phase4b_final_scores.csv").exists():
            print("== final_phase4b: skipped, already run once", flush=True)
            continue
        print(f"== {name}", flush=True)
        subprocess.run([sys.executable, str(SCRIPTS / f"{name}.py")], check=True)


if __name__ == "__main__":
    main()
