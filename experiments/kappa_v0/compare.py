"""Compare network predictions of kappa with the maximum likelihood baselines on the test split.

Inputs: the table written by ``mle_baseline.py`` and ``predictions_test.csv`` of one or more
training runs.  Bias and RMSE are reported per band of the true kappa, because an estimator
trained with a squared loss on a bounded range is pulled towards the middle of the range:
its average error alone can look better than the unbiased maximum likelihood estimate.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from neural_stereology.inputs import cramer_rao_std


def load_estimates(baseline: Path, runs: list[Path]) -> tuple[pd.DataFrame, list[str]]:
    table = pd.read_csv(baseline).rename(
        columns={"kappa_per_grain": "MLE per-grain", "kappa_per_pixel": "MLE per-pixel"}
    )
    methods = ["MLE per-grain", "MLE per-pixel"]
    for run in runs:
        predictions = pd.read_csv(run / "predictions_test.csv")[["index", "section", "kappa_predicted"]]
        table = table.merge(
            predictions.rename(columns={"kappa_predicted": run.name}), on=["index", "section"], validate="1:1"
        )
        methods.append(run.name)
    return table, methods


def errors_by_band(table: pd.DataFrame, methods: list[str], bin_width: float) -> pd.DataFrame:
    rows = []
    bands = (table["kappa"] // bin_width) * bin_width
    for low, band in table.groupby(bands):
        row = {"kappa": low + bin_width / 2, "n": len(band)}
        for method in methods:
            error = band[method] - band["kappa"]
            row[f"{method} bias"], row[f"{method} rmse"] = error.mean(), np.sqrt((error**2).mean())
        if "n_grains" in band:
            row["Cramér–Rao"] = cramer_rao_std(low + bin_width / 2, round(band["n_grains"].mean()))
        rows.append(row)
    return pd.DataFrame(rows)


def plot(bands: pd.DataFrame, methods: list[str], path: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for method in methods:
        left.plot(bands["kappa"], bands[f"{method} rmse"], marker="o", label=method)
        right.plot(bands["kappa"], bands[f"{method} bias"], marker="o", label=method)
    left.plot(bands["kappa"], bands["Cramér–Rao"], color="black", linestyle="--", label="Cramér–Rao bound")
    right.axhline(0.0, color="black", linewidth=0.8)
    left.set(xlabel="true kappa", ylabel="RMSE of the estimate", title="Error from one section")
    right.set(xlabel="true kappa", ylabel="bias of the estimate", title="Bias")
    left.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path, help="run directories (outputs/runs/<name>)")
    parser.add_argument("--baseline", type=Path, default=Path("outputs/experiments/kappa_v0/mle_baseline_test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/kappa_v0"))
    parser.add_argument("--bin-width", type=float, default=5.0)
    arguments = parser.parse_args()

    table, methods = load_estimates(arguments.baseline, arguments.runs)
    bands = errors_by_band(table, methods, arguments.bin_width)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    bands.to_csv(arguments.output_dir / "comparison_by_kappa.csv", index=False)
    plot(bands, methods, arguments.output_dir / "comparison_by_kappa.png")

    pd.set_option("display.width", 250)
    print(bands.round(2).to_string(index=False))
    # One estimate per section, and the mean over all sections of a structure.
    per_structure = table.groupby("index")[["kappa", *methods]].mean()
    overall = pd.DataFrame(
        {
            "RMSE one section": [np.sqrt(((table[m] - table["kappa"]) ** 2).mean()) for m in methods],
            "RMSE structure mean": [
                np.sqrt(((per_structure[m] - per_structure["kappa"]) ** 2).mean()) for m in methods
            ],
        },
        index=methods,
    )
    print("\n" + overall.round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
