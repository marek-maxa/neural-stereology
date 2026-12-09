#!/usr/bin/env python3

"""Reference estimates of kappa from single sections: maximum likelihood from the tilt.

Two variants per section, both from the true orientations (no network involved):

* per-grain: one tilt value per grain visible in the section.  This is the maximum
  likelihood estimate of the texture model and the one the Cramér–Rao bound refers to.
  It needs the grains, which are known here but would require a segmentation of a real map.
* per-pixel: the tilt of every pixel, i.e. grains weighted by their section area.  This is
  what can be computed on a real map directly.

Diagnostic use only: the per-grain variant is the yardstick for the network on synthetic
data; estimates on real maps must use the per-pixel variant.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from neural_stereology.dataset import DatasetStore
from neural_stereology.inputs import cramer_rao_std, estimate_kappa, tilt


def section_estimates(store: DatasetStore, split: str) -> pd.DataFrame:
    manifest = store.read_manifest()
    rows = []
    for index in tqdm(manifest.loc[manifest["split"] == split, "index"], desc=f"MLE ({split})"):
        sample = store.read_sample(int(index))
        cell_tilt = tilt(sample.orientations)
        geometry = sample.geometry
        for section, cell_index in enumerate(geometry.cell_index):
            grains = np.unique(cell_index)
            rows.append(
                {
                    "index": sample.index,
                    "section": section,
                    "axis": geometry.axes[section],
                    "position": geometry.positions[section],
                    "kappa": sample.parameters["kappa"],
                    "n_grains": len(grains),
                    "kappa_per_grain": estimate_kappa(cell_tilt[grains]),
                    "kappa_per_pixel": estimate_kappa(cell_tilt[cell_index.ravel()]),
                }
            )
    return pd.DataFrame(rows)


def summarize(estimates: pd.DataFrame, bin_width: float = 10.0) -> pd.DataFrame:
    """Bias and RMSE per band of the true kappa, next to the Cramér–Rao bound at the band centre."""
    bands = (estimates["kappa"] // bin_width) * bin_width
    rows = []
    for low, band in estimates.groupby(bands):
        row = {"kappa": f"{low:.0f}-{low + bin_width:.0f}", "sections": len(band)}
        for variant in ("per_grain", "per_pixel"):
            error = band[f"kappa_{variant}"] - band["kappa"]
            row[f"{variant}_bias"] = error.mean()
            row[f"{variant}_rmse"] = np.sqrt((error**2).mean())
        row["cramer_rao"] = cramer_rao_std(low + bin_width / 2, round(band["n_grains"].mean()))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/kappa_v0"))
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/kappa_v0"))
    arguments = parser.parse_args()

    estimates = section_estimates(DatasetStore(arguments.dataset), arguments.split)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    path = arguments.output_dir / f"mle_baseline_{arguments.split}.csv"
    estimates.to_csv(path, index=False)
    print(summarize(estimates).round(2).to_string(index=False))
    print(f"Estimates per section: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
