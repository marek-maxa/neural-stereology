#!/usr/bin/env python3

"""Generate (or resume / extend) a dataset from a JSON config; run from the repository root."""

import argparse
import logging
from pathlib import Path

from neural_stereology.dataset import generate_dataset, load_dataset_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="dataset config (JSON)")
    parser.add_argument("--output-root", type=Path, default=Path("data/datasets"), help="parent of the dataset directory")
    parser.add_argument("--n-samples", type=int, help="override n_samples of the config (e.g. a quick trial)")
    arguments = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    config = load_dataset_config(arguments.config)
    if arguments.n_samples is not None:
        config = type(config).from_dict({**config.to_dict(), "n_samples": arguments.n_samples})
    generate_dataset(config, arguments.output_root / config.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
