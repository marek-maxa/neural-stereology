#!/usr/bin/env python3

"""Train a network from a JSON config; run from the repository root with the ``nn`` dependency group."""

import argparse
import logging
from pathlib import Path

from neural_stereology.nn import load_train_config, train


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="training config (JSON)")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/runs"), help="parent of the run directory")
    arguments = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    config = load_train_config(arguments.config)
    train(config, arguments.output_root / config.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
