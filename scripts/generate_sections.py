"""Create one axis-aligned virtual section of a Neper tessellation; run from the repository root."""

import argparse
import sys
from pathlib import Path

from neural_stereology.sections import generate_section


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tess", required=True, type=Path, help="input 3D Neper .tess file")
    parser.add_argument("--axis", required=True, choices=("x", "y", "z"))
    parser.add_argument("--position", required=True, type=float, help="relative position, strictly inside (0, 1)")
    parser.add_argument("--resolution", type=int, default=256, help="square raster resolution in pixels")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/sections"), help="directory for PNG, NPZ, JSON"
    )
    parser.add_argument("--output-stem", help="common file name without extension")
    parser.add_argument(
        "--color-by", choices=("cell-id", "parent-id"), default="cell-id", help="debug coloring only, not EBSD/IPF"
    )
    arguments = parser.parse_args()

    try:
        result = generate_section(
            arguments.tess,
            arguments.output_dir,
            axis=arguments.axis,
            position=arguments.position,
            resolution=arguments.resolution,
            color_by=arguments.color_by,
            output_stem=arguments.output_stem,
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"Section generation failed: {error}", file=sys.stderr)
        return 1

    print(f"Generated {result.polygon_count} polygons.")
    print(f"Image: {result.image_path}\nData: {result.data_path}\nMetadata: {result.metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
