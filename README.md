# neural-stereology

Research codebase for inverse stereology from 2D sections.

## Project Aim

The long-term goal of the project is to infer properties of a 3D polycrystalline microstructure from observations in planar sections.

The working idea is:

- define a parametric model of a random 3D microstructure with orientations and defects
- generate a large dataset of synthetic 3D microstructures with systematic parameter variation
- obtain virtual 2D images by slicing these 3D structures
- compute a feature vector from the 2D sections
- train a neural network on 2D data with known 3D model parameters
- use the trained model to fit real 2D observations to the underlying 3D model

## Current Status

The currently implemented part of the repository is the 3D structure-generation component.

## Repository Structure

- `src/lamella/` — synthetic 3D structure generation (inherited generator, run as a script)
- `src/neural_stereology/` — installable package with the new pipeline stages (currently `sections`, `ebsd`, `inputs`, `dataset`)
- `scripts/` — thin command-line entry points
- `configs/` — versioned JSON run configurations
- `notebooks/` — exploratory JupyterLab notebooks (outputs stripped on commit)
- `tests/` — fast sanity and unit tests
- `pyproject.toml` — Python environment and dependency definition
- `README.md` — project overview

## Environment

The project uses `uv` for dependency and virtual-environment management.

```bash
uv sync --python 3.12
```

### External dependencies

The 3D structure generator also needs tools outside the Python environment:

| Tool | Needed for | Notes |
|---|---|---|
| [Neper](https://neper.info) | 3D generation (`src/lamella`), visualization | must be on `PATH`; tested with 4.10.2 built from source |
| Feret tools (`src/lamella/cpp/`) | 3D generation | prebuilt Linux x86-64 binaries (glibc 2.38+); rebuild otherwise |
| [voro++](https://github.com/chr1shr/voro) | rebuilding the Feret tools only | not needed at runtime |
| POV-Ray | rendering images | optional |

Sectioning (`neural_stereology.sections`) needs none of them.

If the prebuilt Feret binaries do not run on your system, install voro++ and rebuild them:

```bash
make -C src/lamella/cpp                          # voro++ installed under /usr/local
make -C src/lamella/cpp VORO_PREFIX=/opt/voro++  # custom prefix
```

The test suite checks that a fresh build reproduces the committed binaries (skipped without voro++).

## Development Checks

Install the development tools and enable the local pre-commit hooks:

```bash
uv sync --group dev --python 3.12
uv run pre-commit install
```

The hooks run critical Ruff checks and a small, fast sanity-test suite. They do not run the
full structure generation or external Neper computations. Run the same checks manually with:

```bash
uv run --group dev pytest -q
uv run pre-commit run --all-files
```

## Current Usage

The currently available workflow is run from the repository root:

Prepare these runtime inputs in `src/lamella/` or adjust the paths in `src/lamella/model/config.json`:

- `tessellation`
- `inner_cells`
- `orientation`
- `model/NiTi_pm3m.cif`
- `model/NiTiB19p.cif`

The NiTi CIF files are part of the repository. The tessellation, inner-cell list, and orientation sample
must be supplied for each run.

Then run the generator:

```bash
uv run --directory src/lamella python main.py --config ./model/config.json
```

The generator now reports progress for the main workflow stages and for active-cell lamella growth, including elapsed time and an ETA estimate.

Parallel lamella growth can be configured in `src/lamella/model/config.json`:

- `parallel_workers: 0` uses all available CPU cores
- `progress_report_interval` controls how often active-cell progress is logged
- `log_level` controls console and file verbosity

These settings can also be overridden from the command line:

```bash
uv run --directory src/lamella python main.py --config ./model/config.json --workers 8 --progress-interval 10
```

## Visualization

The generated tessellation can be visualized from:

- `src/lamella/data/2scale.tess`

Example:

```bash
neper -V src/lamella/data/2scale.tess -print img
```

For image rendering, POV-Ray is required.

A helper script is also available:

```bash
uv run python scripts/visualize_tess.py --tess src/lamella/data/2scale.tess --output-stem src/lamella/visualization/2scale
```

The helper can also color the final multiscale tessellation by the simulated twinning propensity
stored in `src/lamella/data/results.json`:

```bash
uv run python scripts/visualize_tess.py \
  --tess src/lamella/data/2scale.tess \
  --output-stem src/lamella/visualization/2scale-propensity \
  --color-by propensity
```

The propensity render uses a blue-white-red color map by default and removes temporary helper files after the image is created.
Pass `--keep-temp` if you want to keep the auxiliary files for debugging or manual post-processing.

## Virtual 2D Sections

The sectioning module (`src/neural_stereology/sections/`) creates an axis-aligned cut at a relative position
inside the 3D tessellation and rasterizes it at a configurable resolution:

```bash
uv run python scripts/generate_sections.py \
  --tess src/lamella/data/2scale.tess \
  --axis z \
  --position 0.5 \
  --resolution 256
```

Sections are computed by an internal exact algorithm: every cell face contributes the chords
where the plane crosses its boundary, and the chords are chained through shared cell edges into
closed polygons. The method does not assume convex cells or planar faces, which matters because
Neper's regularization and the lamellar subdivision produce slightly non-convex cells. Each section
is validated to tile the domain exactly (polygon area and full pixel coverage); a plane that would
pass through a vertex is shifted by a negligible amount and the shift is recorded in the metadata.

Each section writes:

- a square PNG with deterministic debug colors
- a compressed NPZ containing subcell IDs, parent-cell IDs, and orientation values per pixel
- JSON metadata and vector polygons describing the exact plane

The PNG colors identify cells only. They are explicitly **not** physical EBSD/IPF colors;
the physical rendering will be added once the experimental map type, crystal symmetry, reference
direction, and color key are confirmed.

The module can also be used programmatically to cut one loaded tessellation many times:

```python
from neural_stereology.sections import read_tessellation, compute_section

tessellation = read_tessellation("src/lamella/data/2scale.tess")
section = compute_section(tessellation, axis="x", position=0.37, resolution=256)
section.cell_ids, section.parent_cell_ids, section.orientations  # numpy arrays
```

## EBSD Maps

`neural_stereology.ebsd` reads EDAX/TSL `.ang` files (hexagonal scans are resampled onto a square
grid by nearest neighbor) and colors orientation maps with the TSL inverse pole figure key for cubic
symmetry, using [orix](https://orix.readthedocs.io). Real scans and synthetic sections share one
representation: Bunge Euler angles in radians per pixel.

```python
from neural_stereology.ebsd import read_ang, ipf_rgb

ebsd_map = read_ang("scan.ang")
rgb = ipf_rgb(ebsd_map.euler, direction=(0, 1, 0))  # IPF along sample Y
```

Synthetic sections can be "measured" like a real scan: `virtual_scan(section, step,
orientation_noise_deg=...)` samples the section on a hexagonal grid, optionally adds isotropic
orientation noise, and resamples to a square grid with the same nearest-neighbor step as `read_ang`.

## Texture Model

`neural_stereology.inputs` samples cell orientations from the fiber texture model (concentration
`kappa` of <111> around the loading direction) and provides the reference estimator of `kappa`:

```python
from neural_stereology.inputs import sample_orientations, tilt, estimate_kappa

euler = sample_orientations(807, kappa=20.0, seed=42)  # Bunge Euler angles, radians
kappa_hat = estimate_kappa(tilt(euler))                # maximum likelihood estimate
```

## Datasets

A dataset is described by a JSON config in `configs/` and written to `data/datasets/<name>/`
(ignored by git): one directory per 3D structure with its parameters and cell orientations, a
manifest, and the section geometry. Generation is reproducible from the config, can be resumed,
and can be extended by raising `n_samples`.

```bash
uv run python scripts/generate_dataset.py --config configs/dataset_kappa_v0.json
```

```python
from neural_stereology.dataset import DatasetStore

sample = DatasetStore("data/datasets/kappa_v0").read_sample(0)
sample.parameters["kappa"], sample.split, sample.euler_maps()  # (sections, H, W, 3) Euler angles
```

## Training

Networks are trained from a JSON config; a run writes its config, code state, history, best
weights and predictions to `outputs/runs/<name>/`. PyTorch is in the optional `nn` group:

```bash
uv sync --group dev --group nn
uv run --group nn python scripts/train.py --config configs/train_kappa_v0_cnn64.json
```

Reference estimators and comparisons live in `experiments/` (not part of the pipeline).

## Notes

- the repository is at an early stage
- only part of the intended full workflow is implemented so far
