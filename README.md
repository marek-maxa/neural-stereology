# neural-stereology

Neural-network-based stereology for twinned NiTi: estimate the parameters of a 3D stochastic
microstructure model (Laguerre tessellation with deformation twinning lamellae) from 2D EBSD maps.

The approach:

1. sample 3D microstructures from the parametric model with systematically varied parameters,
2. cut them into virtual 2D sections and render them like EBSD orientation maps,
3. train a neural network on the sections with known 3D parameters,
4. apply it to real 2D maps.

Implemented so far: the 3D generator, exact sectioning, EBSD-like maps, the texture model,
dataset generation and training for the texture concentration `kappa`.

## Repository structure

- `src/lamella/` — inherited 3D structure generator (run as a script, kept close to the original)
- `src/neural_stereology/` — the new pipeline: `inputs`, `sections`, `ebsd`, `dataset`, `nn`, `utils`
- `scripts/` — thin command-line entry points
- `configs/` — versioned JSON run configurations
- `experiments/` — baselines and comparisons, not part of the pipeline
- `notebooks/` — exploratory notebooks (outputs stripped on commit)
- `tests/` — unit and sanity tests

## Installation

```bash
uv sync --group dev                  # package + tests and linters
uv sync --group dev --group nn       # + PyTorch for training
uv sync --group dev --group notebook # + JupyterLab
uv run pre-commit install
```

External tools, needed only by the 3D generator:

| Tool | Needed for | Notes |
|---|---|---|
| [Neper](https://neper.info) | 3D generation, visualization | on `PATH`; tested with 4.10.2 built from source |
| Feret tools (`src/lamella/cpp/`) | 3D generation | prebuilt Linux x86-64 binaries (glibc 2.38+) |
| [voro++](https://github.com/chr1shr/voro) | rebuilding the Feret tools | `make -C src/lamella/cpp [VORO_PREFIX=/opt/voro++]` |
| POV-Ray | rendering images | optional |

A test checks that a fresh build reproduces the committed Feret binaries (skipped without voro++).

## Pipeline

All commands run from the repository root.

### 3D generator (`src/lamella`)

Needs the files `tessellation`, `inner_cells` and `orientation` in `src/lamella/` (paths are set in
`src/lamella/model/config.json`; the NiTi CIF files are in the repository):

```bash
uv run --directory src/lamella python main.py --config ./model/config.json [--workers 8]
```

The result is `src/lamella/data/2scale.tess`. Render it with
`uv run python scripts/visualize_tess.py --tess src/lamella/data/2scale.tess --output-stem <stem>`
(`--color-by propensity` colors cells by the simulated twinning propensity; needs POV-Ray).

### Texture model (`inputs`)

Cell orientations from the fiber texture model (concentration `kappa` of <111> around the
loading direction) and the maximum likelihood estimate of `kappa`:

```python
from neural_stereology.inputs import estimate_kappa, sample_orientations, tilt

euler = sample_orientations(807, kappa=20.0, seed=42)  # Bunge Euler angles, radians
kappa_hat = estimate_kappa(tilt(euler))
```

### Sections (`sections`)

Exact axis-aligned planar sections of a Neper tessellation, rasterized per pixel into cell ids,
parent-cell ids and orientations. Cells need not be convex; every section is checked to tile the
domain exactly.

```bash
uv run python scripts/generate_sections.py --tess src/lamella/data/2scale.tess --axis z --position 0.5
```

```python
from neural_stereology.sections import compute_section, read_tessellation

section = compute_section(read_tessellation("src/lamella/data/2scale.tess"), axis="x", position=0.37, resolution=256)
```

### EBSD maps (`ebsd`)

Reads EDAX/TSL `.ang` files and colors orientation maps with the TSL IPF key for cubic symmetry
([orix](https://orix.readthedocs.io)). `virtual_scan` measures a synthetic section like a real scan
(hexagonal grid, optional orientation noise). Real and synthetic maps share one representation:
Bunge Euler angles in radians per pixel.

```python
from neural_stereology.ebsd import ipf_rgb, read_ang

rgb = ipf_rgb(read_ang("scan.ang").euler, direction=(0, 1, 0))  # IPF along sample Y
```

### Datasets (`dataset`)

A JSON config in `configs/` describes a dataset; it is written to `data/datasets/<name>/`
(ignored by git). Generation is reproducible, resumable and extendable by raising `n_samples`.

```bash
uv run python scripts/generate_dataset.py --config configs/dataset_kappa_v0.json
```

### Training (`nn`)

A run writes its config, code state, history, best weights and predictions to `outputs/runs/<name>/`:

```bash
uv run --group nn python scripts/train.py --config configs/train_kappa_v0_cnn64.json
```

## Development

```bash
uv run --group dev pytest -q
uv run pre-commit run --all-files   # ruff check, ruff format, tests, nbstripout
```
