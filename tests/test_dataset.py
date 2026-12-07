import json
from pathlib import Path

import numpy as np
import pytest
from tess_helpers import BOX_ORIENTATION, L_ORIENTATION, l_and_box_text

from neural_stereology.dataset import (
    DatasetConfig,
    DatasetStore,
    SectionConfig,
    SectionGeometry,
    build_section_geometry,
    generate_dataset,
    load_dataset_config,
    match_cells_to_generators,
    read_generators,
    sample_design,
)
from neural_stereology.inputs import estimate_kappa, tilt
from neural_stereology.sections import compute_section, read_tessellation

REPO = Path(__file__).resolve().parents[1]
# Generators of the two test cells; the generator file lists them among others, in another order.
L_SEED, BOX_SEED = (0.25, 0.25, 0.5, 0.1), (0.75, 0.75, 0.5, 0.2)
GENERATOR_ROWS = [(1.5, 1.5, 1.5, 0.3), BOX_SEED, (-0.4, 0.2, 0.1, 0.0), L_SEED]


@pytest.fixture
def inputs(tmp_path):
    tess = tmp_path / "small.tess"
    tess.write_text(l_and_box_text(seeds=[L_SEED, BOX_SEED]))
    generators = tmp_path / "tessellation"
    generators.write_text("".join(f"{i} {x} {y} {z} {r}\n" for i, (x, y, z, r) in enumerate(GENERATOR_ROWS, 1)))
    return tess, generators


def _config(inputs, **overrides):
    tess, generators = inputs
    values = dict(
        name="test", seed=5, n_samples=6, kappa_range=(0.0, 40.0), tessellation=str(generators),
        geometry_tess=str(tess), sections=SectionConfig(axes=("x", "y"), n_positions=3, margin=0.1, resolution=16),
    )
    return DatasetConfig(**{**values, **overrides})


def test_cells_are_matched_to_generator_rows(inputs):
    tess, generators = inputs
    tessellation = read_tessellation(tess)
    np.testing.assert_allclose(tessellation.seeds[2], BOX_SEED)
    assert match_cells_to_generators(tessellation, read_generators(generators)) == {1: 3, 2: 1}

    with pytest.raises(ValueError, match="no generator"):
        match_cells_to_generators(tessellation, read_generators(generators)[:3])
    without_seeds = tess.with_name("plain.tess")
    without_seeds.write_text(l_and_box_text())
    with pytest.raises(ValueError, match="seed"):
        match_cells_to_generators(read_tessellation(without_seeds), read_generators(generators))


def test_section_geometry_indexes_the_orientation_table(inputs):
    tess, generators = inputs
    tessellation = read_tessellation(tess)
    sections = SectionConfig(axes=("x", "y"), n_positions=3, margin=0.1, resolution=16)
    geometry = build_section_geometry(tessellation, {1: 3, 2: 1}, sections)

    assert geometry.cell_index.shape == (6, 16, 16) and geometry.cell_index.dtype == np.int16
    assert geometry.axes == ("x", "x", "x", "y", "y", "y")
    np.testing.assert_allclose(geometry.positions, [0.1, 0.5, 0.9] * 2)
    # An orientation table in generator order reproduces the orientation maps of the sections.
    table = np.full((4, 3), np.nan)
    table[3], table[1] = L_ORIENTATION, BOX_ORIENTATION
    for index, (axis, position) in enumerate(sections.planes()):
        section = compute_section(tessellation, axis=axis, position=position, resolution=16)
        np.testing.assert_allclose(table[geometry.cell_index[index]], section.orientations)


def test_store_round_trip_with_shared_and_own_geometry(tmp_path):
    store = DatasetStore(tmp_path / "ds")
    shared = SectionGeometry(np.zeros((2, 4, 4), np.int16), ("x", "y"), np.array([0.2, 0.8]))
    own = SectionGeometry(np.ones((1, 4, 4), np.int16), ("x",), np.array([0.5]))
    store.write_shared_geometry(shared)
    orientations = np.random.default_rng(0).uniform(0, 3, (5, 3))
    store.write_sample(0, orientations, parameters={"kappa": 1.5}, seed=[1, 0, 1], split="train")
    store.write_sample(3, orientations, parameters={"kappa": 2.5}, seed=[1, 3, 1], split="test", geometry=own)

    reopened = DatasetStore(tmp_path / "ds")
    first, second = reopened.read_sample(0), reopened.read_sample(3)
    np.testing.assert_array_equal(first.orientations, orientations)  # exact text round trip
    assert first.parameters == {"kappa": 1.5} and first.split == "train" and first.seed == [1, 0, 1]
    assert len(first.geometry) == 2 and len(second.geometry) == 1
    maps = second.euler_maps()
    assert maps.shape == (1, 4, 4, 3) and maps.dtype == np.float32
    np.testing.assert_allclose(maps[0, 2, 1], orientations[1], rtol=1e-6)

    manifest = reopened.write_manifest()
    assert list(manifest["index"]) == [0, 3] and list(manifest["split"]) == ["train", "test"]
    assert list(reopened.read_manifest()["kappa"]) == [1.5, 2.5]
    assert not list((tmp_path / "ds" / "samples").glob("*.tmp"))
    with pytest.raises(ValueError):
        store.write_sample(4, orientations, parameters={}, seed=[], split="holdout")


def test_generated_dataset_is_complete_and_consistent(inputs, tmp_path):
    config = _config(inputs)
    timer = generate_dataset(config, tmp_path / "ds", progress=False)
    store = DatasetStore(tmp_path / "ds")

    assert store.sample_indices() == list(range(6))
    assert {"geometry", "orientations", "write", "manifest"} <= set(timer.durations)
    metadata = store.read_metadata()
    assert metadata["config"] == config.to_dict() and "sha256" in metadata["provenance"]
    manifest = store.read_manifest()
    assert manifest["kappa"].between(0, 40).all() and set(manifest["split"]) <= {"train", "validation", "test"}
    for index in range(6):
        sample = store.read_sample(index)
        kappa, split, seed = sample_design(config, index)
        assert (sample.parameters["kappa"], sample.split, sample.seed) == (kappa, split, seed)
        assert sample.orientations.shape == (4, 3)
        assert sample.euler_maps().shape == (6, 16, 16, 3) and np.isfinite(sample.euler_maps()).all()


def test_generation_is_reproducible_resumable_and_extendable(inputs, tmp_path):
    config = _config(inputs)
    generate_dataset(config, tmp_path / "a", progress=False)
    reference = [DatasetStore(tmp_path / "a").read_sample(i).orientations for i in range(6)]

    # A lost sample is regenerated identically; existing ones are left alone.
    store = DatasetStore(tmp_path / "a")
    (store.sample_dir(2) / "sample.json").unlink()
    untouched = (store.sample_dir(1) / "orientation").stat().st_mtime_ns
    generate_dataset(config, tmp_path / "a", progress=False)
    np.testing.assert_array_equal(store.read_sample(2).orientations, reference[2])
    assert (store.sample_dir(1) / "orientation").stat().st_mtime_ns == untouched

    # More samples: the first ones do not change.
    larger = _config(inputs, n_samples=9)
    generate_dataset(larger, tmp_path / "b", progress=False)
    other = DatasetStore(tmp_path / "b")
    assert len(other.read_manifest()) == 9
    for index in range(6):
        np.testing.assert_array_equal(other.read_sample(index).orientations, reference[index])

    # A different design must not be mixed into an existing directory.
    with pytest.raises(ValueError, match="different config"):
        generate_dataset(_config(inputs, seed=6), tmp_path / "a", progress=False)


def test_design_is_uniform_and_split_follows_probabilities(inputs):
    config = _config(inputs, kappa_range=(10.0, 30.0))
    designs = [sample_design(config, index) for index in range(4000)]
    kappa = np.array([design[0] for design in designs])
    assert kappa.min() >= 10 and kappa.max() <= 30
    assert kappa.mean() == pytest.approx(20, abs=0.4) and kappa.std() == pytest.approx(20 / np.sqrt(12), rel=0.05)
    shares = {split: np.mean([design[1] == split for design in designs]) for split in ("train", "validation", "test")}
    assert shares["train"] == pytest.approx(0.8, abs=0.03) and shares["test"] == pytest.approx(0.1, abs=0.02)
    # kappa and split are independent draws.
    assert abs(np.mean(kappa[[design[1] == "test" for design in designs]]) - 20) < 1.5


def test_config_file_round_trip_and_validation(inputs, tmp_path):
    config = _config(inputs)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config.to_dict()))
    assert load_dataset_config(path) == config
    with pytest.raises(ValueError):
        _config(inputs, split={"train": 0.5, "validation": 0.1, "test": 0.1})
    with pytest.raises(ValueError):
        _config(inputs, structure="lamellar")
    with pytest.raises(ValueError):
        _config(inputs, kappa_range=(5.0, 1.0))


def test_repository_config_is_valid():
    config = load_dataset_config(REPO / "configs" / "dataset_kappa_v0.json")
    assert config.kappa_range == (0.0, 40.0) and len(config.sections.planes()) == 22


@pytest.mark.skipif(
    not (REPO / "src/lamella/data/small.tess").is_file() or not (REPO / "src/lamella/orientation").is_file(),
    reason="generator inputs/outputs are not part of the repository",
)
def test_real_window_tessellation_matches_generator_inputs(tmp_path):
    """The orientation file indexed by the geometry reproduces the orientations stored in small.tess."""
    tessellation = read_tessellation(REPO / "src/lamella/data/small.tess")
    generators = read_generators(REPO / "src/lamella/tessellation")
    cell_rows = match_cells_to_generators(tessellation, generators)
    assert len(cell_rows) == 200 and len(generators) == 807
    sections = SectionConfig(axes=("x", "y"), n_positions=2, margin=0.3, resolution=64)
    geometry = build_section_geometry(tessellation, cell_rows, sections)
    orientation_file = np.loadtxt(REPO / "src/lamella/orientation")
    for index, (axis, position) in enumerate(sections.planes()):
        section = compute_section(tessellation, axis=axis, position=position, resolution=64)
        np.testing.assert_allclose(orientation_file[geometry.cell_index[index]], section.orientations, atol=1e-9)


def test_sample_maps_feed_the_kappa_estimator(inputs, tmp_path):
    """End to end on the toy geometry: maps -> tilt -> estimate runs and returns a finite value."""
    generate_dataset(_config(inputs, n_samples=1), tmp_path / "ds", progress=False)
    maps = DatasetStore(tmp_path / "ds").read_sample(0).euler_maps()
    assert 0.0 <= estimate_kappa(tilt(maps)) <= 1000.0
