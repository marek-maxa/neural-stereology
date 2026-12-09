import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensorboard")

from tess_helpers import l_and_box_text  # noqa: E402

from neural_stereology.dataset import DatasetConfig, DatasetStore, SectionConfig, generate_dataset  # noqa: E402
from neural_stereology.ebsd import ipf_rgb  # noqa: E402
from neural_stereology.nn import SectionCNN, SectionDataset, TrainConfig, load_train_config, train  # noqa: E402


@pytest.fixture(scope="module")
def dataset_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("nn")
    (root / "small.tess").write_text(l_and_box_text(seeds=[(0.25, 0.25, 0.5, 0.1), (0.75, 0.75, 0.5, 0.2)]))
    (root / "tessellation").write_text("1 0.25 0.25 0.5 0.1\n2 0.75 0.75 0.5 0.2\n")
    config = DatasetConfig(
        name="toy", seed=3, n_samples=40, kappa_range=(0.0, 40.0), tessellation=str(root / "tessellation"),
        geometry_tess=str(root / "small.tess"), sections=SectionConfig(axes=("x",), n_positions=2, margin=0.2, resolution=16),
        split={"train": 0.6, "validation": 0.2, "test": 0.2},
    )
    generate_dataset(config, root / "ds", progress=False)
    return root / "ds"


def test_items_are_ipf_images_of_the_sections(dataset_root):
    store = DatasetStore(dataset_root)
    dataset = SectionDataset(store, "train")
    manifest = store.read_manifest()
    assert len(dataset) == 2 * (manifest["split"] == "train").sum() and dataset.n_channels == 3

    image, target, index, section = dataset[3]
    sample = store.read_sample(index)
    assert image.shape == (3, 16, 16) and image.dtype == torch.float32
    assert float(target) == pytest.approx(sample.parameters["kappa"], rel=1e-6)
    # Same image as coloring the orientation map of that section directly.
    expected = ipf_rgb(sample.euler_maps()[section], direction=(0, 0, 1))
    np.testing.assert_allclose(image.numpy().transpose(1, 2, 0), expected, atol=1e-5)

    coarse = SectionDataset(store, "train", downsample=4)[3][0]
    np.testing.assert_array_equal(coarse.numpy(), image.numpy()[:, ::4, ::4])


def test_splits_do_not_share_structures(dataset_root):
    store = DatasetStore(dataset_root)
    indices = {split: set(SectionDataset(store, split).sample_indices) for split in ("train", "validation", "test")}
    assert not indices["train"] & indices["validation"] and not indices["train"] & indices["test"]
    assert not indices["validation"] & indices["test"]
    assert set().union(*indices.values()) == set(range(40))
    with pytest.raises(ValueError):
        SectionDataset(store, "train", channels="euler")


def test_model_output_shape_and_size_independence():
    model = SectionCNN(widths=(4, 8), head_width=8).eval()
    with torch.no_grad():
        assert model(torch.rand(5, 3, 32, 32)).shape == (5,)
        assert model(torch.rand(2, 3, 48, 40)).shape == (2,)


def test_pixelwise_model_ignores_pixel_positions():
    """Without neighbourhoods and pooling, shuffling the pixels cannot change the output."""
    model = SectionCNN(widths=(8, 8), kernel_size=1, pooling=False, head_width=8).eval()
    images = torch.rand(3, 3, 8, 8)
    permutation = torch.randperm(64)
    shuffled = images.reshape(3, 3, 64)[:, :, permutation].reshape(3, 3, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(model(images), model(shuffled), atol=1e-5, rtol=0)
        full = SectionCNN(widths=(8, 8), head_width=8).eval()
        assert not torch.allclose(full(images), full(shuffled), atol=1e-5)


def test_training_run_writes_reproducible_results(dataset_root, tmp_path):
    config = TrainConfig(
        name="toy", dataset=str(dataset_root), target_scale=40.0, model={"widths": [4, 8], "head_width": 8},
        batch_size=8, max_epochs=3, patience=2, seed=1, num_workers=0,
    )
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()))
    assert load_train_config(tmp_path / "config.json") == config

    summary = train(config, tmp_path / "run", progress=False)
    run = tmp_path / "run"
    assert {"run.json", "history.csv", "best.pt", "predictions_validation.csv", "predictions_test.csv", "tb"} <= {
        path.name for path in run.iterdir()
    }
    assert json.loads((run / "run.json").read_text()) == summary
    assert 1 <= summary["best_epoch"] <= summary["epochs"] <= 3 and np.isfinite(summary["test_rmse"])
    assert {"data", "train", "validation", "test", "total"} <= set(summary["timing_seconds"])
    predictions = np.genfromtxt(run / "predictions_test.csv", delimiter=",", names=True)
    assert set(predictions.dtype.names) == {"index", "section", "kappa", "kappa_predicted"}

    again = train(config, tmp_path / "run2", progress=False)
    assert again["test_rmse"] == pytest.approx(summary["test_rmse"], rel=1e-6)
    with pytest.raises(FileExistsError):
        train(config, tmp_path / "run", progress=False)
