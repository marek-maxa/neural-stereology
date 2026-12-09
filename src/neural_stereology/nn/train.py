"""Training of a network that regresses one model parameter from single sections.

A run is described by a JSON config and writes everything needed to judge and repeat it
into its own directory:

    run.json                 config, code state, device, timings, final errors
    history.csv              loss and validation error per epoch
    best.pt                  weights with the lowest validation error
    predictions_<split>.csv  prediction for every section of the validation and test split
    tb/                      TensorBoard logs
"""

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..dataset import DatasetStore
from ..utils import StageTimer, git_state
from .data import SectionDataset
from .model import SectionCNN

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    """Settings of one training run.

    The network predicts ``parameter / target_scale``; with ``target_scale`` at the upper end
    of the parameter range the targets lie in ``[0, 1]``, which keeps the loss well scaled.
    Errors are always reported in the units of the parameter.  ``model`` holds the keyword
    arguments of :class:`SectionCNN`, ``downsample`` the pixel step of the input (see
    :class:`SectionDataset`).  Training stops after ``patience`` epochs without a
    better validation error, at the latest after ``max_epochs``.
    """

    name: str
    dataset: str
    target_scale: float
    parameter: str = "kappa"
    channels: str = "ipf_loading"
    downsample: int = 1
    model: dict = field(default_factory=dict)
    batch_size: int = 64
    learning_rate: float = 1e-3
    max_epochs: int = 30
    patience: int = 5
    seed: int = 0
    num_workers: int = 2

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))


def load_train_config(path: str | Path) -> TrainConfig:
    return TrainConfig(**json.loads(Path(path).read_text(encoding="utf-8")))


def select_device() -> torch.device:
    """CUDA if this PyTorch build can use the GPU of the machine, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(config: TrainConfig, in_channels: int) -> SectionCNN:
    arguments = dict(config.model)
    if "widths" in arguments:
        arguments["widths"] = tuple(arguments["widths"])
    return SectionCNN(in_channels=in_channels, **arguments)


@torch.no_grad()
def predict(
    model: SectionCNN,
    dataset: SectionDataset,
    *,
    target_scale: float,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 0,
    progress: bool = False,
) -> pd.DataFrame:
    """Predictions for every section: columns ``index``, ``section``, ``target``, ``prediction``."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    rows = []
    for images, targets, indices, sections in tqdm(loader, desc="predict", disable=not progress, leave=False):
        predictions = model(images.to(device)).cpu() * target_scale
        rows.append(np.column_stack((indices, sections, targets, predictions)))
    table = pd.DataFrame(np.concatenate(rows), columns=["index", "section", "target", "prediction"])
    return table.astype({"index": int, "section": int})


def rmse(predictions: pd.DataFrame) -> float:
    return float(np.sqrt(((predictions["prediction"] - predictions["target"]) ** 2).mean()))


def train(config: TrainConfig, run_dir: str | Path, *, progress: bool = True) -> dict:
    """Train, keep the best weights, predict validation and test; returns the content of ``run.json``."""
    run_dir = Path(run_dir)
    if (run_dir / "run.json").exists():
        raise FileExistsError(f"{run_dir} already holds a finished run; choose another name.")
    run_dir.mkdir(parents=True, exist_ok=True)
    timer = StageTimer()
    torch.manual_seed(config.seed)
    device = select_device()
    logger.info("Device: %s (%d CPU threads)", device, torch.get_num_threads())

    with timer.stage("data"):
        store = DatasetStore(config.dataset)
        datasets = {
            split: SectionDataset(
                store, split, channels=config.channels, parameter=config.parameter, downsample=config.downsample
            )
            for split in ("train", "validation", "test")
        }
    logger.info("Sections: %s", {split: len(dataset) for split, dataset in datasets.items()})

    model = build_model(config, datasets["train"].n_channels).to(device)
    n_parameters = sum(parameter.numel() for parameter in model.parameters())
    logger.info("Model: %d parameters", n_parameters)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loader = DataLoader(
        datasets["train"],
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=torch.Generator().manual_seed(config.seed),
        drop_last=True,
        persistent_workers=config.num_workers > 0,
    )
    prediction_arguments = dict(target_scale=config.target_scale, device=device, num_workers=config.num_workers)

    writer = SummaryWriter(run_dir / "tb")
    history: list[dict] = []
    best_error, best_epoch = float("inf"), 0
    for epoch in range(1, config.max_epochs + 1):
        with timer.stage("train"):
            model.train()
            total, count = 0.0, 0
            for images, targets, _, _ in tqdm(loader, desc=f"epoch {epoch}", disable=not progress, leave=False):
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(model(images.to(device)), targets.to(device) / config.target_scale)
                loss.backward()
                optimizer.step()
                total, count = total + loss.item() * len(images), count + len(images)
        with timer.stage("validation"):
            error = rmse(predict(model, datasets["validation"], **prediction_arguments))

        # Training loss in the same units as the validation error (running average over the epoch).
        train_error = config.target_scale * float(np.sqrt(total / count))
        history.append({"epoch": epoch, "train_rmse": train_error, "validation_rmse": error, "seconds": timer.total})
        writer.add_scalar("rmse/train", train_error, epoch)
        writer.add_scalar("rmse/validation", error, epoch)
        logger.info("Epoch %d: train RMSE %.3f, validation RMSE %.3f", epoch, train_error, error)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if error < best_error:
            best_error, best_epoch = error, epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
        elif epoch - best_epoch >= config.patience:
            logger.info("No improvement for %d epochs, stopping.", config.patience)
            break
    writer.close()

    with timer.stage("test"):
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
        errors = {}
        for split in ("validation", "test"):
            predictions = predict(model, datasets[split], **prediction_arguments)
            predictions.rename(
                columns={"target": config.parameter, "prediction": f"{config.parameter}_predicted"}
            ).to_csv(run_dir / f"predictions_{split}.csv", index=False)
            errors[f"{split}_rmse"] = rmse(predictions)

    summary = {
        "config": config.to_dict(),
        "provenance": {**git_state(), "torch": torch.__version__, "device": str(device)},
        "n_parameters": n_parameters,
        "epochs": len(history),
        "best_epoch": best_epoch,
        **errors,
        "timing_seconds": timer.as_dict(),
    }
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Best epoch %d: validation RMSE %.3f, test RMSE %.3f",
        best_epoch,
        errors["validation_rmse"],
        errors["test_rmse"],
    )
    logger.info("Timing:\n%s", timer.summary())
    return summary
