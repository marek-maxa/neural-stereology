"""Neural networks estimating model parameters from sections (requires the ``nn`` dependency group)."""

from .data import CHANNELS, SectionDataset
from .model import SectionCNN
from .train import TrainConfig, load_train_config, predict, select_device, train

__all__ = [
    "CHANNELS",
    "SectionCNN",
    "SectionDataset",
    "TrainConfig",
    "load_train_config",
    "predict",
    "select_device",
    "train",
]
