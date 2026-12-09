"""Convolutional network regressing one model parameter from a section image."""

from __future__ import annotations

import torch
from torch import nn


class SectionCNN(nn.Module):
    """Convolutional blocks, global average pooling, and a small fully connected head.

    Each block is convolution - batch normalization - ReLU, followed by 2x2 max pooling
    when ``pooling`` is on.  Global average pooling makes the output independent of the
    image size and matches the task: the parameters are statistics of the whole section,
    not of a location in it.

    ``kernel_size=1`` with ``pooling=False`` gives the *pixelwise* diagnostic network: no
    pixel sees its neighbours, so the network can only average a learned function of the
    pixel values.  For kappa this is exactly the class of the per-pixel estimator, which
    such a network should reach but cannot beat; the gain of the full network over it
    measures what the spatial structure (grains) contributes.
    """

    def __init__(
        self,
        in_channels: int = 3,
        widths: tuple[int, ...] = (16, 32, 64, 128, 128),
        kernel_size: int = 3,
        pooling: bool = True,
        head_width: int = 64,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = in_channels
        for width in widths:
            layers += [
                nn.Conv2d(previous, width, kernel_size, padding=kernel_size // 2, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            ]
            if pooling:
                layers.append(nn.MaxPool2d(2))
            previous = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(previous, head_width), nn.ReLU(inplace=True), nn.Linear(head_width, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return one value per image, shape ``(batch,)`` (the target in normalized units)."""
        features = self.features(images).mean(dim=(2, 3))
        return self.head(features).squeeze(1)
