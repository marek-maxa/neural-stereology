"""Sections of a stored dataset as network inputs.

One item is one section: an image tensor ``(channels, height, width)`` and the parameter
of the 3D structure it was cut from.  The split is a property of the structure (set at
generation), so all sections of a structure are on the same side.

Images are not stored.  Input channels are a function of the orientation only, so they are
computed once per cell (a table ``cells x channels`` per structure) and a section image is
assembled by indexing the table with the section's ``cell_index`` map.  Changing the
representation (e.g. 3 -> 9 channels) therefore needs no new dataset.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from ..dataset import DatasetStore
from ..ebsd import ipf_rgb

# The loading direction of the model is its z axis (vertical in sections normal to x or y).
_LOADING = (0.0, 0.0, 1.0)

# Input representations: name -> sample directions whose IPF colors are stacked as channels.
CHANNELS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "ipf_loading": (_LOADING,),
}


def cell_channels(orientations: np.ndarray, channels: str) -> np.ndarray:
    """Channel values per cell, shape ``(..., 3 * directions)``, float32, for Euler angles ``(..., 3)``."""
    if channels not in CHANNELS:
        raise ValueError(f"channels must be one of {sorted(CHANNELS)}.")
    colors = [ipf_rgb(orientations, direction=direction) for direction in CHANNELS[channels]]
    return np.concatenate(colors, axis=-1).astype(np.float32)


class SectionDataset(Dataset):
    """All sections of the structures of one split.

    ``parameter`` names the regression target among the sample parameters.  Items are
    ``(image, target, sample_index, section)``; ``image`` is float32 in ``[0, 1]``.

    ``downsample=d`` keeps every d-th pixel in both directions.  Pixels are point samples of
    the section (cell under the pixel centre), so this is the same section rasterized on a
    coarser grid, not a blurred image; it trades spatial detail for speed.
    """

    def __init__(
        self,
        store: DatasetStore,
        split: str,
        *,
        channels: str = "ipf_loading",
        parameter: str = "kappa",
        downsample: int = 1,
    ) -> None:
        if downsample < 1:
            raise ValueError("downsample must be a positive integer.")
        self.downsample = downsample
        manifest = store.read_manifest()
        self.sample_indices = manifest.loc[manifest["split"] == split, "index"].to_numpy()
        if len(self.sample_indices) == 0:
            raise ValueError(f"The dataset has no samples in split {split!r}.")
        samples = [store.read_sample(int(index)) for index in self.sample_indices]
        self.targets = np.array([sample.parameters[parameter] for sample in samples], dtype=np.float32)
        # With a shared geometry all samples refer to one object, so this costs no memory.
        self.geometries = [sample.geometry for sample in samples]
        self.cell_values = cell_channels(np.stack([sample.orientations for sample in samples]), channels)
        self.n_channels = self.cell_values.shape[-1]
        # (sample position, section) of every item.
        counts = [len(geometry) for geometry in self.geometries]
        self._items = np.array(
            [(position, section) for position, count in enumerate(counts) for section in range(count)]
        )

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, item: int):
        position, section = self._items[item]
        cell_index = self.geometries[position].cell_index[section, :: self.downsample, :: self.downsample]
        image = self.cell_values[position][cell_index]  # (height, width, channels)
        return (
            torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            torch.tensor(self.targets[position]),
            int(self.sample_indices[position]),
            int(section),
        )
