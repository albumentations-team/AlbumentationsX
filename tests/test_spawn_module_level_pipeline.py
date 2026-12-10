"""A pipeline built at module level is built in a spawned DataLoader worker before the worker has its seed."""

import numpy as np
import torch

import albumentations as A

IMAGE = np.arange(64 * 64, dtype=np.float32).reshape(64, 64, 1)
PIPELINE = A.Compose([A.RandomCrop(8, 8)], seed=137)


class ModulePipelineDataset(torch.utils.data.Dataset):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> float:
        return float(PIPELINE(image=IMAGE)["image"][0, 0, 0])


def test_spawned_workers_do_not_share_a_module_level_stream() -> None:
    loader = torch.utils.data.DataLoader(
        ModulePipelineDataset(),
        batch_size=None,
        num_workers=2,
        multiprocessing_context="spawn",
        generator=torch.Generator().manual_seed(137),
    )
    crops = [float(crop) for crop in loader]

    assert crops[::2] != crops[1::2]
