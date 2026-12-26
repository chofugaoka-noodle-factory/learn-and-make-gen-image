from collections.abc import Iterable
from typing import NotRequired, TypedDict, cast

import numpy as np
import torch
from datasets import load_dataset
from jaxtyping import Int, UInt8
from PIL import Image, ImageOps
from torch import Tensor
from torch.utils.data import Dataset, TensorDataset

from config import DatasetConfig, LatentDiTDatasetConfig
from utils.flower_color import color_id


ImagePixels = UInt8[Tensor, "3 H W"]
FlowerSample = tuple[ImagePixels, Int[Tensor, ""], Int[Tensor, ""]]


class FlowerRow(TypedDict):
    image: Image.Image
    label: NotRequired[int]
    captions: NotRequired[list[str]]


def image_pixels(image: Image.Image, size: int) -> ImagePixels:
    cropped = ImageOps.fit(image.convert("RGB"), (size, size), method=Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(cropped)).permute(2, 0, 1)


class OxfordFlowersDataset(Dataset[ImagePixels]):
    def __init__(self, config: DatasetConfig, subset: str, manual_seed: int, colors: list[str] | None = None):
        rows = cast(Iterable[FlowerRow], load_dataset(config.repo, split=subset, streaming=True))
        labels: list[tuple[int, int]] = []

        def read_image(row: FlowerRow) -> ImagePixels:
            if colors is not None:
                if "label" not in row or "captions" not in row:
                    raise ValueError("Conditioned flowers require label and captions fields")
                labels.append((row["label"], color_id(row["captions"], colors)))
            return image_pixels(row["image"], config.image_size)

        self.pixels: UInt8[Tensor, "N 3 H W"]
        self.labels: Int[Tensor, "N 2"] | None = None
        if subset == "train":
            # ストリーミングで一度読み込み、uint8のままRAMに保持する。
            shape = (config.train_images, 3, config.image_size, config.image_size)
            self.pixels = torch.empty(shape, dtype=torch.uint8)
            count = 0
            for count, row in enumerate(rows, 1):
                if count > config.train_images:
                    raise ValueError(f"Expected {config.train_images} training images")
                self.pixels[count - 1].copy_(read_image(row))
            if count != config.train_images:
                raise ValueError(f"Expected {config.train_images} training images, got {count}")
        else:
            images = [read_image(row) for row in rows]
            indices = torch.randperm(len(images), generator=torch.Generator().manual_seed(manual_seed))
            indices = indices[:config.validation_images]
            self.pixels = torch.stack([images[index] for index in indices])
            if colors is not None:
                labels = [labels[index] for index in indices]
        if colors is not None:
            self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.pixels)

    def __getitem__(self, index: int) -> ImagePixels:
        return self.pixels[index]


def conditioned_flowers(config: LatentDiTDatasetConfig, subset: str, manual_seed: int) -> Dataset[FlowerSample]:
    dataset = OxfordFlowersDataset(config, subset, manual_seed, colors=config.colors)
    assert dataset.labels is not None
    flower_ids, color_ids = dataset.labels.unbind(dim=1)
    return TensorDataset(dataset.pixels, flower_ids, color_ids)
