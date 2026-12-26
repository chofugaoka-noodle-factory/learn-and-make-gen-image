from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Self

import yaml


@dataclass
class YamlConfig:
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        values = dict(data)
        for item in fields(cls):
            child = item.type
            if item.name in values and isinstance(child, type) and issubclass(child, YamlConfig):
                values[item.name] = child.from_dict(values[item.name])
        return cls(**values)

    @classmethod
    def load(cls, path: Path) -> Self:
        with path.open() as file:
            return cls.from_dict(yaml.safe_load(file))

    def save(self, path: Path) -> None:
        with path.open("w") as file:
            yaml.safe_dump(asdict(self), file, sort_keys=False)


@dataclass
class DatasetConfig(YamlConfig):
    repo: str
    image_size: int
    train_images: int
    validation_images: int


@dataclass
class PathConfig(YamlConfig):
    log_dir: str


@dataclass
class ModelConfig(YamlConfig):
    latent_channels: int
    widths: list[int]
    discriminator_widths: list[int]
    discriminator_strides: list[int]
    use_lpips: bool


@dataclass
class LossConfig(YamlConfig):
    lambda_l1: float
    lambda_kl: float
    lambda_lpips: float
    lambda_adv: float
    lambda_feature_matching: float


@dataclass
class TrainConfig(YamlConfig):
    manual_seed: int
    epochs: int
    warmup_epochs: int
    batch_size: int
    learning_rate: float
    validate_epochs: int
    save_epochs: int
    loss: LossConfig


@dataclass
class VAEConfig(YamlConfig):
    dataset: DatasetConfig
    path: PathConfig
    model: ModelConfig
    train: TrainConfig


@dataclass
class LatentDiTDatasetConfig(DatasetConfig):
    colors: list[str]


@dataclass
class LatentDiTPathConfig(PathConfig):
    vae_checkpoint: str
    dit_checkpoint: str | None


@dataclass
class LatentDiTModelConfig(YamlConfig):
    depth: int
    width: int
    num_heads: int
    num_classes: int


@dataclass
class LatentDiTTrainConfig(YamlConfig):
    manual_seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    validate_epochs: int
    save_epochs: int
    sample_steps: int


@dataclass
class LatentDiTConfig(YamlConfig):
    dataset: LatentDiTDatasetConfig
    path: LatentDiTPathConfig
    model: LatentDiTModelConfig
    train: LatentDiTTrainConfig
