from pathlib import Path
from typing import Any

import torch
from torch.optim import Optimizer

from config import ModelConfig
from models.dit.latent_dit import LatentDiT
from models.gan.vae_gan import VAEGAN


def load_checkpoint(
    checkpoint_path: str | Path,
    model: VAEGAN,
    optimizer: Optimizer | None = None,
    discriminator_optimizer: Optimizer | None = None,
) -> tuple[int, int]:
    state: dict[str, Any] = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.vae.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if "discriminator" in state:
        model.discriminator.load_state_dict(state["discriminator"])
        if discriminator_optimizer is not None:
            discriminator_optimizer.load_state_dict(state["discriminator_optimizer"])
    return state["epoch"], state["step"]


def save_checkpoint(
    path: Path,
    model: VAEGAN,
    optimizer: Optimizer,
    discriminator_optimizer: Optimizer,
    epoch: int,
    step: int,
    config: ModelConfig,
) -> None:
    state: dict[str, Any] = {
        "model": model.vae.state_dict(),
        "optimizer": optimizer.state_dict(),
        "latent_channels": model.latent_channels,
        "widths": tuple(config.widths),
        "epoch": epoch,
        "step": step,
    }
    if discriminator_optimizer.state:
        state["discriminator"] = model.discriminator.state_dict()
        state["discriminator_optimizer"] = discriminator_optimizer.state_dict()
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def latest_checkpoint_path(dir_path: str | Path, regex: str) -> str | None:
    paths = [path for path in Path(dir_path).glob(regex) if path.is_file()]
    if not paths:
        return None
    return str(max(paths, key=lambda path: int("".join(filter(str.isdigit, path.stem)) or "-1")))


def load_dit_checkpoint(
    path: str | Path,
    model: LatentDiT,
    optimizer: Optimizer | None,
    colors: list[str],
) -> tuple[int, int]:
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    if "colors" in state and list(state["colors"]) != colors:
        raise ValueError("dataset.colors must match the checkpoint's color ID order")
    if optimizer is None:
        # 初期重みだけを読み込み、設定で指定した学習済み VAE を使う。
        vae_weights = {f"vae.{name}": value for name, value in model.vae.state_dict().items()}
        model.load_state_dict(state["model"] | vae_weights)
        return 0, 0
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return state["epoch"], state["step"]


def save_dit_checkpoint(
    path: Path,
    model: LatentDiT,
    optimizer: Optimizer,
    epoch: int,
    step: int,
    colors: list[str],
) -> None:
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "colors": colors,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
