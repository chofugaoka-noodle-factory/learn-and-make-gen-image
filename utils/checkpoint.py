from pathlib import Path
from typing import Any

import torch
from torch.optim import Optimizer

from config import ModelConfig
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
