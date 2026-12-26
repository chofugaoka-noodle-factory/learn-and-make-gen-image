import torch
from jaxtyping import Float, UInt8
from torch import Tensor


def pixels_to_device(
    pixels: UInt8[Tensor, "B 3 H W"], device: torch.device,
) -> Float[Tensor, "B 3 H W"]:
    return pixels.to(device, non_blocking=True, memory_format=torch.channels_last).float().div_(127.5).sub_(1)
