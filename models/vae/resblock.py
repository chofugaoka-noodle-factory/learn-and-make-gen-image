import torch.nn.functional as F

from torch import nn, Tensor
from jaxtyping import Float


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Float[Tensor, "B C H W"]) -> Float[Tensor, "B C H W"]:
        residual = x

        x = self.norm1(x)
        x = self.conv1(F.silu(x))
        x = self.norm2(x)
        x = self.conv2(F.silu(x))

        return x + residual
