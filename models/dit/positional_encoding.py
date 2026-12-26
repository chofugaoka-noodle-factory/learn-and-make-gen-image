import torch
from jaxtyping import Float
from torch import nn, Tensor


class PositionalEncoding(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.width = width

    def forward(self, position: Float[Tensor, "N"]) -> Float[Tensor, "N {self.width}"]:
        i = torch.arange(self.width, dtype=torch.float32, device=position.device)
        angle_rates = 1 / torch.pow(10000, (2 * (i // 2)) / self.width)
        angle_rads = position.float()[:, None] * angle_rates
        encoding = torch.empty_like(angle_rads)
        encoding[:, 0::2] = angle_rads[:, 0::2].sin()
        encoding[:, 1::2] = angle_rads[:, 1::2].cos()
        return encoding
