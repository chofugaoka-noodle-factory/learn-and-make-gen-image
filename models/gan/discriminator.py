import torch.nn.functional as F

from jaxtyping import Float
from torch import nn, Tensor

class Discriminator(nn.Module):
    def __init__(self, hidden_channels_list: list[int], stride_list: list[int]):
        super().__init__()

        self.convs = nn.ModuleList(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=stride, padding=1)
            for in_channels, out_channels, stride in zip(
                (3, *hidden_channels_list[:-1]), hidden_channels_list, stride_list
            )
        )
        self.coarse_head = nn.Conv2d(hidden_channels_list[-1], 1, kernel_size=4, padding=1)
        self.detail_head = nn.Conv2d(hidden_channels_list[1], 1, kernel_size=5, padding=2)

    def forward(
        self, x: Float[Tensor, "B 3 H W"]
    ) -> tuple[
        Float[Tensor, "B 1 H_coarse W_coarse"],
        Float[Tensor, "B 1 H_detail W_detail"],
        list[Tensor],
    ]:
        features: list[Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), negative_slope=0.2)
            features.append(x)

        coarse = self.coarse_head(features[-1])
        detail = self.detail_head(features[1])
        return coarse, detail, features
