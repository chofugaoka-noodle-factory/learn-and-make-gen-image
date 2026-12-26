import torch.nn.functional as F

from torch import nn, Tensor
from jaxtyping import Float

from models.vae.resblock import ResBlock


class Encoder(nn.Module):
    def __init__(self, hidden_channels_list: list[int], latent_channels: int):
        super().__init__()
        self.latent_channels = latent_channels

        # 3はRGBを表す
        self.input_conv = nn.Conv2d(3, hidden_channels_list[0], kernel_size=3, padding=1)
        self.downsample_blocks = nn.ModuleList()
        for in_channels, out_channels in zip(hidden_channels_list[:-1], hidden_channels_list[1:]):
            self.downsample_blocks.append(ResBlock(in_channels))
            self.downsample_blocks.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
            )

        self.last_resblocks = nn.Sequential(*[ResBlock(hidden_channels_list[-1]) for _ in range(2)])
        self.last_norm = nn.GroupNorm(num_groups=8, num_channels=hidden_channels_list[-1])
        self.output_conv = nn.Conv2d(hidden_channels_list[-1], latent_channels * 2, kernel_size=1)

    def forward(
        self, x: Float[Tensor, "B 3 H W"]
    ) -> tuple[
        Float[Tensor, "B {self.latent_channels} H_L W_L"],
        Float[Tensor, "B {self.latent_channels} H_L W_L"],
    ]:
        x = self.input_conv(x)
        for module in self.downsample_blocks:
            x = module(x)
        x = self.last_resblocks(x)
        x = self.last_norm(x)
        x = self.output_conv(F.silu(x))
        mu, logvar = x.chunk(2, dim=1)
        return mu, logvar.clamp(-20, 10)
