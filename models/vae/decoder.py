import torch.nn.functional as F

from torch import nn, Tensor
from jaxtyping import Float

from models.vae.resblock import ResBlock


class Decoder(nn.Module):
    def __init__(self, hidden_channels_list: list[int], latent_channels: int):
        super().__init__()
        self.latent_channels = latent_channels

        decoder_channels = hidden_channels_list[::-1]
        self.input_conv = nn.Conv2d(latent_channels, decoder_channels[0], kernel_size=3, padding=1)
        self.first_resblocks = nn.Sequential(
            ResBlock(decoder_channels[0]),
            ResBlock(decoder_channels[0]),
        )
        self.upsample_blocks = nn.ModuleList()
        for in_channels, out_channels in zip(decoder_channels[:-1], decoder_channels[1:]):
            self.upsample_blocks.extend([
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                ResBlock(out_channels),
            ])

        self.last_norm = nn.GroupNorm(num_groups=8, num_channels=decoder_channels[-1])
        self.output_conv = nn.Conv2d(decoder_channels[-1], 3, kernel_size=3, padding=1)

    def forward(
        self, x: Float[Tensor, "B {self.latent_channels} H_L W_L"]
    ) -> Float[Tensor, "B 3 H W"]:
        x = self.input_conv(x)
        x = self.first_resblocks(x)
        for module in self.upsample_blocks:
            x = module(x)
        x = self.last_norm(x)
        return self.output_conv(F.silu(x))
