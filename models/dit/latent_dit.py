import torch
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import nn, Tensor

from models.dit.dit_block import DiTBlock
from models.dit.positional_encoding import PositionalEncoding
from models.vae.vae import VAE


class LatentDiT(nn.Module):
    def __init__(
        self,
        vae: VAE,
        depth: int,
        width: int,
        num_heads: int,
        num_classes: int,
        num_colors: int,
    ):
        super().__init__()
        if width < 4 or width % 4 != 0:
            raise ValueError("width must be a positive multiple of 4 for 2D positional encoding")
        self.vae = vae.requires_grad_(False).eval()
        self.latent_channels = vae.latent_channels
        self.patch = nn.Conv2d(self.latent_channels, width, kernel_size=2, stride=2)

        # 縦と横にそれぞれ半分のチャネルを使い、パッチの順序に合わせて並べる。
        axis = PositionalEncoding(width // 2)(torch.arange(16, dtype=torch.float32))
        rows = axis[:, None, :].expand(-1, 16, -1)
        columns = axis[None, :, :].expand(16, -1, -1)
        self.register_buffer("position", torch.cat((rows, columns), dim=-1).flatten(0, 1))

        self.time_encoding = PositionalEncoding(width)
        self.time_mlp = nn.Sequential(
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.flower_embedding = nn.Embedding(num_classes, width)
        # 色 ID 0 は unknown。同じ花の色指定なしの条件として扱う。
        self.color_embedding = nn.Embedding(num_colors, width, padding_idx=0)
        self.blocks = nn.ModuleList(DiTBlock(width, num_heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 4 * self.latent_channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.pixel_shuffle = nn.PixelShuffle(2)

    @torch.no_grad()
    def encode(
        self,
        images: Float[Tensor, "B 3 H W"],
    ) -> Float[Tensor, "B {self.latent_channels} 32 32"]:
        self.vae.eval()
        mu, _ = self.vae.encode(images)
        return mu

    @torch.no_grad()
    def decode(
        self,
        latent: Float[Tensor, "B {self.latent_channels} 32 32"],
    ) -> Float[Tensor, "B 3 H W"]:
        self.vae.eval()
        return self.vae.decode(latent)

    def forward(
        self,
        x_t: Float[Tensor, "B {self.latent_channels} 32 32"],
        t: Float[Tensor, "B"],
        flower_ids: Int[Tensor, "B"],
        color_ids: Int[Tensor, "B"],
    ) -> Float[Tensor, "B {self.latent_channels} 32 32"]:
        patches = self.patch(x_t)
        tokens = patches.flatten(2).transpose(1, 2) + self.position.to(patches.dtype)

        time = self.time_mlp(self.time_encoding(t.float() * 1000).to(tokens.dtype))
        condition = time + self.flower_embedding(flower_ids) + self.color_embedding(color_ids)
        for block in self.blocks:
            tokens = block(tokens, condition)

        patches = self.output(self.norm(tokens)).transpose(1, 2).unflatten(2, (16, 16))
        # PixelShuffle(2) はパッチ内の縦・横の位置をチャネル軸から空間軸へ移す。
        # batch, channels, height, width = patches.shape
        # x = patches.reshape(batch, channels // 4, 2, 2, height, width)
        # x = x.permute(0, 1, 4, 2, 5, 3)
        # x = x.reshape(batch, channels // 4, height * 2, width * 2)
        return self.pixel_shuffle(patches)

    def loss(
        self,
        latent: Float[Tensor, "B {self.latent_channels} 32 32"],
        noise: Float[Tensor, "B {self.latent_channels} 32 32"],
        predicted_velocity: Float[Tensor, "B {self.latent_channels} 32 32"],
    ) -> dict[str, Float[Tensor, ""]]:
        # x_t = (1 - t) * latent + t * noise の時間微分を教師にする。
        target_velocity = noise.float() - latent.float()
        return {"total_loss": F.mse_loss(predicted_velocity.float(), target_velocity)}

    @torch.no_grad()
    def sample(
        self,
        noise: Float[Tensor, "B {self.latent_channels} 32 32"],
        flower_ids: Int[Tensor, "B"],
        color_ids: Int[Tensor, "B"],
        steps: int,
    ) -> Float[Tensor, "B 3 H W"]:
        if steps < 1:
            raise ValueError("steps must be positive")
        # t=1 のノイズから t=0 の画像潜在まで Euler 法で逆向きに積分する。
        x_t = noise
        for step in range(steps):
            t = x_t.new_full((len(x_t),), (steps - step) / steps, dtype=torch.float32)
            x_t = x_t - self(x_t, t, flower_ids, color_ids) / steps
        return ((self.decode(x_t).float() + 1) / 2).clamp(0, 1)
