import math

import torch
import torch.nn.functional as F

from torch import nn, Tensor
from jaxtyping import Float

from models.vae.decoder import Decoder
from models.vae.encoder import Encoder


def kl_divergence_normal(
    mu_p: Float[Tensor, "..."],
    logvar_p: Float[Tensor, "..."],
    mu_q: float,
    var_q: float,
) -> Float[Tensor, "..."]:
    return 0.5 * (
        (logvar_p.exp() + (mu_p - mu_q).square()) / var_q
        - 1 - logvar_p + math.log(var_q)
    )


class VAE(nn.Module):
    def __init__(self, hidden_channels_list: list[int], latent_channels: int):
        super().__init__()
        self.latent_channels = latent_channels
        self.encoder = Encoder(hidden_channels_list, latent_channels)
        self.decoder = Decoder(hidden_channels_list, latent_channels)

    def encode(
        self, x: Float[Tensor, "B 3 H W"]
    ) -> tuple[
        Float[Tensor, "B {self.latent_channels} H_L W_L"],
        Float[Tensor, "B {self.latent_channels} H_L W_L"],
    ]:
        return self.encoder(x)

    def z_sample(
        self, x: Float[Tensor, "B 3 H W"]
    ) -> Float[Tensor, "B {self.latent_channels} H_L W_L"]:
        mu, logvar = self.encode(x)
        return self._reparameterize(mu, logvar)

    def _reparameterize(
        self,
        mu: Float[Tensor, "B {self.latent_channels} H_L W_L"],
        logvar: Float[Tensor, "B {self.latent_channels} H_L W_L"],
    ) -> Float[Tensor, "B {self.latent_channels} H_L W_L"]:
        """reparametarization trick"""
        std = (0.5 * logvar).exp()
        return mu + std * torch.randn_like(mu)

    def decode(
        self, z: Float[Tensor, "B {self.latent_channels} H_L W_L"]
    ) -> Float[Tensor, "B 3 H W"]:
        return self.decoder(z)

    def forward(
        self, x: Float[Tensor, "B 3 H W"]
    ) -> tuple[
        Float[Tensor, "B 3 H W"],
        Float[Tensor, "B {self.latent_channels} H_L W_L"],
        Float[Tensor, "B {self.latent_channels} H_L W_L"],
    ]:
        mu, logvar = self.encode(x)
        z = self._reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

    def loss(
        self,
        x: Float[Tensor, "B 3 H W"],
        recon_x: Float[Tensor, "B 3 H W"],
        mu: Float[Tensor, "B {self.latent_channels} H_L W_L"],
        logvar: Float[Tensor, "B {self.latent_channels} H_L W_L"],
        *,
        lambda_l1: float,
        lambda_kl: float,
    ) -> dict[str, Float[Tensor, ""]]:
        recon_loss = F.l1_loss(recon_x, x)
        if logvar.dtype in (torch.float16, torch.bfloat16):
            mu, logvar = mu.float(), logvar.float()
        kl_loss = kl_divergence_normal(mu, logvar, mu_q=0.0, var_q=1.0).mean()
        return {
            "total_loss": lambda_l1 * recon_loss + lambda_kl * kl_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
        }
