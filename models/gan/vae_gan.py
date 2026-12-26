import torch
import torch.nn.functional as F

from jaxtyping import Float
from torch import nn, Tensor

from models.gan.discriminator import Discriminator
from models.vae.vae import VAE


class VAEGAN(nn.Module):
    def __init__(
        self,
        vae_hidden_channels_list: list[int],
        latent_channels: int,
        discriminator_hidden_channels_list: list[int],
        discriminator_stride_list: list[int],
        use_lpips: bool,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.vae = VAE(vae_hidden_channels_list, latent_channels)
        self.discriminator = Discriminator(discriminator_hidden_channels_list, discriminator_stride_list)
        self.lpips: nn.Module | None = None
        if use_lpips:
            from lpips import LPIPS
            # LPIPSはニューラルネットワークなので、誤ってパラメータを更新しないようにrequires_grad_(False)をつける
            self.lpips = LPIPS(net="alex").requires_grad_(False).eval()

    def forward_generator(
        self, x: Float[Tensor, "B 3 H W"]
    ) -> tuple[
        Float[Tensor, "B 3 H W"],
        Float[Tensor, "B {self.latent_channels} H_L W_L"],
        Float[Tensor, "B {self.latent_channels} H_L W_L"],
    ]:
        return self.vae(x)

    def forward_discriminator(
        self, x: Float[Tensor, "B 3 H W"]
    ) -> tuple[
        Float[Tensor, "B 1 H_coarse W_coarse"],
        Float[Tensor, "B 1 H_detail W_detail"],
        list[Tensor],
    ]:
        return self.discriminator(x)

    def forward_lpips(
        self,
        x: Float[Tensor, "B 3 H W"],
        recon_x: Float[Tensor, "B 3 H W"],
    ) -> Float[Tensor, "B 1 1 1"] | None:
        if self.lpips is None:
            return None
        # VAEGAN.train()を叩くとlpipsもtrainモードになるのでevalを毎回叩く
        self.lpips.eval()
        return self.lpips(recon_x.float().clamp(-1, 1), x.float())

    def loss_generator(
        self,
        x: Float[Tensor, "B 3 H W"],
        recon_x: Float[Tensor, "B 3 H W"],
        mu: Float[Tensor, "B {self.latent_channels} H_L W_L"],
        logvar: Float[Tensor, "B {self.latent_channels} H_L W_L"],
        fake_coarse: Float[Tensor, "B 1 H_coarse W_coarse"],
        fake_detail: Float[Tensor, "B 1 H_detail W_detail"],
        fake_features: list[Tensor],
        real_features: list[Tensor],
        *,
        lambda_l1: float,
        lambda_kl: float,
        lambda_lpips: float,
        lambda_adv: float,
        lambda_feature_matching: float,
    ) -> dict[str, Float[Tensor, ""]]:
        losses = self.vae.loss(
            x,
            recon_x,
            mu,
            logvar,
            lambda_l1=lambda_l1,
            lambda_kl=lambda_kl,
        )
        lpips_distances = self.forward_lpips(x, recon_x)
        if lpips_distances is not None:
            lpips_loss = lpips_distances.mean()
            losses["lpips_loss"] = lpips_loss
            losses["total_loss"] = losses["total_loss"] + lambda_lpips * lpips_loss

        coarse_loss = 0.5 * (fake_coarse.float() - 1).square().mean()
        detail_loss = 0.5 * (fake_detail.float() - 1).square().mean()
        adv_loss = (coarse_loss + detail_loss) / 2
        losses["adv_loss"] = adv_loss
        losses["total_loss"] = losses["total_loss"] + lambda_adv * adv_loss

        feature_matching_loss = torch.stack([
            F.l1_loss(fake.float(), real.detach().float())
            for fake, real in zip(fake_features, real_features)
        ]).mean()
        losses["feature_matching_loss"] = feature_matching_loss
        losses["total_loss"] = losses["total_loss"] + lambda_feature_matching * feature_matching_loss
        return losses

    def loss_discriminator(
        self,
        real_coarse: Float[Tensor, "B 1 H_coarse W_coarse"],
        real_detail: Float[Tensor, "B 1 H_detail W_detail"],
        fake_coarse: Float[Tensor, "B 1 H_coarse W_coarse"],
        fake_detail: Float[Tensor, "B 1 H_detail W_detail"],
    ) -> dict[str, Float[Tensor, ""]]:
        real_loss = 0.5 * (
            (real_coarse.float() - 1).square().mean() + (real_detail.float() - 1).square().mean()
        )
        fake_loss = 0.5 * (fake_coarse.float().square().mean() + fake_detail.float().square().mean())
        return {
            "total_loss": 0.5 * (real_loss + fake_loss),
            "real_loss": real_loss,
            "fake_loss": fake_loss,
        }
