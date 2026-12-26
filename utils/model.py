import torch

from config import LatentDiTConfig, VAEConfig
from models.dit.latent_dit import LatentDiT
from models.gan.vae_gan import VAEGAN
from models.vae.vae import VAE


def get_model(config: VAEConfig) -> VAEGAN:
    return VAEGAN(
        config.model.widths,
        config.model.latent_channels,
        config.model.discriminator_widths,
        config.model.discriminator_strides,
        use_lpips=config.model.use_lpips,
    )


def get_latent_dit(config: LatentDiTConfig) -> LatentDiT:
    checkpoint = torch.load(config.path.vae_checkpoint, map_location="cpu", weights_only=True)
    widths = list(checkpoint["widths"])
    if config.dataset.image_size != 32 * 2 ** (len(widths) - 1):
        raise ValueError("dataset.image_size and VAE widths must produce 32 x 32 latents")
    vae = VAE(widths, checkpoint["latent_channels"])
    vae.load_state_dict(checkpoint["model"])
    return LatentDiT(
        vae,
        config.model.depth,
        config.model.width,
        config.model.num_heads,
        config.model.num_classes,
        num_colors=len(config.dataset.colors),
    )
