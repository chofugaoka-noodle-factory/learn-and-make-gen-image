from config import VAEConfig
from models.gan.vae_gan import VAEGAN


def get_model(config: VAEConfig) -> VAEGAN:
    return VAEGAN(
        config.model.widths,
        config.model.latent_channels,
        config.model.discriminator_widths,
        config.model.discriminator_strides,
        use_lpips=config.model.use_lpips,
    )
