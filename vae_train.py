"""Train a VAE or an LSGAN VAE on 256px Oxford Flowers images."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from jaxtyping import Float
from torch import Tensor
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import LossConfig, VAEConfig
from dataset import ImagePixels, OxfordFlowersDataset
from models.gan.vae_gan import VAEGAN
from utils.checkpoint import latest_checkpoint_path, load_checkpoint, save_checkpoint
from utils.model import get_model
from utils.tools import pixels_to_device


def train_step(
    model: VAEGAN,
    x: Float[Tensor, "B 3 H W"],
    optimizer: Optimizer,
    discriminator_optimizer: Optimizer,
    use_gan: bool,
    weights: LossConfig,
) -> dict[str, Float[Tensor, ""]]:
    # バッチごとに VAE の勾配をクリアする。
    optimizer.zero_grad(set_to_none=True)

    # === 1. VAE の順伝播 ===
    # CUDA では bfloat16 の混合精度を使う。再構成画像は損失計算用に float32 に戻す。
    amp = x.is_cuda
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        reconstruction, mu, logvar = model.forward_generator(x)
    reconstruction = reconstruction.float()

    if use_gan:
        # === 2. 識別器の更新 ===
        # VAE まで逆伝播しないよう、識別器の学習には detach した再構成画像を使う。
        fake = reconstruction.clamp(-1, 1)
        discriminator_optimizer.zero_grad(set_to_none=True)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
            real_coarse, real_detail, real_features = model.forward_discriminator(x)
            # generatorに勾配を伝播させないために切断(detach)する
            fake_coarse, fake_detail, _ = model.forward_discriminator(fake.detach())
        d_loss = model.loss_discriminator(real_coarse, real_detail, fake_coarse, fake_detail)["total_loss"]
        d_loss.backward()
        discriminator_optimizer.step()

        # === 3. 生成側の損失 ===
        # 更新後の識別器で偽画像を再評価し、実画像の特徴量は手順 2 のものを再利用する。
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
            fake_coarse, fake_detail, fake_features = model.forward_discriminator(fake)
        losses = model.loss_generator(
            x, reconstruction, mu, logvar, fake_coarse, fake_detail, fake_features, real_features,
            lambda_l1=weights.lambda_l1,
            lambda_kl=weights.lambda_kl,
            lambda_lpips=weights.lambda_lpips,
            lambda_adv=weights.lambda_adv,
            lambda_feature_matching=weights.lambda_feature_matching,
        )
        losses["discriminator_loss"] = d_loss
    else:
        # ウォームアップ中は L1・KL と、有効にしていれば LPIPS で VAE を学習する。
        losses = model.vae.loss(
            x, reconstruction, mu, logvar, lambda_l1=weights.lambda_l1, lambda_kl=weights.lambda_kl,
        )
        distances = model.forward_lpips(x, reconstruction)
        if distances is not None:
            losses["lpips_loss"] = distances.mean()
            losses["total_loss"] = losses["total_loss"] + weights.lambda_lpips * losses["lpips_loss"]

    # === 4. VAE の更新 ===
    # 生成側の勾配が識別器にも溜まるので、次の識別器更新の前に zero_grad() で消す。
    losses["total_loss"].backward()
    optimizer.step()
    return losses


@torch.no_grad()
def validate(
    model: VAEGAN,
    test_loader: DataLoader[ImagePixels],
    device: torch.device,
    writer: SummaryWriter,
    epoch: int,
) -> None:
    model.eval()
    psnr: list[Float[Tensor, "B"]] = []
    lpips: list[Float[Tensor, "B"]] = []
    for batch in test_loader:
        x = pixels_to_device(batch, device)
        # 検証では事後平均 μ から再構成し、潜在のサンプリングによるばらつきを避ける。
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            mu, _ = model.vae.encode(x)
            reconstruction = model.vae.decode(mu)
        reconstruction = reconstruction.float().clamp(-1, 1)
        mse = (x - reconstruction).square().mean(dim=(1, 2, 3))
        psnr.append(-10 * (mse / 4).clamp_min(1e-10).log10())
        distances = model.forward_lpips(x, reconstruction)
        if distances is not None:
            lpips.append(distances.flatten())
        # 最初のバッチから元画像と再構成画像を上下に並べて記録する。
        if len(psnr) == 1:
            originals = torch.cat(list(x[:8]), dim=2)
            reconstructed = torch.cat(list(reconstruction[:8]), dim=2)
            grid = torch.cat((originals, reconstructed), dim=1)
            writer.add_image("validation/original_and_reconstruction", grid.add(1).div(2), epoch)
    writer.add_scalar("validation/psnr", torch.cat(psnr).mean().item(), epoch)
    if lpips:
        writer.add_scalar("validation/lpips", torch.cat(lpips).mean().item(), epoch)


def train(
    config: VAEConfig,
    model: VAEGAN,
    optimizer: Optimizer,
    discriminator_optimizer: Optimizer,
    train_loader: DataLoader[ImagePixels],
    test_loader: DataLoader[ImagePixels],
    start_epoch: int,
    step: int,
) -> None:
    run = Path(config.path.log_dir)
    device = next(model.parameters()).device
    settings = config.train
    shuffle = train_loader.generator
    assert shuffle is not None
    tags = {
        "total_loss": "loss", "recon_loss": "l1", "kl_loss": "kl",
        "adv_loss": "gan", "discriminator_loss": "discriminator",
        "lpips_loss": "lpips", "feature_matching_loss": "feature_matching",
    }

    with SummaryWriter(run) as writer:
        # 学習時に使った設定を TensorBoard のログと同じ場所に保存する。
        config.save(run / "config.yaml")
        for epoch in range(start_epoch, settings.epochs + 1):
            model.train()
            # 再開しても同じエポックでは同じ順番でデータを読む。
            shuffle.manual_seed(settings.manual_seed + epoch)
            started = perf_counter()
            totals: dict[str, Float[Tensor, ""]] = {}
            seen = 0
            use_gan = epoch > settings.warmup_epochs
            for pixels in train_loader:
                # uint8 の画像をデバイスに転送し、学習用の [-1, 1] に正規化する。
                x = pixels_to_device(pixels, device)
                losses = train_step(model, x, optimizer, discriminator_optimizer, use_gan, settings.loss)
                # バッチの平均を画像枚数で重み付けして、最後の端数まで正しく集計する。
                for name, loss in losses.items():
                    totals[name] = totals.get(name, 0) + loss.detach() * len(x)
                seen += len(x)
                step += 1

            # === エポック終了時の処理 ===
            averages = {name: (total / seen).item() for name, total in totals.items()}
            if not all(isfinite(value) for value in averages.values()):
                raise FloatingPointError(f"Non-finite loss in epoch {epoch}")
            for name, value in averages.items():
                writer.add_scalar(f"train/{tags[name]}", value, epoch)
            if device.type == "cuda":
                writer.add_scalar("train/peak_allocated_gib", torch.cuda.max_memory_allocated() / 2**30, epoch)
            print(f"epoch {epoch}: loss={averages['total_loss']:.4f}, {seen / (perf_counter() - started):.1f} images/s")
            # ウォームアップ終了時にも保存し、GAN を加える前の重みを残す。
            if epoch % settings.save_epochs == 0 or epoch in (settings.warmup_epochs, settings.epochs):
                checkpoint = run / f"checkpoint_{epoch}.pth"
                save_checkpoint(checkpoint, model, optimizer, discriminator_optimizer, epoch, step, config.model)
            if epoch == start_epoch or epoch % settings.validate_epochs == 0 or epoch == settings.epochs:
                validate(model, test_loader, device, writer, epoch)
            writer.flush()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    # YAML からモデルと学習の設定を読み込む。
    try:
        config = VAEConfig.load(args.config)
    except (KeyError, TypeError, OSError) as error:
        parser.error(f"{args.config}: {error}")
    settings = config.train
    if config.dataset.image_size < 8 or config.dataset.image_size % 8:
        parser.error("dataset.image_size must be a positive multiple of 8")
    if min(config.dataset.train_images, config.dataset.validation_images) < 1:
        parser.error("dataset image counts must be positive")
    if min(settings.epochs, settings.batch_size, config.model.latent_channels,
           settings.validate_epochs, settings.save_epochs) < 1:
        parser.error("epochs, batch size, latent channels, and intervals must be positive")
    if settings.warmup_epochs < 0 or len(config.model.widths) != 4 or any(
        width <= 0 or width % 8 for width in config.model.widths
    ):
        parser.error("warmup must be nonnegative and widths must contain four positive multiples of 8")
    d_widths = config.model.discriminator_widths
    d_strides = config.model.discriminator_strides
    if len(d_widths) < 2 or len(d_widths) != len(d_strides) or min(*d_widths, *d_strides) < 1:
        parser.error("discriminator_widths and discriminator_strides must have at least two positive entries each and match in length")

    checkpoint = latest_checkpoint_path(config.path.log_dir, "checkpoint_*.pth")

    # 乱数シードを固定し、CUDA があれば GPU を使う。
    torch.manual_seed(settings.manual_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    torch.set_float32_matmul_precision("high")
    model = get_model(config).to(device, memory_format=torch.channels_last)
    # VAE と識別器を交互に更新するため、それぞれに optimizer を作る。
    optimizer = torch.optim.AdamW(model.vae.parameters(), lr=settings.learning_rate, fused=cuda)
    discriminator = model.discriminator
    # 旧 PatchGAN の optimizer を読み込めるよう、detail head を別のパラメータグループにする。
    discriminator_optimizer = torch.optim.Adam(
        [
            {"params": [*discriminator.convs.parameters(), *discriminator.coarse_head.parameters()]},
            {"params": discriminator.detail_head.parameters()},
        ],
        lr=settings.learning_rate, betas=(0.5, 0.99), fused=cuda,
    )

    # チェックポイントがあれば、保存済みエポックの次から再開する。
    start_epoch, step = 1, 0
    if checkpoint is not None:
        saved_epoch, step = load_checkpoint(
            checkpoint, model, optimizer, discriminator_optimizer,
        )
        start_epoch = saved_epoch + 1
        print(f"Loaded checkpoint '{checkpoint}' ({saved_epoch} epoch)")
        for optim in (optimizer, discriminator_optimizer):
            for group in optim.param_groups:
                group.update(lr=settings.learning_rate, fused=cuda)
    if start_epoch > settings.epochs:
        print(f"Already trained through epoch {start_epoch - 1}")
        return

    # 学習データはシャッフルし、検証画像は毎回同じ順序で確認する。
    train_loader = DataLoader(
        OxfordFlowersDataset(config.dataset, "train", settings.manual_seed),
        batch_size=settings.batch_size,
        shuffle=True,
        pin_memory=cuda,
        generator=torch.Generator(),
    )
    test_loader = DataLoader(
        OxfordFlowersDataset(config.dataset, "val", settings.manual_seed),
        batch_size=min(settings.batch_size, 16),
        pin_memory=cuda,
    )
    train(
        config, model, optimizer, discriminator_optimizer, train_loader, test_loader,
        start_epoch, step,
    )


if __name__ == "__main__":
    main()
