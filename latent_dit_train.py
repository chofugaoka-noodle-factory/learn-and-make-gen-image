"""Train a LatentDiT with Rectified Flow on Oxford Flowers images."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from jaxtyping import Float, Int
from torch import Tensor
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import LatentDiTConfig
from dataset import FlowerSample, conditioned_flowers
from models.dit.latent_dit import LatentDiT
from utils.checkpoint import latest_checkpoint_path, load_dit_checkpoint, save_dit_checkpoint
from utils.model import get_latent_dit
from utils.tools import pixels_to_device


def flow_loss(
    model: LatentDiT,
    x: Float[Tensor, "B 3 H W"],
    flower_ids: Int[Tensor, "B"],
    color_ids: Int[Tensor, "B"],
    generator: torch.Generator,
) -> Float[Tensor, ""]:
    # 凍結した VAE で、バッチの画像をその都度潜在に変換する。
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        latent = model.encode(x).float()

    # 各画像に時刻 t を一つ引き、t=0 の画像潜在から t=1 のノイズまでを直線で結ぶ。
    noise = torch.randn(latent.shape, device=x.device, generator=generator)
    t = torch.rand(len(latent), device=x.device, generator=generator)
    x_t = latent.lerp(noise, t[:, None, None, None])
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        velocity = model(x_t, t, flower_ids, color_ids)
    return model.loss(latent, noise, velocity)["total_loss"]


def train_step(
    model: LatentDiT,
    x: Float[Tensor, "B 3 H W"],
    flower_ids: Int[Tensor, "B"],
    color_ids: Int[Tensor, "B"],
    optimizer: Optimizer,
    generator: torch.Generator,
) -> Float[Tensor, ""]:
    optimizer.zero_grad(set_to_none=True)
    loss = flow_loss(model, x, flower_ids, color_ids, generator)
    loss.backward()
    optimizer.step()
    return loss


@torch.no_grad()
def validate(
    model: LatentDiT,
    test_loader: DataLoader[FlowerSample],
    device: torch.device,
    writer: SummaryWriter,
    epoch: int,
    manual_seed: int,
    sample_steps: int,
) -> None:
    model.eval()
    # 同じ画像・時刻・ノイズを使ってエポック間の変化を比較する。
    generator = torch.Generator(device=device).manual_seed(manual_seed)
    total = torch.zeros((), device=device)
    seen = 0
    for pixels, flower_ids, color_ids in test_loader:
        x = pixels_to_device(pixels, device)
        flower_ids = flower_ids.to(device, non_blocking=True)
        color_ids = color_ids.to(device, non_blocking=True)
        total += flow_loss(model, x, flower_ids, color_ids, generator) * len(x)
        if seen == 0:
            # 上段は条件を取った実画像、下段は同じ条件でノイズから生成した画像。
            count = min(len(x), 8)
            noise = torch.randn(
                (count, model.latent_channels, 32, 32), device=device, generator=generator,
            )
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                generated = model.sample(noise, flower_ids[:count], color_ids[:count], sample_steps)
            references = (x[:count] + 1) / 2
            grid = torch.cat((torch.cat(list(references), dim=2), torch.cat(list(generated), dim=2)), dim=1)
            writer.add_image("validation/reference_and_generated", grid, epoch)
        seen += len(x)
    writer.add_scalar("validation/loss", (total / seen).item(), epoch)


def train(
    config: LatentDiTConfig,
    model: LatentDiT,
    optimizer: Optimizer,
    train_loader: DataLoader[FlowerSample],
    test_loader: DataLoader[FlowerSample],
    start_epoch: int,
    step: int,
) -> None:
    run = Path(config.path.log_dir)
    device = next(model.parameters()).device
    settings = config.train
    shuffle = train_loader.generator
    assert shuffle is not None
    generator = torch.Generator(device=device)

    with SummaryWriter(run) as writer:
        config.save(run / "config.yaml")
        for epoch in range(start_epoch, settings.epochs + 1):
            model.train()
            # 再開時にも、そのエポックのシャッフル順とノイズを再現する。
            shuffle.manual_seed(settings.manual_seed + epoch)
            generator.manual_seed(settings.manual_seed + epoch)
            started = perf_counter()
            total = torch.zeros((), device=device)
            seen = 0
            for pixels, flower_ids, color_ids in train_loader:
                x = pixels_to_device(pixels, device)
                flower_ids = flower_ids.to(device, non_blocking=True)
                color_ids = color_ids.to(device, non_blocking=True)
                loss = train_step(model, x, flower_ids, color_ids, optimizer, generator)
                total += loss.detach() * len(x)
                seen += len(x)
                step += 1

            average = (total / seen).item()
            if not isfinite(average):
                raise FloatingPointError(f"Non-finite loss in epoch {epoch}")
            writer.add_scalar("train/loss", average, epoch)
            if device.type == "cuda":
                writer.add_scalar("train/peak_allocated_gib", torch.cuda.max_memory_allocated() / 2**30, epoch)
            print(f"epoch {epoch}: loss={average:.4f}, {seen / (perf_counter() - started):.1f} images/s")
            if epoch % settings.save_epochs == 0 or epoch == settings.epochs:
                save_dit_checkpoint(run / f"checkpoint_{epoch}.pth", model, optimizer, epoch, step, config.dataset.colors)
            if epoch == start_epoch or epoch % settings.validate_epochs == 0 or epoch == settings.epochs:
                validate(model, test_loader, device, writer, epoch, settings.manual_seed, settings.sample_steps)
            writer.flush()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        config = LatentDiTConfig.load(args.config)
    except (KeyError, TypeError, OSError) as error:
        parser.error(f"{args.config}: {error}")
    settings = config.train
    if min(settings.epochs, settings.batch_size, settings.validate_epochs, settings.save_epochs,
           settings.sample_steps, config.dataset.train_images, config.dataset.validation_images,
           config.model.depth, config.model.num_classes) < 1:
        parser.error("image counts, depth, class count, and training intervals must be positive")
    if not config.dataset.colors or config.dataset.colors[0] != "unknown":
        parser.error("dataset.colors must start with unknown")

    torch.manual_seed(settings.manual_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    torch.set_float32_matmul_precision("high")
    model = get_latent_dit(config).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=settings.learning_rate,
        fused=cuda,
    )

    start_epoch, step = 1, 0
    checkpoint = latest_checkpoint_path(config.path.log_dir, "checkpoint_*.pth")
    if checkpoint is not None:
        saved_epoch, step = load_dit_checkpoint(checkpoint, model, optimizer, config.dataset.colors)
        start_epoch = saved_epoch + 1
        for group in optimizer.param_groups:
            group.update(lr=settings.learning_rate, fused=cuda)
        print(f"Loaded checkpoint '{checkpoint}' ({saved_epoch} epoch)")
    elif config.path.dit_checkpoint is not None:
        load_dit_checkpoint(config.path.dit_checkpoint, model, optimizer=None, colors=config.dataset.colors)
        print(f"Loaded DiT weights from '{config.path.dit_checkpoint}'")
    if start_epoch > settings.epochs:
        print(f"Already trained through epoch {start_epoch - 1}")
        return

    train_loader = DataLoader(
        conditioned_flowers(config.dataset, "train", settings.manual_seed),
        batch_size=settings.batch_size,
        shuffle=True,
        pin_memory=cuda,
        generator=torch.Generator(),
    )
    test_loader = DataLoader(
        conditioned_flowers(config.dataset, "val", settings.manual_seed),
        batch_size=min(settings.batch_size, 16),
        pin_memory=cuda,
    )
    train(config, model, optimizer, train_loader, test_loader, start_epoch, step)


if __name__ == "__main__":
    main()
