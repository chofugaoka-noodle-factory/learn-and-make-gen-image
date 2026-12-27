"""Export the trained VAE decoder and one Latent DiT forward pass to ONNX."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from torch import Tensor, nn

from config import LatentDiTConfig
from utils.checkpoint import latest_checkpoint_path
from utils.model import get_latent_dit


def export_model(
    model: nn.Module,
    inputs: tuple[Tensor, ...],
    path: Path,
    input_names: list[str],
    output_name: str,
) -> None:
    torch.onnx.export(
        model,
        inputs,
        str(path),
        input_names=input_names,
        output_names=[output_name],
        dynamic_axes={name: {0: "batch"} for name in [*input_names, output_name]},
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
    onnx.checker.check_model(str(path))


@torch.no_grad()
def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?", default=Path("config/oxford_flowers_latent_dit.yaml"))
    parser.add_argument("--checkpoint", type=Path, help="Latent DiT checkpoint (default: latest in path.log_dir)")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/onnx"), help="Output directory (default: runs/onnx)")
    args = parser.parse_args()

    config = LatentDiTConfig.load(args.config)
    checkpoint_path = args.checkpoint or latest_checkpoint_path(config.path.log_dir, "checkpoint_*.pth")
    if checkpoint_path is None:
        parser.error(f"No Latent DiT checkpoint in {config.path.log_dir}; pass --checkpoint")
    if not Path(checkpoint_path).is_file():
        parser.error(f"Latent DiT checkpoint does not exist: {checkpoint_path}")
    if not Path(config.path.vae_checkpoint).is_file():
        parser.error(f"VAE checkpoint does not exist: {config.path.vae_checkpoint}")

    model = get_latent_dit(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "colors" in checkpoint and list(checkpoint["colors"]) != config.dataset.colors:
        parser.error("dataset.colors must match the checkpoint's color ID order")
    # DiT と一緒に保存された VAE をそのまま書き出し、学習時の組み合わせを保つ。
    model.load_state_dict(checkpoint["model"])
    model.eval()
    del checkpoint

    latent = torch.zeros(1, model.latent_channels, 32, 32)
    t = torch.tensor([0.5], dtype=torch.float32)
    flower_ids = torch.zeros(1, dtype=torch.int64)
    color_ids = torch.zeros(1, dtype=torch.int64)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as temp_dir:
        decoder_path = Path(temp_dir) / "decoder.onnx"
        flow_path = Path(temp_dir) / "flow.onnx"
        export_model(model.vae.decoder, (latent,), decoder_path, ["z"], "rgb")
        export_model(
            model, (latent, t, flower_ids, color_ids), flow_path, ["x_t", "t", "flower_ids", "color_ids"], "v",
        )
        for path in (decoder_path, flow_path):
            output = path.replace(args.output_dir / path.name)
            print(f"Exported {output}")


if __name__ == "__main__":
    main()
