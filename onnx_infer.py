"""Generate a flower image and a denoising contact sheet with ONNX Runtime."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from config import LatentDiTConfig


def decode(decoder: ort.InferenceSession, latent: np.ndarray) -> Image.Image:
    rgb, = decoder.run(["rgb"], {"z": latent})
    pixels = np.clip((rgb[0].transpose(1, 2, 0) + 1) * 0.5, 0, 1)
    return Image.fromarray(np.rint(pixels * 255).astype(np.uint8))


def generate(
    flow: ort.InferenceSession,
    decoder: ort.InferenceSession,
    flower_id: int,
    color_id: int,
    steps: int,
    seed: int,
) -> tuple[Image.Image, Image.Image]:
    latent_input = next(value for value in flow.get_inputs() if value.name == "x_t")
    shape = latent_input.shape[1:]
    if len(shape) != 3 or any(not isinstance(size, int) or size < 1 for size in shape):
        raise ValueError("flow.onnx must have a fixed channel count and spatial shape for x_t")

    latent = np.random.default_rng(seed).standard_normal((1, *shape), dtype=np.float32)
    flower_ids = np.array([flower_id], dtype=np.int64)
    color_ids = np.array([color_id], dtype=np.int64)

    image = decode(decoder, latent)
    width, height = image.size
    columns = min(6, steps + 1)
    rows = (steps + columns) // columns
    tile_height = height + 22
    progress = Image.new("RGB", (columns * width, rows * tile_height), "#202020")
    draw = ImageDraw.Draw(progress)

    for step in range(steps + 1):
        time = (steps - step) / steps
        row, column = divmod(step, columns)
        x, y = column * width, row * tile_height
        progress.paste(image, (x, y))
        draw.text((x + 6, y + height + 4), f"step {step}/{steps}  t={time:.3f}", fill="white")
        if step == steps:
            break
        velocity, = flow.run(["v"], {
            "x_t": latent,
            "t": np.array([time], dtype=np.float32),
            "flower_ids": flower_ids,
            "color_ids": color_ids,
        })
        # t=1 のノイズから t=0 の画像潜在へ Euler 法で進める。
        latent -= velocity / np.float32(steps)
        image = decode(decoder, latent)

    return image, progress


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("runs/onnx"), help="Directory containing flow.onnx and decoder.onnx")
    parser.add_argument("--config", type=Path, default=Path("config/oxford_flowers_latent_dit.yaml"), help="Matching Latent DiT training config")
    parser.add_argument("--flower-id", type=int, required=True, help="Zero-based flower class ID")
    parser.add_argument("--color-id", type=int, default=0, help="Color ID in dataset.colors (default: 0, unknown)")
    parser.add_argument("--steps", type=int, help="Number of denoising steps (default: config train.sample_steps)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/onnx-infer"), help="PNG output directory (default: runs/onnx-infer)")
    args = parser.parse_args()

    config = LatentDiTConfig.load(args.config)
    steps = config.train.sample_steps if args.steps is None else args.steps
    if steps < 1:
        parser.error("--steps must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if not 0 <= args.flower_id < config.model.num_classes:
        parser.error(f"--flower-id must be in [0, {config.model.num_classes - 1}]")
    if not 0 <= args.color_id < len(config.dataset.colors):
        parser.error(f"--color-id must be in [0, {len(config.dataset.colors) - 1}]")

    flow_path = args.model_dir / "flow.onnx"
    decoder_path = args.model_dir / "decoder.onnx"
    for path in (flow_path, decoder_path):
        if not path.is_file():
            parser.error(f"ONNX model does not exist: {path}")

    providers = ["CPUExecutionProvider"]
    flow = ort.InferenceSession(str(flow_path), providers=providers)
    decoder = ort.InferenceSession(str(decoder_path), providers=providers)
    final, progress = generate(flow, decoder, args.flower_id, args.color_id, steps, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, image in (("generated.png", final), ("denoising.png", progress)):
        path = args.output_dir / name
        image.save(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
