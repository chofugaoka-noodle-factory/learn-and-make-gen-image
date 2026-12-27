# learn-and-make-gen-image

『生成AI技術を総動員して花の写真を生成するAIを作ろう』のサンプルコードです。Oxford Flowers 102 を題材に、VAE-GAN と Latent DiT を実装します。

## セットアップ

このリポジトリでは Python 3.13.11 と uv を使います。

```sh
uv sync --locked
```

## VAE-GAN の学習

```sh
uv run --locked python vae_train.py config/oxford_flowers_vae.yaml
```

既定では、最初の100エポックで VAE を学習し、101エポック目から LSGAN と Feature Matching を加えます。学習条件と保存先は [VAE-GAN の設定](config/oxford_flowers_vae.yaml)で変更できます。同じ保存先でコマンドを実行すると、最新のチェックポイントから再開します。

```sh
uv run --locked tensorboard --logdir runs --host 127.0.0.1
```

## Latent DiT の学習

Linux・Windows の x86-64 環境では、セットアップ時に CUDA 12.8 版の PyTorch と xFormers が入ります。xFormers が利用できない環境では PyTorch の SDPA を使います。

VAE-GAN の学習で作成したチェックポイントを [Latent DiT の設定](config/oxford_flowers_latent_dit.yaml)の `path.vae_checkpoint` に指定します。既定値は `runs/vae-lsgan/checkpoint_500.pth` です。

```sh
uv run --locked python latent_dit_train.py config/oxford_flowers_latent_dit.yaml
```

学習済みの VAE を固定し、花の種類と色を条件として、潜在空間で Rectified Flow を学習します。

## ONNX への書き出し

```sh
uv run --locked python export_onnx.py config/oxford_flowers_latent_dit.yaml
```

設定の `path.vae_checkpoint` から VAE の構成を読み、`path.log_dir` の最新の DiT チェックポイントから両方のモデルの重みを読み込みます。`--checkpoint` で DiT のチェックポイント、`--output-dir` で出力先（既定は `runs/onnx`）を指定できます。

| ファイル | 入力 | 出力 |
| --- | --- | --- |
| `decoder.onnx` | 潜在 `z`（float32、`[B, C, 32, 32]`） | 生の RGB `rgb`（float32、`[B, 3, 256, 256]`） |
| `flow.onnx` | 潜在 `x_t`（float32、`[B, C, 32, 32]`）、時刻 `t`（float32、`[B]`）、花と色の ID `flower_ids`・`color_ids`（int64、`[B]`） | 速度 `v`（float32、`[B, C, 32, 32]`） |

既定のモデルでは `C = 8` です。生成時はノイズを `t = 1` から `t = 0` に進め、各ステップで `x_t -= v / steps` と更新します。デコード後は `(rgb + 1) / 2` を `[0, 1]` に収めて表示します。
