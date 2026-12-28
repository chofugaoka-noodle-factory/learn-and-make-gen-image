# 学習設定

[oxford_flowers_vae.yaml](oxford_flowers_vae.yaml) は VAE-GAN の設定、[oxford_flowers_latent_dit.yaml](oxford_flowers_latent_dit.yaml) は Latent DiT の設定です。
項目を追加する場合は、YAML と [config.py](../config.py) の対応するデータクラスを編集します。

## VAE-GAN

```yaml
dataset:
  # Hugging Face のデータセット ID。
  repo: "kaiyuyue/oxford-flowers-102-captions"
  # 学習と検証に使う正方形画像の一辺（ピクセル）。
  image_size: 256
  # train スプリットの画像数。実際の件数と一致させる。
  train_images: 7169
  # val スプリットから選ぶ検証画像の上限。
  validation_images: 128
path:
  # チェックポイントと TensorBoard ログの保存先。
  log_dir: "runs/vae-lsgan"
model:
  # VAE の潜在空間のチャネル数。
  latent_channels: 8
  # VAE の解像度ごとのチャネル数。8 の倍数を4つ指定する。
  widths: [48, 96, 128, 192]
  # 識別器の各畳み込み層のチャネル数とストライド。配列の長さを揃える。
  discriminator_widths: [32, 64, 128, 256]
  discriminator_strides: [2, 2, 2, 1]
  # LPIPS を学習と検証に使う。
  use_lpips: true
train:
  # モデルの初期化、学習データの並び順、検証画像の選択に使う乱数シード。
  manual_seed: 42
  # 学習を終える総エポック数。
  epochs: 500
  # VAE だけを学習するエポック数。101エポック目から識別器も学習する。
  warmup_epochs: 100
  # 1バッチの画像数と、VAE および識別器の学習率。
  batch_size: 16
  learning_rate: 0.0002
  # 検証とチェックポイント保存の間隔（エポック数）。
  validate_epochs: 2
  save_epochs: 100
  # VAE の目的関数を構成する各損失の重み。
  loss:
    lambda_l1: 1.0
    lambda_kl: 0.001
    lambda_lpips: 0.1
    lambda_adv: 0.05
    lambda_feature_matching: 0.1
```

`lambda_adv` と `lambda_feature_matching` は、識別器の学習が始まってから有効になります。

## Latent DiT

```yaml
dataset:
  repo: "kaiyuyue/oxford-flowers-102-captions"
  # VAE で 32 × 32 の潜在になる画像サイズ。
  image_size: 256
  train_images: 7169
  validation_images: 128
  # 色 ID の順番。先頭の unknown は色の指定なしを表す。
  colors: [unknown, red, pink, orange, yellow, white, purple, blue]
path:
  log_dir: "runs/flowers-latent-dit"
  # 学習中は、この VAE の重みを固定する。
  vae_checkpoint: "runs/vae-lsgan/checkpoint_500.pth"
  # 保存先に再開用チェックポイントがないときに使う DiT の初期重み。
  dit_checkpoint: null
model:
  # DiT ブロック数、隠れ層の幅、Attention のヘッド数、花のクラス数。
  depth: 8
  width: 384
  num_heads: 4
  num_classes: 102
train:
  manual_seed: 42
  epochs: 1000
  batch_size: 32
  learning_rate: 0.0002
  validate_epochs: 10
  save_epochs: 100
  # 検証画像を生成するときの Euler 法のステップ数。
  sample_steps: 32
```

## チェックポイントからの再開

`path.log_dir` に `checkpoint_*.pth` があると、学習スクリプトは最新のチェックポイントから再開します。
1000エポックまで学習した Latent DiT をさらに1000エポック学習するには、同じ `path.log_dir` のまま `train.epochs` を `2000` に変更します。
新規学習には新しい `path.log_dir` を指定します。
実行コマンドは[リポジトリの README](../README.md)を参照してください。
