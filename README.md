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
