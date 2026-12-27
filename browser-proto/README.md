# 花の画像生成デモ

学習済みの Latent DiT と VAE デコーダを ONNX Runtime Web で実行します。花の種類、色、シードから、256 × 256 の画像を生成できます。

## 起動

リポジトリのルートで、学習済みチェックポイントからモデルを書き出します。既定の設定では VAE の `checkpoint_500.pth` と、最新の Latent DiT チェックポイントを使います。

```sh
uv run --locked python export_onnx.py --output-dir browser-proto/web/public/models
cd browser-proto/web
npm ci
npm run dev
```

Vite が表示した URL をブラウザで開き、花と色を選んで「生成」を押します。特定の DiT チェックポイントを使う場合は、書き出し時に `--checkpoint` でそのパスを指定します。

公開用のビルドは `browser-proto/web` で `npm run build` を実行します。生成した ONNX ファイルも `dist/models/` にコピーされます。

## 推論

`flow.onnx` は `t = 1` から `t = 0` に向けて各時刻の速度を予測します。デモは `x_t -= v / steps` で潜在を更新し、最後に `decoder.onnx` で RGB 画像に変換します。
