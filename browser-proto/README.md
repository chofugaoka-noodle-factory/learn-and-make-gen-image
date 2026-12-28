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

## キャッシュとオフライン生成

初回の生成時に2つの ONNX ファイルを取得し、ブラウザのストレージに保存します。同じモデルを使う次回以降の生成では、このキャッシュを読み込みます。重みを更新した場合は、書き出し後に開発サーバーを再起動するか、公開用ビルドを作り直してください。新しい版を保存すると、同じファイルの旧版を削除します。

HTTPS または localhost で公開用ビルドを開くと、ページと実行に必要なファイルもキャッシュします。オンラインで一度生成を完了したあとなら、オフラインでページを開き直して生成できます。ローカルで試す場合は `npm run build` のあとに `npm run preview` を使います。

## 推論

`flow.onnx` は `t = 1` から `t = 0` に向けて各時刻の速度を予測します。デモは `x_t -= v / steps` で潜在を更新します。
初期ノイズと各ステップ後の潜在を `decoder.onnx` で RGB 画像に変換し、生成中に順に描画します。
生成後は画像の下の「生成ステップ」で、その回の潜在と生成画像を振り返れます。

## Cloudflare Workers

Workers Builds では GitHub リポジトリの `browser-proto` を本番ブランチにし、ルートを `browser-proto/web`、ビルドコマンドを `npm run build:workers`、デプロイコマンドを `npx wrangler deploy` に指定します。Worker 名は `learn-and-make-gen-image` です。

VAE 500・DiT 2000 エポック版の ONNX を、R2 バケット `learn-and-make-gen-image-models` に置きます。バケットは非公開のまま使えます。Worker が同じオリジンの `/models/decoder.onnx` と `/models/flow.onnx` で配信し、ブラウザに保存します。

`browser-proto/web` で次を実行します。バケットの作成は初回のみです。

```sh
npx wrangler r2 bucket create learn-and-make-gen-image-models
for file in decoder.onnx flow.onnx; do
  model="public/models/$file"
  checksum=$(shasum -a 256 "$model" | cut -d ' ' -f 1)
  npx wrangler r2 object put "learn-and-make-gen-image-models/$checksum/$file" --file "$model" --remote
done
```

ビルドはアプリの静的ファイルを `dist-workers/` に出力します。ONNX の取得はアクセス時に行うため、ビルド時のモデル URL や認証情報は不要です。モデルを更新するときは、新しい SHA-256 のキーで R2 にアップロードしてから `web/model-checksums.json` を更新し、デプロイします。
