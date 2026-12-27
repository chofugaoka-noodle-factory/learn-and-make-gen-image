// Chromeをヘッドレスで起動し、アプリの推論ループを計測してJSONを出す。
const { tmpdir } = require("node:os");
const puppeteer = require("puppeteer-core");

const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const URL = process.argv[2] || "http://127.0.0.1:5173/";

(async () => {
  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: true,
    userDataDir: `/tmp/puppeteer-${process.pid}`,
    args: [
      "--no-sandbox",
      "--disable-gpu-sandbox",
      // WebGPUをSwiftShaderで強制有効化
      "--enable-unsafe-webgpu",
      "--use-angle=swiftshader",
      "--disable-dev-shm-usage",
    ],
  });
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(URL, { waitUntil: "networkidle0" });

  const report = await page.evaluate(async () => {
    const r = { browsers: {}, timings: [] };
    // バックエンド別の簡易計測（アプリと同じグラフを再利用）
    const buffer = await (await fetch("models/flow.onnx")).arrayBuffer();
    for (const backend of ["wasm", "webgpu", "webnn"]) {
      const entry = { backend };
      try {
        const ortUrl = new URL("/node_modules/onnxruntime-web/dist/ort.all.min.mjs", location.href);
        const ort = await import(ortUrl.href);
        const session = await ort.InferenceSession.create(buffer, {
          executionProviders: [backend],
        });
        const x = new ort.Tensor("float32", new Float32Array(8 * 32 * 32).fill(0.5), [1, 8, 32, 32]);
        const t = new ort.Tensor("float32", new Float32Array([0.5]), [1]);
        const flowerIds = new ort.Tensor("int64", BigInt64Array.from([0n]), [1]);
        const colorIds = new ort.Tensor("int64", BigInt64Array.from([0n]), [1]);
        const run = () =>
          session.run({ x_t: x, t, flower_ids: flowerIds, color_ids: colorIds });
        for (let i = 0; i < 3; i++) await run();
        const times = [];
        for (let i = 0; i < 30; i++) {
          const t0 = performance.now();
          await run();
          times.push(performance.now() - t0);
        }
        times.sort((a, b) => a - b);
        entry.p50 = +times[Math.floor(times.length / 2)].toFixed(2);
        entry.min = +times[0].toFixed(2);
        entry.max = +times[times.length - 1].toFixed(2);
        entry.ok = true;
      } catch (e) {
        entry.ok = false;
        entry.error = e.message.slice(0, 80);
      }
      r.timings.push(entry);
    }
    // WebGPU APIの存在確認
    r.hasWebGPU = !!navigator.gpu;
    r.hasWebNN = !!navigator.ml;
    return r;
  });

  console.log(JSON.stringify(report, null, 2));
  if (errors.length) console.error("page errors:", errors.slice(0, 3));
  await browser.close();
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
