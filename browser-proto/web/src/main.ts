/**
 * ブラウザで VAE 潜在上の Rectified Flow 推論を動かし、
 * キャンバスに描画する。同じグラフを ORT-Web の WASM/WebGPU/WebNN
 * バックエンドで比較計測できる。
 */
import * as ort from "onnxruntime-web/all";

declare const __MODEL_REVISIONS__: Record<string, string>;
declare const __FLOW_PART_COUNT__: number;

type Backend = "wasm" | "webgpu" | "webnn";
type Frame = { latent: Float32Array; rgb: ImageData };

const baseUrl = new URL(import.meta.env.BASE_URL, window.location.href);

function getEl(id: string): HTMLElement {
  return document.getElementById(id)!;
}

const runButton = getEl("run") as HTMLButtonElement;
const benchButton = getEl("bench") as HTMLButtonElement;
const frameStep = getEl("frame-step") as HTMLInputElement;
const framePosition = getEl("frame-position") as HTMLOutputElement;
const latentCanvas = getEl("latent") as HTMLCanvasElement;
const rgbContext = (getEl("rgb") as HTMLCanvasElement).getContext("2d")!;
const frames: Frame[] = [];
let totalSteps = 0;

function setStatus(s: string) {
  getEl("status").textContent = s;
}

function makeSession(buffer: ArrayBuffer, backend: Backend[]) {
  return ort.InferenceSession.create(buffer, {
    executionProviders: backend,
    graphOptimizationLevel: "all",
  });
}

async function fetchModel(url: URL): Promise<Response> {
  const response = await fetch(url);
  if (!response.ok || response.headers.get("content-type")?.includes("text/html")) {
    throw new Error(`${url.pathname} を読み込めませんでした（HTTP ${response.status}）`);
  }
  return response;
}

async function loadModel(name: string): Promise<ArrayBuffer> {
  const url = new URL(`models/${name}`, baseUrl);
  const revision = __MODEL_REVISIONS__[name];
  if (revision) url.searchParams.set("v", revision);

  const cache = await globalThis.caches?.open(`flower-demo-models:${baseUrl.href}`).catch(() => undefined);
  const cached = await cache?.match(url.href).catch(() => undefined);
  if (cached) return cached.arrayBuffer();

  const response = name === "flow.onnx" && __FLOW_PART_COUNT__ > 0
    ? new Response(new Blob(await Promise.all(
      Array.from({ length: __FLOW_PART_COUNT__ }, async (_, index) => {
        const part = new URL(url);
        part.pathname += `.part${index}`;
        return (await fetchModel(part)).blob();
      }),
    ), { type: "application/octet-stream" }))
    : await fetchModel(url);

  if (!cache) return response.arrayBuffer();
  const save = cache.put(url.href, response.clone()).then(async () => {
    // 新しいモデルを保存してから、同じファイルの古い版を削除する。
    const versions = await cache.keys(url.href, { ignoreSearch: true });
    await Promise.all(versions.filter(key => key.url !== url.href).map(key => cache.delete(key)));
  }).catch(() => {
    // ストレージの容量制限があっても、ダウンロード済みのモデルは使える。
  });
  const [bytes] = await Promise.all([response.arrayBuffer(), save]);
  return bytes;
}

function checkBackend(backend: Backend) {
  if (backend === "webgpu" && !("gpu" in navigator)) {
    throw new Error("このブラウザでは WebGPU を利用できません");
  }
  if (backend === "webnn" && !("ml" in navigator)) {
    throw new Error("このブラウザでは WebNN を利用できません");
  }
}

/** セッションの各入力名に、役割に応じたテンソンを渡す */
async function runOnce(
  session: ort.InferenceSession,
  x: Float32Array,
  t: number,
  flowerIds: number,
  colorIds: number,
): Promise<Float32Array> {
  const feeds: Record<string, ort.Tensor> = {};
  for (const name of session.inputNames) {
    if (name === "t") {
      // 時刻は 1 次元スカラー（バッチ 1）
      feeds[name] = new ort.Tensor("float32", new Float32Array([t]), [1]);
    } else if (name === "flower_ids") {
      feeds[name] = new ort.Tensor("int64", BigInt64Array.from([BigInt(flowerIds)]), [1]);
    } else if (name === "color_ids") {
      feeds[name] = new ort.Tensor("int64", BigInt64Array.from([BigInt(colorIds)]), [1]);
    } else {
      // x_t / z: (1, 8, 32, 32) の潜在
      feeds[name] = new ort.Tensor("float32", x, [1, 8, 32, 32]);
    }
  }
  const out = await session.run(feeds);
  const key = Object.keys(out)[0];
  return out[key].data as Float32Array;
}

/** 固定シードの乱数生成器 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 潜在 (8ch, 32x32) を疑似カラーのヒートマップで 256x256 に拡大して描画 */
function drawLatent(canvas: HTMLCanvasElement, z: Float32Array) {
  const n = 32;
  const tmp = document.createElement("canvas");
  tmp.width = n;
  tmp.height = n;
  const ctx = tmp.getContext("2d")!;
  const img = ctx.createImageData(n, n);
  // 全チャネルを合算して 1 枚のヒートマップにする。
  let sum = 0;
  for (let p = 0; p < n * n; p++) sum += Math.abs(z[p]);
  const scale = sum > 0 ? 4096 / sum : 1;
  for (let p = 0; p < n * n; p++) {
    let v = 0;
    for (let c = 0; c < 8; c++) v += z[c * n * n + p];
    const t = Math.tanh(v * scale) * 0.5 + 0.5;
    const i = p * 4;
    img.data[i] = Math.round(t * 255);
    img.data[i + 1] = 40;
    img.data[i + 2] = Math.round((1 - t) * 200);
    img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  const canvasCtx = canvas.getContext("2d")!;
  canvasCtx.imageSmoothingEnabled = false;
  canvasCtx.drawImage(tmp, 0, 0, canvas.width, canvas.height);
}

/** デコーダの RGB (3ch, 256x256) を表示用の RGBA に変換する。 */
function rgbFrame(rgb: Float32Array): ImageData {
  const img = new ImageData(256, 256);
  for (let p = 0; p < 256 * 256; p++) {
    const base = p * 4;
    for (let c = 0; c < 3; c++) {
      img.data[base + c] = Math.max(
        0,
        Math.min(255, Math.round(((rgb[c * 65536 + p] + 1) / 2) * 255)),
      );
    }
    img.data[base + 3] = 255;
  }
  return img;
}

function showFrame(step: number) {
  const frame = frames[step];
  if (!frame) return;
  drawLatent(latentCanvas, frame.latent);
  rgbContext.putImageData(frame.rgb, 0, 0);
  frameStep.value = String(step);
  frameStep.setAttribute("aria-valuetext", `${totalSteps} ステップ中 ${step}`);
  framePosition.value = `${step} / ${totalSteps}`;
}

async function generate() {
  const runtimeSel = document.getElementById("runtime") as HTMLSelectElement;
  const stepsSel = document.getElementById("steps") as HTMLSelectElement;
  const seedInput = document.getElementById("seed") as HTMLInputElement;
  const flowerSel = document.getElementById("flower") as HTMLSelectElement;
  const colorSel = document.getElementById("color") as HTMLSelectElement;
  const backend = runtimeSel.value as Backend;
  const steps = parseInt(stepsSel.value, 10);
  const seed = parseInt(seedInput.value, 10) || 1;
  const flowerIds = parseInt(flowerSel.value, 10);
  const colorIds = parseInt(colorSel.value, 10);

  runButton.disabled = benchButton.disabled = frameStep.disabled = true;
  let flow: ort.InferenceSession | undefined;
  let decoder: ort.InferenceSession | undefined;
  try {
    checkBackend(backend);
    setStatus("モデル読み込み中…");
    flow = await makeSession(await loadModel("flow.onnx"), [backend]);
    decoder = await makeSession(await loadModel("decoder.onnx"), [backend]);

    // 訓練と同じ正規分布のノイズを Box-Muller 法で作る。
    const rand = mulberry32(seed);
    const x = new Float32Array(8 * 32 * 32);
    for (let i = 0; i < x.length; i += 2) {
      const u1 = Math.max(rand(), 1e-7);
      const u2 = rand();
      const r = Math.sqrt(-2 * Math.log(u1));
      x[i] = r * Math.cos(2 * Math.PI * u2);
      if (i + 1 < x.length) x[i + 1] = r * Math.sin(2 * Math.PI * u2);
    }

    frames.length = 0;
    totalSteps = steps;
    frameStep.max = String(steps);
    let flowTime = 0;

    // LatentDiT.sample と同じく、t=1 のノイズから t=0 の画像潜在へ進む。
    for (let step = 0; step <= steps; step++) {
      const t = (steps - step) / steps;
      const rgb = await runOnce(decoder, x, t, flowerIds, colorIds);
      frames.push({ latent: x.slice(), rgb: rgbFrame(rgb) });
      showFrame(step);
      setStatus(`ステップ ${step}/${steps}`);
      // 次の推論を始める前に、ブラウザに描画の機会を渡す。
      await new Promise((r) => setTimeout(r, 0));
      if (step === steps) break;

      const t0 = performance.now();
      const v = await runOnce(flow, x, t, flowerIds, colorIds);
      flowTime += performance.now() - t0;
      for (let i = 0; i < x.length; i++) x[i] -= v[i] / steps;
    }

    setStatus(
      `完了: DiT 1ステップ平均 ${(flowTime / steps).toFixed(2)} ms（${backend}、${steps}ステップ）`,
    );
  } catch (e) {
    setStatus(`エラー: ${(e as Error).message}`);
  } finally {
    await Promise.allSettled([flow?.release(), decoder?.release()]);
    frameStep.max = String(Math.max(0, frames.length - 1));
    frameStep.disabled = frames.length < 2;
    runButton.disabled = benchButton.disabled = false;
  }
}

async function bench() {
  const rows: string[] = [
    "<table><tr><th>バックエンド</th><th>1ステップ p50 (ms)</th><th>状態</th></tr>",
  ];
  let buffer: ArrayBuffer;
  try {
    buffer = await loadModel("flow.onnx");
  } catch (e) {
    setStatus(`エラー: ${(e as Error).message}`);
    return;
  }
  for (const backend of ["wasm", "webgpu", "webnn"] as const) {
    try {
      checkBackend(backend);
      const session = await makeSession(buffer, [backend]);
      const x = new Float32Array(8 * 32 * 32).fill(0.5);
      for (let i = 0; i < 3; i++) await runOnce(session, x, 0.5, 0, 0);
      const N = 30;
      const times: number[] = [];
      for (let i = 0; i < N; i++) {
        const t0 = performance.now();
        await runOnce(session, x, 0.5, 0, 0);
        times.push(performance.now() - t0);
      }
      await session.release?.();
      times.sort((a, b) => a - b);
      const p50 = times[Math.floor(N / 2)];
      rows.push(`<tr><td>${backend}</td><td>${p50.toFixed(2)}</td><td>成功</td></tr>`);
    } catch (e) {
      rows.push(
        `<tr><td>${backend}</td><td>—</td><td>${(e as Error).message.slice(0, 70)}</td></tr>`,
      );
    }
  }
  rows.push("</table>");
  document.getElementById("results")!.innerHTML = rows.join("");
}

frameStep.addEventListener("input", () => showFrame(frameStep.valueAsNumber));
runButton.addEventListener("click", generate);
benchButton.addEventListener("click", async () => {
  runButton.disabled = benchButton.disabled = true;
  try {
    await bench();
  } finally {
    runButton.disabled = benchButton.disabled = false;
  }
});

if (import.meta.env.PROD && "serviceWorker" in navigator) {
  navigator.serviceWorker.register(new URL("sw.js", baseUrl)).catch(console.warn);
}
