// Benchmark the browser's ONNX graphs with ONNX Runtime Node on CPU.
const { statSync } = require("node:fs");
const { join } = require("node:path");
const { performance } = require("node:perf_hooks");
const ort = require("onnxruntime-node");

const WARMUP_RUNS = 20;
const TIMED_RUNS = 200;

async function benchmark(name) {
  const file = join(__dirname, "public", "models", name);
  const start = performance.now();
  const session = await ort.InferenceSession.create(file, {
    executionProviders: ["cpu"],
    graphOptimizationLevel: "all",
  });
  const loadMs = performance.now() - start;

  try {
    const latent = new ort.Tensor("float32", new Float32Array(8 * 32 * 32).fill(0.5), [1, 8, 32, 32]);
    const ids = new ort.Tensor("int64", BigInt64Array.of(0n), [1]);
    const inputs = {
      x_t: latent,
      z: latent,
      t: new ort.Tensor("float32", Float32Array.of(0.5), [1]),
      flower_ids: ids,
      color_ids: ids,
    };
    const feeds = {};
    for (const input of session.inputNames) {
      if (!Object.hasOwn(inputs, input)) {
        throw new Error(`Unexpected input "${input}" for ${name}`);
      }
      feeds[input] = inputs[input];
    }

    for (let i = 0; i < WARMUP_RUNS; i++) await session.run(feeds);

    const times = [];
    for (let i = 0; i < TIMED_RUNS; i++) {
      const before = performance.now();
      await session.run(feeds);
      times.push(performance.now() - before);
    }
    times.sort((a, b) => a - b);

    return {
      runtime: "onnxruntime-node (native CPU)",
      file: name,
      warmups: WARMUP_RUNS,
      runs: TIMED_RUNS,
      loadMs: Number(loadMs.toFixed(2)),
      p50Ms: Number(times[Math.floor(TIMED_RUNS * 0.5)].toFixed(3)),
      p95Ms: Number(times[Math.floor(TIMED_RUNS * 0.95)].toFixed(3)),
      sizeKiB: Number((statSync(file).size / 1024).toFixed(1)),
    };
  } finally {
    await session.release();
  }
}

async function main() {
  const results = [];
  for (const model of ["decoder.onnx", "flow.onnx"]) {
    results.push(await benchmark(model));
  }
  console.log(JSON.stringify(results, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
