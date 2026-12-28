import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { build } from "vite";

const checksums = {
  "decoder.onnx": "3c5199b66153af63ce39a2c970bfae8968165c026bd913a306441ceb4ac18d32",
  "flow.onnx": "c691bf73062ade64accc11c8247723602efc9dfbc2fbe3f00783d2bddc865802",
};
const chunkSize = 24 * 1024 * 1024;

async function readModel(name, checksum) {
  const hash = bytes => createHash("sha256").update(bytes).digest("hex");
  try {
    const local = await readFile(new URL(`./public/models/${name}`, import.meta.url));
    if (hash(local) === checksum) return local;
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }

  const source = process.env.MODEL_BASE_URL;
  if (!source) throw new Error(`Set MODEL_BASE_URL or provide a verified local copy of ${name} in public/models/`);
  const baseUrl = new URL(source);
  if (!baseUrl.pathname.endsWith("/")) baseUrl.pathname += "/";
  const response = await fetch(new URL(name, baseUrl));
  if (!response.ok) throw new Error(`Download of ${name} failed (HTTP ${response.status})`);
  const bytes = Buffer.from(await response.arrayBuffer());
  if (hash(bytes) !== checksum) throw new Error(`SHA-256 mismatch for ${name}`);
  return bytes;
}

const publicDir = await mkdtemp(join(tmpdir(), "flower-demo-workers-"));
try {
  const modelDir = join(publicDir, "models");
  await mkdir(modelDir);
  await writeFile(join(modelDir, "decoder.onnx"), await readModel("decoder.onnx", checksums["decoder.onnx"]));
  const flow = await readModel("flow.onnx", checksums["flow.onnx"]);
  const parts = Math.ceil(flow.length / chunkSize);
  for (let index = 0; index < parts; index++) {
    await writeFile(join(modelDir, `flow.onnx.part${index}`), flow.subarray(index * chunkSize, (index + 1) * chunkSize));
  }

  await build({
    publicDir,
    define: {
      __MODEL_REVISIONS__: JSON.stringify(Object.fromEntries(
        Object.entries(checksums).map(([name, checksum]) => [name, checksum.slice(0, 16)]),
      )),
      __FLOW_PART_COUNT__: JSON.stringify(parts),
    },
    build: { outDir: "dist-workers" },
  });
} finally {
  await rm(publicDir, { recursive: true, force: true });
}
