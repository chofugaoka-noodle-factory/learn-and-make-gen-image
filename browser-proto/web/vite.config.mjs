import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { defineConfig } from "vite";

function revision(contents) {
  return createHash("sha256").update(contents).digest("hex").slice(0, 16);
}

export default defineConfig(async () => {
  const modelRevisions = {};
  for (const name of ["decoder.onnx", "flow.onnx"]) {
    try {
      const contents = await readFile(new URL(`./public/models/${name}`, import.meta.url));
      modelRevisions[name] = revision(contents);
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
  }

  const worker = await readFile(new URL("./src/service-worker.js", import.meta.url), "utf8");
  return {
    define: { __MODEL_REVISIONS__: JSON.stringify(modelRevisions), __FLOW_PART_COUNT__: "0" },
    plugins: [{
      name: "flower-demo-offline",
      apply: "build",
      enforce: "post",
      generateBundle: {
        order: "post",
        handler(_options, bundle) {
          const assets = Object.keys(bundle).filter(name => name.startsWith("assets/"));
          const files = JSON.stringify(["index.html", ...assets]);
          const html = bundle["index.html"];
          const shellRevision = revision(files + (html?.type === "asset" ? html.source.toString() : "") + worker);
          this.emitFile({
            type: "asset",
            fileName: "sw.js",
            source: `const SHELL_REVISION = "${shellRevision}";\nconst SHELL_FILES = ${files};\n${worker}`,
          });
        },
      },
    }],
  };
});
