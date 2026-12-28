import checksums from "../model-checksums.json";

export default {
  async fetch(request, env) {
    const { pathname, searchParams } = new URL(request.url);
    if (!pathname.startsWith("/models/")) return env.ASSETS.fetch(request);

    const name = pathname.slice("/models/".length);
    if (!Object.hasOwn(checksums, name)) return new Response(null, { status: 404 });
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response(null, { status: 405, headers: { Allow: "GET, HEAD" } });
    }

    const checksum = checksums[name];
    const revision = searchParams.get("v");
    if (revision !== null && revision !== checksum.slice(0, 16)) {
      return new Response(null, { status: 404 });
    }

    const key = `${checksum}/${name}`;
    const object = request.method === "HEAD" ? await env.MODELS.head(key) : await env.MODELS.get(key);
    if (!object) return new Response(null, { status: 404 });

    return new Response(object.body ?? null, {
      headers: {
        "Content-Type": "application/octet-stream",
        "Content-Length": String(object.size),
        "Cache-Control": revision === null ? "public, no-cache" : "public, max-age=31536000, immutable",
        ETag: object.httpEtag,
      },
    });
  },
};
