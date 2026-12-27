const scope = self.registration.scope;
const cachePrefix = `flower-demo-shell:${scope}:`;
const shellCache = cachePrefix + SHELL_REVISION;
const shellUrls = new Set(SHELL_FILES.map(path => new URL(path, scope).href));
const indexUrl = new URL("index.html", scope).href;

self.addEventListener("install", event => {
  event.waitUntil((async () => {
    const cache = await caches.open(shellCache);
    await cache.addAll([...shellUrls]);
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const oldCaches = (await caches.keys()).filter(name => name.startsWith(cachePrefix) && name !== shellCache);
    await Promise.all(oldCaches.map(name => caches.delete(name)));
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", event => {
  const { request } = event;
  if (request.method !== "GET") return;

  if (request.mode === "navigate" && request.url.startsWith(scope)) {
    event.respondWith(fetch(request).catch(async () => {
      const cache = await caches.open(shellCache);
      return (await cache.match(indexUrl)) ?? Response.error();
    }));
  } else if (shellUrls.has(request.url)) {
    event.respondWith((async () => {
      const cache = await caches.open(shellCache);
      return (await cache.match(request)) ?? fetch(request);
    })());
  }
});
