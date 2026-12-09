// Client-side weight cache. ~4.9 GB of weights should be downloaded once, not once per load.
//
// Storage: OPFS (origin private file system) — files, byte-range reads, no heap materialisation
// (the Cache API hands back whole Responses, easy to strand in the grow-only wasm heap;
// localStorage is strings and 5-10 MB). Without OPFS (or when its writes fail) every load is a
// plain download into RAM: the desktop build still works, the streaming build refuses (it needs
// range reads).
//
// Entries are keyed by URL and validated against the source's ETag (HF serves the file's
// content hash), so pushing new weights invalidates the cache without a manual version bump.
//
// `createCache({ dir })` scopes everything to one OPFS directory, so two apps (or two versions
// of this package) on one origin do not see each other's files. The module-level exports are a
// default instance for callers that do not need to pick a directory.

export const DEFAULT_CACHE_DIR = "flux-klein-v1";

// Writes go through a worker's createSyncAccessHandle() wherever it works, even where the main
// thread has createWritable() (Chrome, Safari 26+): the sync handle writes the file in place,
// while a WritableFileStream writes a temporary copy swapped in on close() — a tab killed
// mid-download orphans that copy (iOS). In-place partials are also what the resume path wants.
// Chunks are transferred, not copied.
const WRITER_WORKER = `
let ah = null;
onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.op === 'open') {
      const root = await (await navigator.storage.getDirectory()).getDirectoryHandle(m.dir, { create: true });
      ah = await (await root.getFileHandle(m.name, { create: true })).createSyncAccessHandle();
      if (!m.keep) ah.truncate(0);
    } else if (m.op === 'write') ah.write(m.chunk, { at: m.at });
    else if (m.op === 'close') { ah.flush(); ah.close(); ah = null; }
    else if (m.op === 'abort') { try { ah?.close(); } catch {} ah = null; }
    postMessage({ id: m.id, ok: true });
  } catch (err) { postMessage({ id: m.id, ok: false, error: String(err) }); }
};`;

export const cacheKey = (url) =>
  url.replace(/[^a-z0-9._-]+/gi, "_").slice(-180);

/** A cache over one OPFS directory.
 *  - `dir`: the directory name (one per app / package version).
 *  - `force`: cache localhost URLs too (by default a local server's files are read with HTTP
 *    Range instead of being copied into OPFS a second time).
 *  - `fetchImpl`: the fetch to download with (auth headers, a proxy). */
export function createCache({
  dir = DEFAULT_CACHE_DIR,
  force = false,
  fetchImpl = (...a) => fetch(...a),
} = {}) {
  const DIR = dir;
  // Serving from a local clone the files are already on disk: caching them into OPFS would just
  // write a second multi-GB copy. Bypass the cache and lean on the server's HTTP Range support.
  const isLocalUrl = (url) => {
    if (force) return false;
    try {
      return ["localhost", "127.0.0.1"].includes(
        new URL(url, globalThis.location?.href).hostname,
      );
    } catch {
      return false;
    }
  };
  async function opfsRoot() {
    if (!globalThis.navigator?.storage?.getDirectory) return null;
    try {
      return await (
        await navigator.storage.getDirectory()
      ).getDirectoryHandle(DIR, { create: true });
    } catch {
      return null;
    }
  }
  async function openWriter(root, key, { at = 0 } = {}) {
    // at > 0: append to a partial file
    const fh = await root.getFileHandle(key, { create: true });
    try {
      return await workerWriter(key, at);
    } catch (e) {
      if (!fh.createWritable) throw e;
    } // no sync access handles: the stream it is
    const ws = await fh.createWritable({ keepExistingData: at > 0 });
    if (at > 0) await ws.seek(at);
    return ws;
  }
  async function workerWriter(key, at) {
    const w = new Worker(
      URL.createObjectURL(
        new Blob([WRITER_WORKER], { type: "text/javascript" }),
      ),
    );
    let id = 0;
    const pending = new Map();
    w.onmessage = (e) => {
      const p = pending.get(e.data.id);
      pending.delete(e.data.id);
      e.data.ok ? p.res() : p.rej(new Error(e.data.error));
    };
    w.onerror = (e) => {
      for (const p of pending.values())
        p.rej(new Error(e.message || "writer worker failed"));
      pending.clear();
    };
    const call = (m, transfer) =>
      new Promise((res, rej) => {
        pending.set(++id, { res, rej });
        w.postMessage({ ...m, id }, transfer);
      });
    try {
      await call({ op: "open", dir: DIR, name: key, keep: at > 0 });
    } catch (e) {
      w.terminate();
      throw e;
    }
    return {
      write: async (chunk) => {
        const n = chunk.byteLength;
        await call({ op: "write", chunk, at }, [chunk.buffer]);
        at += n;
      },
      close: async () => {
        await call({ op: "close" });
        w.terminate();
      },
      abort: async () => {
        try {
          await call({ op: "abort" });
        } catch {}
        w.terminate();
      },
    };
  }
  const readText = async (root, name) => {
    try {
      return await (await (await root.getFileHandle(name)).getFile()).text();
    } catch {
      return null;
    }
  };
  async function writeText(root, name, text) {
    const ww = await openWriter(root, name);
    await ww.write(new TextEncoder().encode(text));
    await ww.close();
  }

  /** What the cache holds: backend, files, bytes, the origin's quota/usage, persistence, and
   *  whatever else the origin stores (other OPFS entries, IndexedDB names) for diagnostics. */
  async function cacheInfo() {
    const est = await navigator.storage?.estimate?.().catch(() => null);
    const root = await opfsRoot();
    let files = 0,
      bytes = 0;
    if (root)
      for await (const [, h] of root.entries()) {
        if (h.kind === "file") {
          files++;
          bytes += (await h.getFile()).size;
        }
      }
    const others = [],
      mb = (n) => `${(n / 2 ** 20).toFixed(0)}MB`;
    try {
      const top = await navigator.storage?.getDirectory?.();
      if (top)
        for await (const [name, h] of top.entries()) {
          if (name === DIR) continue;
          let sz = 0;
          if (h.kind === "file") sz = (await h.getFile()).size;
          else
            for await (const [, f] of h.entries())
              if (f.kind === "file") sz += (await f.getFile()).size;
          others.push(`${name}${h.kind === "directory" ? "/" : ""}=${mb(sz)}`);
        }
    } catch {}
    try {
      for (const d of (await indexedDB.databases?.()) ?? [])
        if (d.name !== DIR) others.push(`idb:${d.name}`);
    } catch {}
    return {
      backend: root ? "opfs" : "none",
      files,
      bytes,
      others,
      quota: est?.quota ?? null,
      usage: est?.usage ?? null,
      persisted: await navigator.storage?.persisted?.().catch(() => false),
    };
  }

  /** Delete this cache's files. `deep: true` also wipes everything else the origin stores —
   *  every OPFS entry, IndexedDB database and Cache API cache — for a page that owns its origin
   *  and needs to reclaim leftovers from killed tabs. Off by default: a library must not empty
   *  the host application's storage. */
  async function clearCache({ deep = false } = {}) {
    const root = await opfsRoot();
    if (root)
      for await (const [name] of root.entries())
        await root.removeEntry(name).catch(() => {});
    const del = (name) =>
      new Promise((res) => {
        try {
          const q = indexedDB.deleteDatabase(name);
          q.onsuccess = q.onerror = q.onblocked = () => res();
        } catch {
          res();
        }
      });
    await del(DIR);
    if (!deep) return;
    try {
      const top = await navigator.storage?.getDirectory?.();
      if (top)
        for await (const [name] of top.entries())
          await top.removeEntry(name, { recursive: true }).catch(() => {});
    } catch {}
    try {
      for (const d of (await indexedDB.databases?.()) ?? [])
        if (d.name) await del(d.name);
    } catch {}
    try {
      for (const k of await caches.keys()) await caches.delete(k);
    } catch {}
  }

  // Set once a storage write fails this session: from then on every load is a plain download.
  let storageBroken = false;
  const inflight = new Map();
  /** Fetch `url` with a durable cache. Returns an ArrayBuffer. `onProgress(loaded, total, cached)`
   *  fires during a real download. `noData: true` only ensures the file is cached and resolves
   *  null when the cache can serve byte ranges from it (OPFS) — the caller wants `cachedRange`. */
  async function cachedFetch(
    url,
    { onProgress, fetchImpl: fi = fetchImpl, noData = false, retries = 0 } = {},
  ) {
    if (isLocalUrl(url)) {
      const resp = await fi(url);
      if (!resp.ok) throw new Error(`fetch ${url}: ${resp.status}`);
      const buf = await resp.arrayBuffer();
      onProgress?.(buf.byteLength, buf.byteLength, true);
      return buf;
    }
    // One download per URL at a time: a second caller (a double-tapped Generate, two loaders)
    // waits for the first, then finds the file cached.
    while (inflight.has(url)) await inflight.get(url).catch(() => {});
    const attempts = async () => {
      // Network errors and short bodies leave a resumable partial behind; retry them with a
      // backoff (a phone drops every in-flight fetch when the tab leaves the foreground).
      for (let attempt = 0; ; attempt++) {
        try {
          return await cachedFetchOnce(url, {
            onProgress,
            fetchImpl: fi,
            noData,
          });
        } catch (e) {
          if (!(e.net || e.short) || attempt >= retries) throw e;
          await new Promise((r) => setTimeout(r, 1000 * (attempt + 1)));
        }
      }
    };
    // The in-flight map only covers this tab; a Web Lock per URL makes a second tab wait too.
    const p = globalThis.navigator?.locks?.request
      ? navigator.locks.request(`${DIR}:${cacheKey(url)}`, attempts)
      : attempts();
    inflight.set(url, p);
    try {
      return await p;
    } finally {
      if (inflight.get(url) === p) inflight.delete(url);
    }
  }

  async function cachedFetchOnce(url, { onProgress, fetchImpl: fi, noData }) {
    const key = cacheKey(url);
    const root = await opfsRoot();

    // Validate against the remote ETag. A HEAD is a few hundred bytes; a stale 4 GB read is not.
    // Servers without an ETag fall back to the content-length as the validator — weaker, but it
    // still catches a download cut short by a proxy and committed at the wrong size.
    let etag = null,
      size = 0;
    try {
      const h = await fi(url, { method: "HEAD" });
      etag = h.headers.get("etag");
      size = +(h.headers.get("content-length") || 0);
    } catch {}
    const stamp = etag || (size ? `len:${size}` : null);

    const metaKey = key + ".etag",
      partKey = key + ".part";
    const known = root ? await readText(root, metaKey) : null;
    const fresh = stamp && known && known === stamp;

    if (fresh) {
      try {
        const f = await (await root.getFileHandle(key)).getFile();
        if (!size || f.size === size) {
          onProgress?.(f.size, f.size, true);
          return noData ? null : await f.arrayBuffer();
        }
      } catch {}
    }

    // Miss (or stale): stream the download, writing as it arrives so the whole file is never
    // held twice. Resume: an interrupted download leaves the partial file plus `.part` = its
    // stamp; the same version continues from the file's length with a Range request.
    let start = 0;
    if (root && stamp && size && !storageBroken) {
      try {
        const pf = await (await root.getFileHandle(key)).getFile();
        if (
          pf.size > 0 &&
          pf.size < size &&
          (await readText(root, partKey)) === stamp
        )
          start = pf.size;
      } catch {}
    }
    const resp = await fi(
      url,
      start ? { headers: { Range: `bytes=${start}-` } } : undefined,
    );
    if (start && resp.status !== 206) start = 0; // server ignored the Range: a full body follows
    if (!resp.ok) throw new Error(`fetch ${url}: ${resp.status}`);
    const total = start ? size : +(resp.headers.get("content-length") || 0);

    if (root && resp.body && !storageBroken) {
      // Quota can run out mid-write. That must degrade to an uncached download, never fail the
      // load. Chunks are written and dropped, never retained.
      let w = null;
      try {
        if (stamp) await writeText(root, partKey, stamp); // marks whatever gets written as this version
        w = await openWriter(root, key, { at: start });
        const reader = resp.body.getReader();
        let loaded = start;
        try {
          for (;;) {
            let chunk;
            try {
              chunk = await reader.read();
            } catch (e) {
              e.net = true;
              throw e;
            } // network failure, not a storage one
            const { done, value } = chunk;
            if (done) break;
            loaded += value.byteLength; // before write(): the worker path transfers the buffer
            await w.write(value);
            onProgress?.(loaded, total, false);
          }
          // A proxy that drops the upstream connection can end the body cleanly (`done`) short
          // of content-length; committing that would poison the cache with a truncated shard.
          if (total && loaded !== total)
            throw Object.assign(
              new Error(`fetch ${url}: short read ${loaded}/${total}`),
              { short: true },
            );
          await w.close();
        } catch (e) {
          if (e.short || e.net) {
            try {
              await w.close();
            } catch {}
          } // keep the partial: the next attempt resumes it
          else {
            // storage error: discard, stop caching this session
            try {
              await w.abort?.();
            } catch {}
            try {
              await root.removeEntry(key);
            } catch {}
            try {
              await root.removeEntry(partKey);
            } catch {}
            storageBroken = true;
            try {
              reader.cancel();
            } catch {}
          }
          throw e;
        }
        if (stamp) {
          try {
            await writeText(root, metaKey, stamp);
          } catch {}
        }
        try {
          await root.removeEntry(partKey);
        } catch {}
        if (noData) return null;
        return await (
          await (await root.getFileHandle(key)).getFile()
        ).arrayBuffer();
      } catch (e) {
        if (e.short || e.net)
          throw e; /* storage error: fall through to plain download */
      }
    }

    // No cache: a plain download into RAM. A `noData` caller (the streaming loader) cannot use
    // that — it wants byte ranges from a stored file — so it fails here instead.
    if (noData)
      throw Object.assign(
        new Error(`cache: could not store ${url} in OPFS — storage quota?`),
        { quota: true },
      );
    const r2 = resp.bodyUsed || start ? await fi(url) : resp; // OPFS branch may have consumed it / it was a 206
    if (!r2.ok) throw new Error(`fetch ${url}: ${r2.status}`);
    const parts = [];
    let loaded = 0;
    const reader = r2.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      loaded += value.byteLength;
      onProgress?.(loaded, total, false);
      parts.push(value);
    }
    if (total && loaded !== total)
      throw new Error(`fetch ${url}: short read ${loaded}/${total}`);
    const whole = new Uint8Array(loaded);
    let o = 0;
    for (const p of parts) {
      whole.set(p, o);
      o += p.byteLength;
    }
    return whole.buffer;
  }

  /** Byte-range read from a cached file — no whole-shard buffer in RAM. Returns null on a cache
   *  miss (caller falls back to cachedFetch) — including when the cached file is shorter than the
   *  requested range or, if `size` is given, not exactly that many bytes: a truncated shard must
   *  read as a miss, not as zeros. */
  async function cachedRange(url, off, len, { size = 0 } = {}) {
    if (isLocalUrl(url)) {
      try {
        const r = await fetchImpl(url, {
          headers: { Range: `bytes=${off}-${off + len - 1}` },
        });
        // 206 only: a server that ignores Range would hand back the whole shard per tensor.
        return r.status === 206 ? await r.arrayBuffer() : null;
      } catch {
        return null;
      }
    }
    const root = await opfsRoot();
    if (!root) return null;
    try {
      const f = await (await root.getFileHandle(cacheKey(url))).getFile();
      if (f.size < off + len || (size && f.size !== size)) return null;
      return await f.slice(off, off + len).arrayBuffer();
    } catch {
      return null;
    }
  }

  /** Ask for durable storage so the browser does not evict several GB under pressure.
   *  Safari additionally drops best-effort storage after ~7 days without interaction. */
  async function requestPersistence() {
    try {
      if (await navigator.storage?.persisted?.()) return true;
      return (await navigator.storage?.persist?.()) ?? false;
    } catch {
      return false;
    }
  }

  return {
    dir: DIR,
    force,
    cachedFetch,
    cachedRange,
    cacheInfo,
    clearCache,
    requestPersistence,
  };
}

export const defaultCache = createCache();
export const {
  cachedFetch,
  cachedRange,
  cacheInfo,
  clearCache,
  requestPersistence,
} = defaultCache;
