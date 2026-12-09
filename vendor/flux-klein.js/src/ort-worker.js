// One ONNX Runtime job in a throw-away Worker (pipeline-mobile.js spawns one per job — text
// encoder, VAE decoder, reference encoder — and terminates it as soon as the outputs are back).
//
// Why: wasm linear memory never shrinks, so main-thread ORT sessions left every heap growth for
// the tab's life and the second prompt's text encoder pushed an iPhone over the 2 GB cap. A
// terminated Worker gives its whole heap back to the OS; the main thread never instantiates ORT.
//
// Message in: { ortUrl?, wasmPaths, threads, cacheDir, cacheForce, modelUrl, dataUrl (absent =
// weights inline in the model), feeds: { name: { type, data, dims } } | [feeds...], opts?,
// label?, parts? } — opts are merged into the InferenceSession options; URLs absolute (the
// worker's base URL is this file, not the page); typed arrays transferred. Without `ortUrl` the
// installed onnxruntime-web (wasm build) is imported. Message out: { log } progress lines, then
// { ok: true, out | outs } (output data, transferred) or { ok: false, error }. With `parts`, a
// feeds list's outputs go out one at a time as { part: i, out } (transferred, so the worker holds
// at most one) and the final message is { ok: true } alone.
import { createCache } from "./cache.js";

self.onmessage = async ({ data: m }) => {
  const log = (s) => self.postMessage({ log: s });
  const label = m.label || "onnx";
  try {
    log(`${label} worker: importing ort…`);
    const ort = m.ortUrl
      ? await import(/* @vite-ignore */ /* webpackIgnore: true */ m.ortUrl)
      : await import("onnxruntime-web/wasm");
    ort.env.wasm.wasmPaths = m.wasmPaths;
    const { cachedFetch } = createCache({
      dir: m.cacheDir,
      force: m.cacheForce,
    });
    // ORT's thread pool = nested Workers. Fine on Chrome and current Safari; if a browser refuses
    // to spawn them from a Worker, the single-threaded session still works (a few s slower).
    const create = async (threads) => {
      ort.env.wasm.numThreads = threads;
      const mb = (n) => (n / 2 ** 20).toFixed(0);
      log(
        `${label} worker: reading weights (${threads} thread${threads > 1 ? "s" : ""})…`,
      );
      const data = await cachedFetch(m.dataUrl || m.modelUrl, {
        retries: 4,
        onProgress: (l, t, c) => {
          if (!c) log(`${label} ${mb(l)}/${mb(t)} MB…`);
        },
      });
      log(
        `${label} worker: creating session${m.opts ? " " + JSON.stringify(m.opts) : ""}${m.dataUrl ? "" : " (inline weights)"}…`,
      );
      const s = await ort.InferenceSession.create(
        m.dataUrl ? m.modelUrl : new Uint8Array(data),
        {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
          ...(m.dataUrl
            ? { externalData: [{ path: "model.onnx.data", data }] }
            : {}),
          ...(m.opts || {}),
        },
      );
      try {
        data.transfer?.(0);
      } catch {} // ORT has its own copy; drop the JS one now
      return s;
    };
    let s;
    try {
      s = await create(m.threads);
    } catch (e) {
      if (m.threads <= 1) throw e;
      log(
        `${label}: ${m.threads} threads failed in the worker (${e?.message || e}) — retrying single-threaded`,
      );
      s = await create(1);
    }
    // feeds may be a list (the VAE tiles of one image): every entry runs through this one
    // session and the outputs come back as `outs`, in order.
    const many = Array.isArray(m.feeds),
      list = many ? m.feeds : [m.feeds],
      outs = [];
    for (let i = 0; i < list.length; i++) {
      const feeds = {};
      for (const [k, f] of Object.entries(list[i]))
        feeds[k] = new ort.Tensor(f.type, f.data, f.dims);
      log(`${label} worker: running${many ? ` ${i + 1}/${list.length}` : ""}…`);
      const out = (await s.run(feeds))[s.outputNames[0]].data;
      if (m.parts) self.postMessage({ part: i, out }, [out.buffer]);
      else outs.push(out);
    }
    if (m.parts) self.postMessage({ ok: true });
    else if (many)
      self.postMessage(
        { ok: true, outs },
        outs.map((o) => o.buffer),
      );
    else self.postMessage({ ok: true, out: outs[0] }, [outs[0].buffer]);
  } catch (e) {
    self.postMessage({ ok: false, error: String(e?.message ?? e) });
  }
};
