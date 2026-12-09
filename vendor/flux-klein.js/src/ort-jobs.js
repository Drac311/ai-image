// One ONNX Runtime job per throw-away Worker (ort-worker.js), for the mobile pipeline.
// The main thread never instantiates ORT: a terminated Worker gives its whole wasm heap back to
// the OS, which is what keeps a phone under its tab budget between the text encoder, the
// transformer upload and the VAE decoder.
//
// A job posts `{ ok, out | outs }` when done, or — with `onPart` — each output of a feeds list as
// soon as it exists (`{ part, out }`, transferred) so the caller can consume and drop it before
// the next one is decoded.

/** `ort.env.wasm.wasmPaths` is a directory prefix or { mjs, wasm } file locations, as strings
 *  or URLs; postMessage cannot clone a URL, so the worker gets strings. */
export const cloneablePaths = (p) =>
  p && typeof p === "object" && !(p instanceof URL)
    ? Object.fromEntries(Object.entries(p).map(([k, v]) => [k, String(v)]))
    : String(p);

/** @param {{ workerUrl?: string | URL | null, ortUrl?: string | null, wasmPaths: any,
 *            threads: number, cache: { dir?: string, force?: boolean }, root: string,
 *            onLog?: (text: string) => void }} cfg */
export function createJobRunner({
  workerUrl = null,
  ortUrl = null,
  wasmPaths,
  threads,
  cache,
  root,
  onLog,
}) {
  const workers = new Set(); // Worker -> reject, so terminateAll can settle in-flight jobs
  const jobs = new Map();
  const abs = (u) => new URL(u, globalThis.location?.href).href; // the worker resolves relative to its own file, not the page
  const spawn = () =>
    // Two literal `new Worker(...)` forms: bundlers (Vite, webpack) only recognise the
    // `new URL("./file", import.meta.url)` one when it is the whole argument.
    workerUrl
      ? new Worker(workerUrl, { type: "module" })
      : new Worker(new URL("./ort-worker.js", import.meta.url), {
          type: "module",
        });
  /** Run the model in `path` (`file` = model.onnx | model.ort) on `feeds`: one
   *  { name: { type, data, dims } } or a list of them (one session, outputs in order).
   *  With `onPart(i, out)` list outputs are delivered one by one and the promise resolves to
   *  undefined; otherwise to the output (or the list of outputs). */
  const run = (
    label,
    path,
    feeds,
    { file = "model.onnx", opts = null, onPart = null } = {},
  ) =>
    new Promise((resolve, reject) => {
      const w = spawn();
      workers.add(w);
      jobs.set(w, reject);
      const finish = (f) => (v) => {
        workers.delete(w);
        jobs.delete(w);
        w.terminate();
        f(v);
      };
      w.onerror = (e) =>
        finish(reject)(new Error(e?.message || "worker error"));
      w.onmessage = ({ data: m }) => {
        if (m.log) onLog?.(m.log);
        else if (m.part !== undefined) onPart?.(m.part, m.out);
        else if (m.ok) finish(resolve)(m.outs ?? m.out);
        else finish(reject)(new Error(m.error));
      };
      const copy = (fd) => {
        const o = {};
        for (const [k, v] of Object.entries(fd))
          o[k] = { ...v, data: v.data.slice() };
        return o;
      }; // a copy goes (transferred); the caller's stays usable for a retry
      const f = Array.isArray(feeds) ? feeds.map(copy) : copy(feeds);
      w.postMessage(
        {
          ortUrl: ortUrl ? abs(ortUrl) : null,
          wasmPaths: cloneablePaths(wasmPaths),
          threads,
          cacheDir: cache.dir,
          cacheForce: cache.force,
          label,
          opts,
          modelUrl: abs(`${root}/${path}/${file}`),
          dataUrl:
            file === "model.onnx"
              ? abs(`${root}/${path}/model.onnx.data`)
              : null,
          feeds: f,
          parts: !!onPart,
        },
        (Array.isArray(f)
          ? f.flatMap((x) => Object.values(x))
          : Object.values(f)
        ).map((v) => v.data.buffer),
      );
    });
  /** Terminate every in-flight worker; their jobs reject (so callers, and anything queued
   *  behind them, settle instead of waiting forever). */
  const terminateAll = (reason = "worker terminated") => {
    for (const w of workers) w.terminate();
    workers.clear();
    const pending = [...jobs.values()];
    jobs.clear();
    for (const reject of pending) reject(new Error(reason));
  };
  return { run, workers, terminateAll };
}
