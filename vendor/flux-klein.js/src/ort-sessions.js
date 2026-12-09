// Ephemeral ORT sessions for the desktop pipeline. ORT's wasm thread pool spin-waits while a
// session exists — a resident session keeps CPU cores hot (and fans loud) even when idle — so a
// session is created from RAM-cached bytes on first use, reused while busy, and released after
// `idleMs` without a call. The model's `.onnx.data` bytes stay in RAM for the pool's life:
// re-creating a session from them costs ~100-300 ms, from the cache ~1 s.
import { ORT_IDLE_MS } from "./limits.js";

/** @param {{ ort: any, root: string, fetchBytes: (url: string, opts?: any) => Promise<ArrayBuffer>, idleMs?: number }} opts */
export function createSessionPool({
  ort,
  root,
  fetchBytes,
  idleMs = ORT_IDLE_MS,
}) {
  const pool = {
    /** `.onnx.data` bytes by model directory, kept for the pool's life. */
    onnxData: {},
    /** Live sessions by model directory: { s, timer }. */
    sessions: {},
    closed: false,
  };
  /** Bytes for a model directory (fetched once); `opts` go to fetchBytes (progress). */
  pool.preload = async (path, opts) =>
    (pool.onnxData[path] ??= await fetchBytes(
      `${root}/${path}/model.onnx.data`,
      opts,
    ));
  /** Run `fn(session)` on the model in directory `path`; the session outlives the call by idleMs. */
  pool.withSession = async (path, fn) => {
    if (pool.closed) throw new Error("session pool closed");
    let e = pool.sessions[path];
    if (!e) {
      const data = await pool.preload(path);
      if (pool.closed) throw new Error("session pool closed");
      const s = await ort.InferenceSession.create(
        `${root}/${path}/model.onnx`,
        {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
          externalData: [{ path: "model.onnx.data", data }],
        },
      );
      if (pool.closed) {
        // destroy() ran while the session was being created: nothing may keep it
        await s.release?.().catch?.(() => {});
        throw new Error("session pool closed");
      }
      e = pool.sessions[path] = { s, timer: null };
    }
    clearTimeout(e.timer);
    try {
      return await fn(e.s);
    } finally {
      e.timer = setTimeout(async () => {
        if (pool.sessions[path] !== e) return;
        delete pool.sessions[path];
        await e.s.release();
      }, idleMs);
    }
  };
  /** Release every session and the RAM copies. */
  pool.destroy = () => {
    pool.closed = true;
    for (const [path, e] of Object.entries(pool.sessions)) {
      clearTimeout(e.timer);
      delete pool.sessions[path];
      e.s.release?.().catch?.(() => {});
    }
    pool.onnxData = {};
  };
  return pool;
}
