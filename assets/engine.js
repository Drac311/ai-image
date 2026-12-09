// Motor 100 % en el navegador: FLUX.2 Klein 4B con WebGPU (flux-klein.js, MIT).
// - Detecta si el modelo ya está guardado en el navegador (OPFS).
// - Lo descarga si falta, con progreso, pausa y reanudación.
// - Genera imágenes desde texto y edita imágenes con una referencia.
import {
  createFluxKlein,
  createCache,
  cacheKey,
  DEFAULT_BASE,
  isMobile,
  progressFraction,
  formatProgress,
  toImageData,
  limits as L,
} from "../vendor/flux-klein.js/src/index.js";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
const CACHE_DIR = "ai-image-klein-v1";
const BASE = DEFAULT_BASE; // https://huggingface.co/radames/flux2-klein-edge-web/resolve/main

// Archivos que guarda cada versión del motor (tamaños del repo, para el progreso).
const FILES = {
  desktop: [
    ["te_onnx/model.onnx.data", 1002969088],
    ["web_weights/manifest.json", 36842],
    ["web_weights/w0.bin", 430178816],
    ["web_weights/w1.bin", 491225088],
    ["web_weights/w2.bin", 491225088],
    ["web_weights/w3.bin", 491225088],
    ["web_weights/w4.bin", 491225088],
    ["web_weights/w5.bin", 491298816],
    ["web_weights/w6.bin", 491274240],
    ["web_weights/w7.bin", 444309504],
    ["web_weights/w8.bin", 228080640],
    ["vae_onnx/r128/model.onnx.data", 112132096],
    ["vae_onnx/r256/model.onnx.data", 112132096],
    ["vae_onnx/r320/model.onnx.data", 112132096],
    ["vae_onnx/enc128/model.onnx.data", 137756672],
    ["vae_onnx/enc256/model.onnx.data", 137756672],
  ],
  mobile: [
    ["te_onnx_slim/model.onnx.data", 380639232],
    ["te_onnx_slim/embed_tokens.f16.bin", 311164928],
    ["web_weights_mobile/manifest.json", 34054],
    ["web_weights_mobile/w0.bin", 390279680],
    ["web_weights_mobile/w1.bin", 414056448],
    ["web_weights_mobile/w2.bin", 414056448],
    ["web_weights_mobile/w3.bin", 414056448],
    ["web_weights_mobile/w4.bin", 414056448],
    ["web_weights_mobile/w5.bin", 389508096],
    ["vae_onnx/r128/model.onnx.data", 112132096],
    ["vae_onnx/r256/model.onnx.data", 112132096],
    ["vae_onnx/enc128/model.onnx.data", 137756672],
    ["vae_onnx/enc256/model.onnx.data", 137756672],
  ],
};

const MODE = isMobile() ? "mobile" : "desktop";
const files = () => FILES[MODE].map(([path, size]) => ({ path, size, url: `${BASE}/${path}` }));
export const TOTAL_BYTES = FILES[MODE].reduce((a, [, s]) => a + s, 0);
export const ENGINE_MODE = MODE;

async function cacheDir() {
  if (!navigator.storage?.getDirectory) return null;
  try {
    return await (await navigator.storage.getDirectory()).getDirectoryHandle(CACHE_DIR, { create: true });
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------------------------
// Compatibilidad
// ---------------------------------------------------------------------------------------------

/** ¿Puede este navegador ejecutar el modelo? */
export async function checkSupport() {
  const out = {
    webgpu: false, adapter: null, f16: false, maxArea: 0, mobile: MODE === "mobile",
    threads: globalThis.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1,
    opfs: !!navigator.storage?.getDirectory, reason: null,
  };
  if (!navigator.gpu) { out.reason = "nowebgpu"; return out; }
  let adapter = null;
  try { adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }); } catch {}
  if (!adapter) { out.reason = "noadapter"; return out; }
  out.webgpu = true;
  const info = adapter.info || {};
  out.adapter = [info.vendor, info.description || info.architecture].filter(Boolean).join(" · ") || "GPU compatible";
  out.f16 = adapter.features.has("shader-f16");
  const lim = {
    maxStorageBufferBindingSize: Math.min(2147483644, adapter.limits.maxStorageBufferBindingSize),
    maxBufferSize: Math.min(4294967292, adapter.limits.maxBufferSize),
  };
  out.maxArea = L.maxAreaFor(lim, { es: out.f16 ? 2 : 4 });
  if (MODE === "mobile" && /iPhone|iPad|iPod/.test(navigator.userAgent)) out.maxArea = Math.min(out.maxArea, L.MAX_AREA_ONE_THING);
  if (out.maxArea < 256 * 256) out.reason = "smallgpu";
  if (!out.opfs) out.reason = out.reason || "noopfs";
  return out;
}

// ---------------------------------------------------------------------------------------------
// Detección y descarga
// ---------------------------------------------------------------------------------------------

/** Mira qué partes del modelo están ya guardadas en el navegador. */
export async function scanModel() {
  const dir = await cacheDir();
  const list = files();
  const sizes = new Map();
  if (dir) {
    for await (const [name, h] of dir.entries()) {
      if (h.kind === "file") sizes.set(name, (await h.getFile()).size);
    }
  }
  let bytes = 0, done = 0;
  for (const f of list) {
    const key = cacheKey(f.url);
    const complete = sizes.has(key) && sizes.has(key + ".etag") && !sizes.has(key + ".part");
    f.complete = complete;
    if (complete) { done++; bytes += f.size; } else bytes += Math.min(sizes.get(key) || 0, f.size);
  }
  const est = await navigator.storage?.estimate?.().catch(() => null);
  const persisted = await navigator.storage?.persisted?.().catch(() => false);
  return {
    status: done === list.length ? "ready" : bytes > 0 ? "partial" : "missing",
    bytes, total: TOTAL_BYTES, files: list.length, done,
    quota: est?.quota ?? null, usage: est?.usage ?? null, persisted: !!persisted,
    lowQuota: est?.quota != null && est.quota - (est.usage || 0) < (TOTAL_BYTES - bytes) * 1.02,
  };
}

/** Descarga lo que falte. `onProgress({ loaded, total, file, index, count, speed })`.
 *  Se puede pausar con `signal`; lo descargado se conserva y se reanuda. */
export async function downloadModel({ onProgress, signal } = {}) {
  const cache = createCache({
    dir: CACHE_DIR,
    fetchImpl: (url, init = {}) => fetch(url, { ...init, signal }),
  });
  const persisted = await cache.requestPersistence().catch(() => false);
  const list = files();
  // Recalcular qué está completo con el mismo criterio que scanModel
  const dir = await cacheDir();
  const names = new Set();
  if (dir) for await (const [name] of dir.entries()) names.add(name);
  let base = 0;
  const pending = [];
  for (const f of list) {
    const key = cacheKey(f.url);
    if (names.has(key) && names.has(key + ".etag") && !names.has(key + ".part")) base += f.size;
    else pending.push(f);
  }
  // El límite que informa el navegador es orientativo: no bloqueamos por él. Si de verdad
  // no cabe, la escritura falla y se explica la causa (ver storageAdvice).
  let t0 = performance.now(), b0 = base, speed = 0;
  for (let i = 0; i < pending.length; i++) {
    if (signal?.aborted) throw abortError();
    const f = pending[i];
    try {
      await cache.cachedFetch(f.url, {
        noData: true,
        retries: 3,
        onProgress: (loaded) => {
          const now = performance.now();
          const total = base + Math.min(loaded, f.size);
          if (now - t0 > 700) { speed = ((total - b0) / (now - t0)) * 1000; t0 = now; b0 = total; }
          onProgress?.({ loaded: total, total: TOTAL_BYTES, file: f.path, index: i + 1, count: pending.length, speed });
        },
      });
    } catch (err) {
      if (err?.quota || err?.name === "QuotaExceededError" || /quota/i.test(String(err?.message))) {
        const est = await navigator.storage?.estimate?.().catch(() => null);
        throw Object.assign(new Error(
          `El navegador no deja guardar más datos para esta web` +
          (est?.quota ? ` (su límite es ${fmtBytes(est.quota)}; el modelo necesita ${fmtBytes(TOTAL_BYTES)})` : "") +
          `. No es tu disco: es un límite del navegador. ${storageAdvice()}`), { quota: true });
      }
      throw err;
    }
    base += f.size;
    onProgress?.({ loaded: base, total: TOTAL_BYTES, file: f.path, index: i + 1, count: pending.length, speed });
  }
  return { persisted };
}

/** ¿Por qué el navegador da tan poco espacio a esta web? Consejo según el navegador. */
export function storageAdvice() {
  const ua = navigator.userAgent;
  if (navigator.brave) return "En Brave, desactiva los escudos (Shields) para esta web o usa Chrome o Edge.";
  if (window.top !== window) return "La web está abierta dentro de otra página: ábrela directamente en una pestaña de Chrome o Edge.";
  if (/Firefox\//.test(ua)) return "En Firefox, acepta el permiso de «almacenamiento persistente» cuando lo pida, o usa Chrome o Edge.";
  if (/Safari\//.test(ua) && !/Chrome|Chromium|Edg\//.test(ua)) return "Safari limita mucho el espacio por web: usa Chrome o Edge.";
  return "Suele pasar en ventanas de incógnito o privadas y en navegadores integrados en otras apps, que guardan los datos en memoria. " +
    "Abre la web en una ventana normal de Chrome o Edge.";
}

/** Borra el modelo del navegador. */
export async function deleteModel() {
  destroyEngine();
  await createCache({ dir: CACHE_DIR }).clearCache();
}

// ---------------------------------------------------------------------------------------------
// Generación y edición
// ---------------------------------------------------------------------------------------------

let klein = null;
let creating = null;
let listener = null;

async function getEngine() {
  if (klein) return klein;
  creating ??= (async () => {
    const { PreTrainedTokenizer } = await import(/* @vite-ignore */ TRANSFORMERS_URL);
    klein = await createFluxKlein({
      mode: MODE,
      ortUrl: ORT_URL,
      PreTrainedTokenizer,
      cacheDir: CACHE_DIR,
      onEvent: (ev) => listener?.(ev),
    });
    return klein;
  })().catch((e) => { creating = null; throw e; });
  return creating;
}

export function destroyEngine() {
  try { klein?.destroy(); } catch {}
  klein = null;
  creating = null;
}

/** Genera (sin `reference`) o edita (con `reference`: Blob/ImageBitmap). Devuelve un Blob PNG. */
export async function run({ prompt, width, height, steps, seed, reference, signal, onEvent }) {
  listener = onEvent;
  try {
    const k = await getEngine();
    let ref = null;
    if (reference) ref = reference instanceof Blob ? await createImageBitmap(reference) : reference;
    const r = await k.generate({ prompt, width, height, steps, seed, reference: ref, signal });
    ref?.close?.();
    const canvas = new OffscreenCanvas(r.width, r.height);
    canvas.getContext("2d").putImageData(toImageData(r), 0, 0);
    const blob = await canvas.convertToBlob({ type: "image/png" });
    return { blob, width: r.width, height: r.height, seed: r.seed, steps: r.steps, timings: r.timings };
  } finally {
    listener = null;
  }
}

// ---------------------------------------------------------------------------------------------
// Utilidades
// ---------------------------------------------------------------------------------------------

export function fmtBytes(n) {
  if (n == null) return "?";
  if (n >= 1e9) return (n / 1e9).toFixed(n >= 1e10 ? 0 : 1).replace(".", ",") + " GB";
  if (n >= 1e6) return Math.round(n / 1e6) + " MB";
  return Math.max(1, Math.round(n / 1e3)) + " KB";
}

function abortError() {
  return Object.assign(new Error("Descarga en pausa"), { name: "AbortError" });
}

/** Texto en español para cada evento de progreso del motor. */
export function describeEvent(ev) {
  const d = ev.detail || {};
  const pct = (l, t) => (t ? ` ${Math.floor((l / t) * 100)}%` : "");
  switch (ev.stage) {
    case "cache": return "Revisando el almacenamiento…";
    case "tokenizer": return "Cargando el tokenizador…";
    case "text-encoder": return d.loaded != null ? "Descargando el codificador de texto" + pct(d.loaded, d.total) : "Cargando el codificador de texto…";
    case "embeddings": return d.loaded != null ? "Descargando el vocabulario" + pct(d.loaded, d.total) : "Cargando el vocabulario…";
    case "weights": return d.cached ? `Leyendo el modelo del disco (${d.shard}/${d.shards})…` : `Descargando el modelo (${d.shard}/${d.shards})` + pct(d.loaded, d.total);
    case "weights-upload": return "Subiendo el modelo a la GPU" + pct(d.loaded, d.total);
    case "weights-ready": return "Modelo listo en la GPU";
    case "lora": case "lora-ready": return "Cargando ajustes del modelo…";
    case "encode-prompt": return "Procesando el prompt…";
    case "encode-reference": return "Analizando la imagen de referencia…";
    case "build-engine": return "Preparando la GPU…";
    case "denoise": return d.steps ? `Generando · paso ${d.step} de ${d.steps}` : `Generando · paso ${d.step}`;
    case "decode": return "Decodificando la imagen…";
    case "release": case "cooldown": case "idle-release": return "Liberando memoria…";
    case "worker": case "worker-fallback": return null;
    case "warning": return null;
    default: return formatProgress(ev);
  }
}

export { progressFraction };
