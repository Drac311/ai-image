// Motor simulado para probar la interfaz sin GPU ni descargas: abre la web con ?demo
// Misma API que engine.js.
export const ENGINE_MODE = "desktop";
export const TOTAL_BYTES = 5.69e9;
const KEY = "aiimg:demo-bytes";
const getBytes = () => Number(localStorage.getItem(KEY) || 0);
const setBytes = (n) => localStorage.setItem(KEY, String(n));
const sleep = (ms, signal) => new Promise((res, rej) => {
  const t = setTimeout(res, ms);
  signal?.addEventListener("abort", () => { clearTimeout(t); rej(Object.assign(new Error("abort"), { name: "AbortError" })); }, { once: true });
});

export async function checkSupport() {
  return { webgpu: true, adapter: "GPU simulada (modo demo)", f16: true, maxArea: 1024 * 1024, mobile: false, threads: 1, opfs: true, reason: null };
}

export async function scanModel() {
  const bytes = getBytes();
  return { status: bytes >= TOTAL_BYTES ? "ready" : bytes > 0 ? "partial" : "missing", bytes, total: TOTAL_BYTES, files: 16, done: 0, quota: 200e9, usage: bytes, persisted: true };
}

export async function downloadModel({ onProgress, signal } = {}) {
  let b = getBytes();
  while (b < TOTAL_BYTES) {
    await sleep(60, signal);
    b = Math.min(TOTAL_BYTES, b + 0.12e9);
    setBytes(b);
    onProgress?.({ loaded: b, total: TOTAL_BYTES, file: "web_weights/w3.bin", index: 4, count: 16, speed: 48e6 });
  }
  return { persisted: true };
}

export async function deleteModel() { setBytes(0); }
export function destroyEngine() {}

export async function run({ prompt, width, height, steps, seed, reference, signal, onEvent }) {
  onEvent?.({ stage: "encode-prompt", detail: {} });
  await sleep(300, signal);
  if (reference) { onEvent?.({ stage: "encode-reference", detail: { size: 256 } }); await sleep(300, signal); }
  for (let s = 1; s <= steps; s++) { onEvent?.({ stage: "denoise", detail: { step: s, steps } }); await sleep(250, signal); }
  onEvent?.({ stage: "decode", detail: {} });
  await sleep(200, signal);
  const c = new OffscreenCanvas(width, height), g = c.getContext("2d");
  if (reference) {
    const bmp = await createImageBitmap(reference);
    const sc = Math.max(width / bmp.width, height / bmp.height);
    g.drawImage(bmp, (width - bmp.width * sc) / 2, (height - bmp.height * sc) / 2, bmp.width * sc, bmp.height * sc);
    g.fillStyle = "rgba(255,140,40,0.35)"; g.fillRect(0, 0, width, height);
  } else {
    const gr = g.createLinearGradient(0, 0, width, height);
    gr.addColorStop(0, `hsl(${seed % 360} 70% 45%)`); gr.addColorStop(1, `hsl(${(seed * 7) % 360} 70% 25%)`);
    g.fillStyle = gr; g.fillRect(0, 0, width, height);
  }
  g.fillStyle = "rgba(0,0,0,.6)"; g.fillRect(12, 12, Math.min(width - 24, 520), 52);
  g.fillStyle = "#fff"; g.font = "16px sans-serif"; g.fillText("[DEMO] " + prompt.slice(0, 50), 24, 44);
  return { blob: await c.convertToBlob({ type: "image/png" }), width, height, seed, steps, timings: { te: 300, denoise: steps * 250, decode: 200 } };
}

export function fmtBytes(n) {
  if (n == null) return "?";
  if (n >= 1e9) return (n / 1e9).toFixed(1).replace(".", ",") + " GB";
  if (n >= 1e6) return Math.round(n / 1e6) + " MB";
  return Math.max(1, Math.round(n / 1e3)) + " KB";
}

export function describeEvent(ev) {
  const d = ev.detail || {};
  return { "encode-prompt": "Procesando el prompt…", "encode-reference": "Analizando la imagen de referencia…", decode: "Decodificando la imagen…" }[ev.stage]
    || (ev.stage === "denoise" ? `Generando · paso ${d.step} de ${d.steps}` : ev.stage);
}

export function progressFraction(ev) {
  const d = ev.detail || {};
  return ev.stage === "denoise" && d.steps ? d.step / d.steps : null;
}
