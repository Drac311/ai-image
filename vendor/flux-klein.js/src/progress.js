// Progress as events. Both pipelines report what they are doing through `emit(stage, detail)`;
// a page that wants sentences gets today's exact wording from `formatProgress`, a UI that wants
// a progress bar gets a 0…1 fraction (or null) from `progressFraction`, and nothing has to
// pattern-match strings. `detail` is a plain object; the fields each stage carries are listed
// next to it. `createPipeline({ onEvent })` delivers events; without `onEvent` the pipeline
// falls back to `log(formatProgress(ev))`, so the plain HTML pages are unchanged.
export const STAGE = Object.freeze({
  CACHE: "cache", // { backend, persisted, bytes, quota?, usage? } — quota present = mobile wording
  WARNING: "warning", // { code: 'leftovers' | 'no-storage' | 'quota', ... }
  TOKENIZER: "tokenizer", // { }
  TEXT_ENCODER: "text-encoder", // { ramCached? } fetch start; { cached: true } | { loaded, total }
  EMBEDDINGS: "embeddings", // { cached: true } | { loaded, total }               (mobile: token embedding table)
  WEIGHTS: "weights", // { shard, shards, cached: true } | { shard, shards, loaded, total }   shard is 1-based
  WEIGHTS_UPLOAD: "weights-upload", // { loaded, total }                                   (mobile: resident tensors → GPU)
  WEIGHTS_READY: "weights-ready", // { variant, seconds } | { residentBytes, streamedBytes, seconds }
  LORA: "lora", // { variant, cached: true } | { variant, loaded, total }
  LORA_READY: "lora-ready", // { variant, rank, seconds, residentBytes? }
  RELEASE: "release", // { reason: 'text encoder' | 'VAE decoder' }         (mobile oneThing)
  ENCODE_PROMPT: "encode-prompt", // { }
  ENCODE_REFERENCE: "encode-reference", // { size } — the reference image through the VAE encoder
  COOLDOWN: "cooldown", // { seconds, before }
  WORKER: "worker", // { text } — a line from the ORT worker (ort-worker.js)
  WORKER_FALLBACK: "worker-fallback", // { label, error, file? } — file present = retrying with model.onnx
  BUILD_ENGINE: "build-engine", // { }
  DENOISE: "denoise", // { step, steps } after a step | { step, i, n } inside a step (mobile segments)
  DECODE: "decode", // { rows, cols, px } — tiled VAE decode
  IDLE_RELEASE: "idle-release", // { }
});

const mb = (n) => (n / 2 ** 20).toFixed(0);
const gb = (n) => (n / 2 ** 30).toFixed(1);
const sec = (s) => s.toFixed(1);

// The sentence each event was, before events existed. Keep these stable: index-mobile.html
// persists the last line and greps it after a crash ("previous visit ended while: …").
export function formatProgress({ stage, detail: d = {} }) {
  switch (stage) {
    case STAGE.CACHE:
      if (d.quota !== undefined)
        return (
          `cache: ${d.backend}${d.persisted ? " (persisted)" : ""}` +
          (d.quota
            ? ` — quota ${gb(d.quota)} GB, used ${gb(d.usage ?? 0)} GB`
            : "") +
          (d.bytes ? `, ${gb(d.bytes)} GB of model already local` : "")
        );
      return (
        `cache: ${d.backend}${d.persisted ? " (persisted)" : ""}` +
        (d.bytes ? ` — ${gb(d.bytes)} GB already local` : "")
      );
    case STAGE.WARNING:
      if (d.code === "leftovers")
        return (
          `warning: the browser holds ${gb(d.usage)} GB for this site but only ${gb(d.bytes ?? 0)} GB is the model` +
          (d.others?.length ? ` (also: ${d.others.join(", ")})` : "") +
          ' — leftovers from killed tabs; "clear cached model" removes what it can, the rest needs Settings → Safari → Advanced → Website Data → delete this site'
        );
      if (d.code === "no-storage")
        return "warning: no OPFS — weights cannot be streamed from storage";
      if (d.code === "quota")
        return `warning: storage quota ${gb(d.quota)} GB is below the ~${d.needGB} GB this model needs on disk — the browser may refuse to keep it`;
      if (d.code === "device-lost") return `error: ${d.text} — reload the page`;
      return `warning: ${d.text ?? d.code}`;
    case STAGE.TOKENIZER:
      return "loading tokenizer…";
    case STAGE.TEXT_ENCODER:
      if (d.cached) return "text encoder: cached";
      if (d.total) return `text encoder ${mb(d.loaded)}/${mb(d.total)} MB…`;
      return d.ramCached
        ? "fetching text encoder (RAM-cached; sessions are ephemeral)…"
        : "fetching text encoder…";
    case STAGE.EMBEDDINGS:
      return d.cached
        ? "token embeddings: cached"
        : `token embeddings ${mb(d.loaded)}/${mb(d.total)} MB…`;
    case STAGE.WEIGHTS:
      return d.cached
        ? `weights: shard ${d.shard}/${d.shards} cached`
        : `downloading weights ${d.shard}/${d.shards} — ${mb(d.loaded)}/${mb(d.total)} MB`;
    case STAGE.WEIGHTS_UPLOAD:
      return `uploading resident tensors ${mb(d.loaded)}/${mb(d.total)} MB`;
    case STAGE.WEIGHTS_READY:
      if (d.residentBytes !== undefined)
        return `transformer: ${mb(d.residentBytes)} MB resident, ${mb(d.streamedBytes)} MB streamed per step (${sec(d.seconds)}s)`;
      return `transformer weights (${d.variant || "stock"}) resident in ${sec(d.seconds)}s`;
    case STAGE.LORA:
      return d.cached
        ? `LoRA (${d.variant}): cached`
        : `downloading LoRA (${d.variant}) — ${mb(d.loaded)}/${mb(d.total)} MB`;
    case STAGE.LORA_READY:
      if (d.residentBytes !== undefined)
        return `LoRA (${d.variant}): rank ${d.rank}, ${mb(d.residentBytes)} MB resident (${sec(d.seconds)}s)`;
      return `LoRA (${d.variant}): rank ${d.rank} resident in ${sec(d.seconds)}s`;
    case STAGE.RELEASE:
      return `releasing the transformer from the GPU while the ${d.reason} runs…`;
    case STAGE.ENCODE_PROMPT:
      return "encoding prompt (text encoder)…";
    case STAGE.ENCODE_REFERENCE:
      return `encoding reference (${d.size}²)…`;
    case STAGE.COOLDOWN:
      return `waiting ${d.seconds.toFixed(0)} s for the last ONNX worker's memory to leave the process before ${d.before}…`;
    case STAGE.WORKER:
      return d.text;
    case STAGE.WORKER_FALLBACK:
      return d.file
        ? `${d.label} worker failed with ${d.file} (${d.error}) — retrying with model.onnx`
        : `${d.label} worker failed (${d.error}) — using the main thread`;
    case STAGE.BUILD_ENGINE:
      return "building engine (pipelines, activation buffers, weight slots)…";
    case STAGE.DENOISE:
      if (d.n) return `step ${d.step} — ${Math.round((100 * d.i) / d.n)}%`;
      return `denoising ${d.step}/${d.steps}…`;
    case STAGE.DECODE:
      return `VAE decoder: ${d.rows}×${d.cols} tiles of ${d.px}²…`;
    case STAGE.IDLE_RELEASE:
      return "transformer released from the GPU (idle) — the next generate re-uploads it";
    default:
      return d.text ?? String(stage);
  }
}

// 0…1 while an event carries a fraction (bytes of a download or upload, steps of the denoise),
// null otherwise — what a progress bar wants.
export function progressFraction({ stage, detail: d = {} }) {
  if (stage === STAGE.DENOISE)
    return d.n ? d.i / d.n : d.steps ? d.step / d.steps : null;
  if (d.cached || !d.total) return null;
  return Math.min(1, d.loaded / d.total);
}

// `emit(stage, detail)` for a pipeline: events to `onEvent` when the caller wants them, else
// sentences to `log` — never both, so a page gets one stream.
export function progressEmitter({ onEvent, log }) {
  return (stage, detail = {}) => {
    const ev = { stage, detail };
    if (onEvent) onEvent(ev);
    else log?.(formatProgress(ev));
  };
}
