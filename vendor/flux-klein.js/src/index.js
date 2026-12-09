// flux-klein.js — FLUX.2 Klein 4B in the browser: text-to-image and image editing on WebGPU.
//
//   import { createFluxKlein } from 'flux-klein.js';
//   const klein = await createFluxKlein({ onEvent: (ev) => console.log(formatProgress(ev)) });
//   const { rgba, width, height } = await klein.generate({ prompt: 'a red bicycle', width: 256, height: 256 });
//
// Two pipelines sit under this one entry point:
//   desktop (pipeline.js)        int8 transformer resident on the GPU (~4 GB), fastest;
//   mobile  (pipeline-mobile.js) int4 shards streamed through a small GPU ring (~0.6 GB), built to
//                                survive the iPhone's 2 GB tab cap; fine on any low-memory device.
// The weights are not in the package: they are fetched from `base` (a Hugging Face repo by
// default) on first use and kept in the browser's origin-private file system.
import { createPipeline } from "./pipeline.js";
import { createPipelineMobile } from "./pipeline-mobile.js";
import {
  requestGpuDevice,
  isIOS,
  isMobile,
  loadOrt,
  configureOrt,
  ortCdnPaths,
  defaultThreads,
} from "./platform.js";
import { STAGE, formatProgress, progressFraction } from "./progress.js";
import { createCache, defaultCache } from "./cache.js";
import { SIDE_STEP, MIN_SIDE, MAX_SIDE } from "./limits.js";

/** The model repo the weights come from (the BFL-licensed FLUX.2 Klein 4B export). */
export const DEFAULT_BASE =
  "https://huggingface.co/radames/flux2-klein-edge-web/resolve/main";
/** Square VAE encoder sizes that run in ORT-web (enc512 exists but overflows its shape math). */
export const ENCODER_SIZES = [128, 256];

/** Reference image -> planar RGB in [-1, 1] at res×res (cover-fit, centre crop), what the VAE
 *  encoder takes. Accepts anything drawImage() does, plus ImageData and Blob. */
export async function imageToCHW(src, res) {
  let bmp = src;
  if (
    (typeof ImageData !== "undefined" && src instanceof ImageData) ||
    (typeof Blob !== "undefined" && src instanceof Blob)
  )
    bmp = await createImageBitmap(src);
  const c = new OffscreenCanvas(res, res),
    g = c.getContext("2d");
  const bw = bmp.width ?? bmp.videoWidth,
    bh = bmp.height ?? bmp.videoHeight;
  const s = Math.max(res / bw, res / bh);
  g.drawImage(bmp, (res - bw * s) / 2, (res - bh * s) / 2, bw * s, bh * s);
  if (bmp !== src) bmp.close?.();
  const d = g.getImageData(0, 0, res, res).data,
    n = res * res,
    out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++)
    for (let ch = 0; ch < 3; ch++) out[ch * n + i] = d[i * 4 + ch] / 127.5 - 1;
  return out;
}

/** The encoder size for an output of W×H: the output size when it is one of the square encoders,
 *  else 256 (a 512² output edits from a 256² encoding, like every non-square size). */
export const encoderSizeFor = (width, height) =>
  width === height && ENCODER_SIZES.includes(width) ? width : 256;

/** A generate() result as ImageData, ready for putImageData / createImageBitmap. */
export const toImageData = ({ rgba, width, height }) =>
  new ImageData(rgba, width, height);

export async function createFluxKlein({
  mode = "auto", // 'auto' (mobile UA → streamed engine) | 'desktop' | 'mobile'
  base = DEFAULT_BASE, // weights root URL, or { root, tok?, te? }
  tokenizerUrl, // directory of tokenizer.json (default: the copy in this package)
  device, // a GPUDevice to use; created (and destroyed on destroy()) when absent
  f16 = true, // shader-f16 when the adapter has it
  ort, // an onnxruntime-web module; default: import('onnxruntime-web/wasm')
  ortUrl, // ...or the URL of one (also what the mobile ONNX workers import)
  wasmPaths, // where ORT's .wasm files are served from; default: jsDelivr CDN
  threads, // ORT wasm threads; default: up to 8 when cross-origin isolated, else 1
  ortDirect = false, // mobile: `model.ort` straight from bytes (needs a patched ORT, see README)
  workerUrl, // mobile: URL of ort-worker.js when the bundler cannot resolve it
  PreTrainedTokenizer, // @huggingface/transformers' class; default: imported on demand
  cache, // a createCache() instance; or:
  cacheDir, //   OPFS directory name (default 'flux-klein-v1')
  cacheForce, //   cache localhost URLs too
  fetchImpl, //   fetch used for every download (auth headers, proxies)
  oneThing, // mobile: one heavy thing in memory at a time (default: iOS)
  onEvent, // ({ stage, detail }) progress events (progress.js)
  log = console.log, // where progress sentences go when there is no onEvent
  lora, // opt-in LoRA applied at every step count: 'sprint' (SANA-Sprint, ~0.39 GB) or a directory under base (default: none)
  loraDirs, // opt-in LoRA sets by step count, e.g. { '2step': 'my_lora_2step' }; win over `lora` per count (default: none)
  weightsDir, // transformer shard directory under base
  decoder, // 'full' (default; the tiled r* decoders) | 'tiny' (fal's 2.9M TAE: ~20× less decode work, slightly softer textures)
  maxArea, // px² output cap override (default: limits.maxArea as computed for the device)
  promptCacheBytes, // bound on memoised prompt embeddings (default limits.PROMPT_CACHE_BYTES[_MOBILE])
  powerPreference = "high-performance",
} = {}) {
  const kind = mode === "auto" ? (isMobile() ? "mobile" : "desktop") : mode;
  if (kind !== "desktop" && kind !== "mobile")
    throw new Error(
      `createFluxKlein: mode must be 'auto', 'desktop' or 'mobile', not '${mode}'`,
    );
  const emit = (ev) => {
    if (onEvent) onEvent(ev);
    else log?.(formatProgress(ev));
  };

  let ownDevice = false,
    useF16;
  if (!device) {
    ({ device, f16: useF16 } = await requestGpuDevice({
      f16,
      powerPreference,
    }));
    ownDevice = true;
  } else useF16 = f16 && device.features.has("shader-f16");
  device.lost.then((info) => {
    if (info.reason !== "destroyed")
      emit({
        stage: STAGE.WARNING,
        detail: {
          code: "device-lost",
          text: `GPU device lost (${info.message || info.reason})`,
        },
      });
  });

  cache ??=
    cacheDir || cacheForce || fetchImpl
      ? createCache({ dir: cacheDir, force: cacheForce, fetchImpl })
      : defaultCache;

  // ORT on the main thread: the desktop pipeline runs its sessions there; the mobile one only
  // needs to know where the wasm files are (its sessions run in workers), so it can skip the
  // import entirely when `wasmPaths` is given.
  if (kind === "desktop" || !wasmPaths) {
    ort = configureOrt(await loadOrt({ ort, ortUrl }), { wasmPaths, threads });
    wasmPaths = ort.env.wasm.wasmPaths;
    threads = ort.env.wasm.numThreads;
  }
  threads ??= defaultThreads();

  const common = {
    base,
    tokenizerUrl,
    device,
    ft: useF16 ? "f16" : "f32",
    onEvent: emit,
    PreTrainedTokenizer,
    cache,
    ...(lora ? { lora } : {}),
    ...(loraDirs ? { loraDirs } : {}),
    ...(weightsDir ? { weightsDir } : {}),
    ...(decoder ? { decoder } : {}),
    ...(maxArea !== undefined ? { maxArea } : {}),
    ...(promptCacheBytes !== undefined ? { promptCacheBytes } : {}),
  };
  const pipeline =
    kind === "mobile"
      ? await createPipelineMobile({
          ...common,
          ort,
          wasmPaths,
          threads,
          ortUrl,
          ortDirect,
          workerUrl,
          oneThing: oneThing ?? isIOS(),
        })
      : await createPipeline({ ...common, ort });

  const limits = Object.freeze({
    minSide: MIN_SIDE,
    maxSide: MAX_SIDE,
    sideStep: SIDE_STEP,
    maxArea: pipeline.maxArea,
    encoderSizes: ENCODER_SIZES,
  });

  /** Encode a reference image once; the result can be passed as `reference` to many generate()
   *  calls. `size` is the encoder (128 or 256); default = the one generate() would pick for
   *  `width`×`height`, else 256. */
  async function encodeReference(image, { size, width, height } = {}) {
    const res = size ?? (width && height ? encoderSizeFor(width, height) : 256);
    if (!ENCODER_SIZES.includes(res))
      throw new Error(
        `reference encoder size must be one of ${ENCODER_SIZES.join(", ")}`,
      );
    const chw =
      image instanceof Float32Array && image.length === 3 * res * res
        ? image
        : await imageToCHW(image, res);
    emit({ stage: STAGE.ENCODE_REFERENCE, detail: { size: res } });
    const tokens = await pipeline.encodeRef(chw, res);
    return { tokens, size: res };
  }

  async function generate({
    prompt,
    width = 256,
    height = width,
    steps = 4,
    seed = 42,
    reference = null,
    decoder: dec, // per-call override: 'full' | 'tiny' (default: the engine's `decoder` option)
    lora, // per-call override: false = stock weights, true = the engine's `lora` (default: by step count)
    signal,
  } = {}) {
    if (typeof prompt !== "string")
      throw new Error("generate: prompt (string) is required");
    let refTokens = null;
    if (reference instanceof Float32Array) refTokens = reference;
    else if (reference?.tokens instanceof Float32Array)
      refTokens = reference.tokens;
    // Size and step count are checked before the reference encoder runs (seconds of work that
    // a bad size would only throw away); pre-encoded tokens are checked here too.
    pipeline.validate({ width, height, steps, refTokens });
    if (reference && !refTokens)
      refTokens = (await encodeReference(reference, { width, height })).tokens;
    const out = await pipeline.generate({
      prompt,
      width,
      height,
      steps,
      seed,
      refTokens,
      ...(dec ? { decoder: dec } : {}),
      ...(lora !== undefined ? { lora } : {}),
      signal,
      onStep: (i, n) =>
        emit({ stage: STAGE.DENOISE, detail: { step: i, steps: n } }),
      onProgress: (k, i, n) => {
        if (i % 4 === 0 || i === n)
          emit({ stage: STAGE.DENOISE, detail: { step: k + 1, i, n } });
      },
    });
    return {
      rgba: out.rgba,
      width: out.width,
      height: out.height,
      seed,
      steps,
      timings: out.timings,
    };
  }

  return {
    mode: kind,
    device,
    f16: useF16,
    pipeline,
    limits,
    STAGE,
    formatProgress,
    progressFraction,
    encodeReference,
    /** Encode a prompt now and memoise it, so a later generate() with it skips the text encoder. */
    encodePrompt: (prompt) => {
      if (typeof prompt !== "string")
        throw new Error("encodePrompt: prompt (string) is required");
      return pipeline.encodePrompt(prompt);
    },
    generate,
    cacheInfo: () => cache.cacheInfo(),
    clearCache: (opts) => cache.clearCache(opts),
    /** Release GPU weights, ORT sessions and workers; destroys the GPUDevice if this created it. */
    destroy() {
      pipeline.destroy();
      if (ownDevice) {
        try {
          device.destroy();
        } catch {}
      }
    },
  };
}

export { createPipeline, resolveBase, TAE_DIR } from "./pipeline.js";
export { createPipelineMobile } from "./pipeline-mobile.js";
export { createEngine, loadWeights, ropeTables } from "./flux2.js";
export {
  createEngineMobile,
  loadWeightsMobile,
  quantizeRows,
  quantizeRowsF16,
} from "./flux2-mobile.js";
export {
  createCache,
  defaultCache,
  DEFAULT_CACHE_DIR,
  cacheKey,
} from "./cache.js";
export {
  STAGE,
  formatProgress,
  progressFraction,
  progressEmitter,
} from "./progress.js";
export {
  kleinSigmas,
  computeEmpiricalMu,
  randn,
  loraVariantFor,
  loraVariantForCall,
  loraDirsFrom,
  LORA_PRESETS,
  LORA_ALL,
} from "./sampling.js";
export { loadTokenizer, encodePromptIds, TOKENIZER_URL } from "./tokenizer.js";
export {
  unpatchify,
  packLatent,
  tilePlan,
  blendTiles,
  planarToRgba,
  assertSize,
} from "./latent.js";
export {
  requestGpuDevice,
  isIOS,
  isMobile,
  loadOrt,
  configureOrt,
  ortCdnPaths,
  defaultThreads,
} from "./platform.js";
export { throwIfAborted } from "./rec.js";
export * as limits from "./limits.js";
