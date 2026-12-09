// Mobile pipeline: same t2i flow as pipeline.js (tokenizer + ORT TE → WGSL transformer → bn
// denorm/unpatchify → ORT VAE) on the streaming engine (flux2-mobile.js). Differences:
//  - transformer weights are never resident: ~0.2 GB of small tensors + a few 81 MB slots on the
//    GPU, the 3.5 GB of block matmuls stream from OPFS every step;
//  - ORT (text encoder, reference encoder, VAE decoder) runs in a throw-away Worker per job
//    (ort-worker.js), never on the main thread: terminating the worker is the only way to give
//    a wasm heap back to the OS;
//  - every step count runs on the stock base; an optional LoRA set (lora / loraDirs, e.g. the
//    ~0.39 GB SANA-Sprint set) is applied at run time, never as a second 2.3 GB shard set;
//  - nothing heavy is fetched at construction: tokenizer, text encoder, embeddings and weights are
//    pulled (and cached) on the first generate().
// Every `oneThing` / cool-down / idle-release tactic below exists for the iOS 2 GB WebContent
// cap; the measurements behind them are in the model repo's docs/history/REPORT-ios-mobile.
import {
  createEngineMobile,
  loadWeightsMobile,
  ropeTables,
} from "./flux2-mobile.js";
import { throwIfAborted } from "./rec.js";
import { gatherEmbeddings } from "./embeddings.js";
import { defaultCache } from "./cache.js";
import {
  STREAM_SLOTS,
  SYNC_BYTES_MOBILE,
  WORKER_COOL_MS,
  GPU_IDLE_MS,
  SIDE_STEP,
  MIN_SIDE,
  MAX_SIDE,
  MAX_AREA,
  MAX_AREA_ONE_THING,
  PROMPT_CACHE_BYTES_MOBILE,
  maxAreaFor,
  NEED_GB,
  LEFTOVER_WARN_BYTES,
} from "./limits.js";
import { STAGE, progressEmitter } from "./progress.js";
import { createJobRunner } from "./ort-jobs.js";
import { createLru } from "./lru.js";
import { createLock } from "./serialize.js";
import { validateGenerate } from "./validate.js";
import {
  kleinSigmas,
  randn,
  loraVariantForCall,
  loraDirsFrom,
} from "./sampling.js";
import {
  loadTokenizer,
  encodePromptIds,
  fetchSmall,
  TOKENIZER_URL,
} from "./tokenizer.js";
import {
  unpatchify,
  packLatent,
  tilePlan,
  createTileBlender,
  planarToRgba,
} from "./latent.js";
import { resolveBase, TAE_DIR } from "./model-base.js";

// Square VAE decoders the phone build uses, in latents (r256 / r128): r320's worker peaks
// higher than an iPhone tab survives.
const DECODERS = [32, 16];

export async function createPipelineMobile({
  ort = null, // only its env (wasmPaths / numThreads) is read on the main thread
  wasmPaths = ort?.env?.wasm?.wasmPaths,
  threads = ort?.env?.wasm?.numThreads ?? 1,
  ortUrl = null, // absolute URL of an ORT-web module for the worker; default = the installed onnxruntime-web
  ortDirect = false, // `model.ort` straight from bytes (needs an ORT build that keeps them alive — see below)
  workerUrl = null, // override the worker script location (bundlers that cannot resolve import.meta.url)
  PreTrainedTokenizer,
  base,
  tokenizerUrl,
  device,
  ft = "f16",
  log = console.log,
  onEvent = null,
  slots = STREAM_SLOTS,
  syncBytes = SYNC_BYTES_MOBILE,
  weightsDir = "web_weights_mobile",
  decoder = "full", // 'full' (the r* decoders, tiled) | 'tiny' (fal's 2.9M TAE, one pass, softer)
  taeDir = TAE_DIR,
  lora = null, // opt-in LoRA at every step count: 'sprint' (the SANA-Sprint set) or a directory under base
  loraDir = null, // opt-in: a LoRA directory for 2 steps only (older form; prefer `lora`)
  loraDirs = {}, // opt-in LoRA sets by step count, e.g. { '3step': 'my_lora_3step' }; win over `lora` per count
  oneThing = false,
  gpuIdleMs = oneThing ? GPU_IDLE_MS : 0,
  cache = defaultCache,
  maxArea, // px² cap override; default: min(device binding cap, phone budget)
  promptCacheBytes = PROMPT_CACHE_BYTES_MOBILE, // bound on memoised prompt embeddings (LRU)
}) {
  base = resolveBase(base);
  if (decoder !== "full" && decoder !== "tiny")
    throw new Error(`decoder must be 'full' or 'tiny', not '${decoder}'`);
  if (!wasmPaths)
    throw new Error(
      "createPipelineMobile: wasmPaths (where the ORT wasm files are served from) is required",
    );
  // Progress: `onEvent` gets { stage, detail } events (progress.js); without it the sentences go to `log`.
  const emit = progressEmitter({ onEvent, log });
  const {
    cachedFetch,
    cachedRange,
    requestPersistence,
    cacheInfo,
    clearCache,
  } = cache;
  // One base shard set for every step count, plus optional run-time LoRA sets: `lora` at every
  // count and/or one per `<steps>step` variant (resident on top of the same streamed base).
  const loras = loraDirsFrom(lora, {
    ...(loraDir ? { "2step": loraDir } : {}),
    ...loraDirs,
  });
  const persisted = await requestPersistence();
  const info = await cacheInfo();
  emit(STAGE.CACHE, {
    backend: info.backend,
    persisted,
    bytes: info.bytes,
    quota: info.quota ?? 0,
    usage: info.usage ?? 0,
  });
  if ((info.usage ?? 0) > (info.bytes ?? 0) + LEFTOVER_WARN_BYTES)
    emit(STAGE.WARNING, {
      code: "leftovers",
      usage: info.usage,
      bytes: info.bytes,
      others: info.others,
    });
  if (info.backend === "none") emit(STAGE.WARNING, { code: "no-storage" });
  else if (info.quota && info.quota < NEED_GB * 2 ** 30)
    emit(STAGE.WARNING, { code: "quota", quota: info.quota, needGB: NEED_GB });
  const CF = (url, opts = {}) => cachedFetch(url, { retries: 4, ...opts }); // resumes partials after a dropped connection
  const P = { device, base, decoder, slots, syncBytes, destroyed: false };
  const alive = () => {
    if (P.destroyed) throw new Error("pipeline destroyed");
  };
  // Text side, fetched on first use and cached in OPFS from then on.
  const teDir = base.te || "te_onnx_slim",
    TE = `${base.root}/${teDir}`;
  let embMeta,
    embUrl,
    embRow,
    embSize,
    textReady = null;
  P.ensureText = () =>
    (textReady ??= (async () => {
      emit(STAGE.TOKENIZER);
      P.tok = await loadTokenizer({
        base: tokenizerUrl ?? base.tok ?? TOKENIZER_URL,
        PreTrainedTokenizer,
      });
      emit(STAGE.TEXT_ENCODER);
      // te_onnx_slim: the TE graph without its 594 MB fp32 embedding table; the table is a separate
      // f16 file the prompt's 128 rows are read from by byte range, so the ORT session is 0.38 GB
      // instead of 0.96 GB. Warm the cache only: never pull either file into the heap here.
      await CF(`${TE}/model.onnx.data`, {
        noData: true,
        onProgress: (l, t, c) =>
          emit(
            STAGE.TEXT_ENCODER,
            c ? { cached: true } : { loaded: l, total: t },
          ),
      });
      embMeta = await fetchSmall(`${TE}/embed.json`);
      embUrl = `${TE}/${embMeta.file}`;
      embRow = embMeta.dim * 2;
      embSize = embMeta.vocab * embRow;
      await CF(embUrl, {
        noData: true,
        onProgress: (l, t, c) =>
          emit(
            STAGE.EMBEDDINGS,
            c ? { cached: true } : { loaded: l, total: t },
          ),
      });
      P.bn = await fetchSmall(`${base.root}/vae_onnx/bn_stats.json`);
    })().catch((e) => {
      textReady = null;
      throw e;
    })); // a failed download is retried on the next call
  P.src = null;
  P.lora = null;
  P.loraVariant = null;
  P.engines = {};
  P.ensureWeights = async () => {
    if (P.src) return;
    const t0 = performance.now();
    P.src = await loadWeightsMobile(device, `${base.root}/${weightsDir}`, {
      cachedFetch: CF,
      cachedRange,
      ft,
      onUpload: (loaded, total) =>
        emit(STAGE.WEIGHTS_UPLOAD, { loaded, total }),
      onProgress: (i, n, l, t, cached) =>
        emit(
          STAGE.WEIGHTS,
          cached
            ? { shard: i + 1, shards: n, cached }
            : { shard: i + 1, shards: n, loaded: l, total: t },
        ),
    });
    emit(STAGE.WEIGHTS_READY, {
      residentBytes: P.src.residentBytes,
      streamedBytes: P.src.streamedBytes,
      seconds: (performance.now() - t0) / 1000,
    });
  };
  // LoRA variants are cheap to swap: ~100 MB resident (cached after the first download), the
  // engine plan is rebuilt in well under a second, the streamed base never moves.
  P.ensureLora = async (variant = "") => {
    if (P.loraVariant === variant) return;
    P.dropLora();
    if (variant) {
      if (!loras[variant]) throw new Error(`unknown LoRA variant '${variant}'`);
      const t0 = performance.now();
      P.lora = await loadWeightsMobile(
        device,
        `${base.root}/${loras[variant]}`,
        {
          cachedFetch: CF,
          cachedRange,
          ft,
          stream: false,
          onUpload: (loaded, total) =>
            emit(STAGE.WEIGHTS_UPLOAD, { loaded, total }),
          onProgress: (i, n, l, t, cached) =>
            emit(
              STAGE.LORA,
              cached ? { variant, cached } : { variant, loaded: l, total: t },
            ),
        },
      );
      if (P.lora.format !== "lora-i8" || !P.lora.rank)
        throw new Error(`${loras[variant]}: not a lora-i8 set`);
      emit(STAGE.LORA_READY, {
        variant,
        rank: P.lora.rank,
        residentBytes: P.lora.residentBytes,
        seconds: (performance.now() - t0) / 1000,
      });
    }
    P.loraVariant = variant;
  };
  P.dropEngines = () => {
    for (const k of Object.keys(P.engines)) {
      P.engines[k].eng.destroy();
      delete P.engines[k];
    }
  };
  P.dropLora = () => {
    P.dropEngines(); // the plan bakes the LoRA dispatches in
    if (P.lora) for (const b of P.lora.resident.values()) b.destroy?.();
    P.lora = null;
    P.loraVariant = null;
  };
  P.dropWeights = () => {
    P.dropLora();
    if (P.src) for (const b of P.src.resident.values()) b.destroy?.();
    P.src = null;
  };
  P.embedCache = createLru({ maxBytes: promptCacheBytes });
  P.cacheInfo = cacheInfo;
  P.clearCache = clearCache;
  // One job at a time: generate / encodeRef / encodePrompt share the engines, slots and workers.
  const lock = createLock();
  P.pending = () => lock.pending;
  const encodePrompt = async (prompt, maxLen = 128) => {
    await P.ensureText();
    const { ids, mask } = encodePromptIds(P.tok, prompt, maxLen);
    // Repeated tokens (especially padding) share one range read and conversion per prompt.
    const emb = await gatherEmbeddings(ids, embMeta.dim, (id) =>
      cachedRange(embUrl, id * embRow, embRow, {
        size: embSize,
      }),
    );
    return await P.runOnnx("text encoder", teDir, {
      inputs_embeds: {
        type: "float32",
        data: emb,
        dims: [1, maxLen, embMeta.dim],
      },
      attention_mask: { type: "int64", data: mask, dims: [1, maxLen] },
    });
  };
  // Public: memoised like generate()'s own encode, so a loop can encode its next prompts up front
  // and every later generate() skips the text encoder worker.
  P.encodePrompt = (prompt, maxLen = 128) =>
    lock(async () => {
      const ck = `${prompt}|${maxLen}`;
      let ehs = P.embedCache.get(ck);
      if (!ehs) {
        ehs = await encodePrompt(prompt, maxLen);
        P.embedCache.set(ck, ehs);
      }
      return ehs;
    });
  // A host may set P.abort = true (another tab took the generate lock over): the run stops at the
  // next phase boundary. `signal` in generate() is the same thing as an AbortSignal.
  P.abort = false;
  P.checkAbort = (signal) => {
    alive();
    throwIfAborted(signal);
    if (P.abort) {
      P.abort = false;
      throw new DOMException(
        "aborted: another run took over generation",
        "AbortError",
      );
    }
  };
  // A terminated Worker's wasm heap leaves the process footprint seconds later, so the next big
  // allocation (transformer upload, the next ONNX job) waits workerCoolMs after the last worker
  // ended — idling, the image itself is not delayed. WORKER_COOL_MS with oneThing.
  P.workerCoolMs = oneThing ? WORKER_COOL_MS : 0;
  P.workerEndedAt = -Infinity;
  // Per-job model file and ORT session options (merged in the worker). Text encoder: no
  // pre-packing of its MatMulNBits (a second copy of the weights in the heap; peak 1.3 → 0.8 GB,
  // same speed, bit-identical). VAE decoder / reference encoder with `ortDirect`: ORT-format
  // `model.ort` used straight from the model bytes (peak 823 → 555 MB at 128²) — this needs an
  // ORT-web build that keeps the bytes alive after session creation (stock onnxruntime-web frees
  // them: `use_ort_model_bytes_directly` would then read freed memory), so it is opt-in and meant
  // for a patched build passed through `ortUrl`. A missing or failing .ort falls back to
  // model.onnx + data once.
  const ORT_DIRECT = {
    extra: {
      session: {
        use_ort_model_bytes_directly: "1",
        use_ort_model_bytes_for_initializers: "1",
      },
    },
  };
  P.ortFile = ortDirect
    ? { "VAE decoder": "model.ort", "reference encoder": "model.ort" }
    : {};
  P.ortOpts = {
    "text encoder": { extra: { session: { disable_prepacking: "1" } } },
    ...(ortDirect
      ? { "VAE decoder": ORT_DIRECT, "reference encoder": ORT_DIRECT }
      : {}),
  };
  P.coolDown = async (what) => {
    const left = P.workerEndedAt + P.workerCoolMs - performance.now();
    if (left <= 0) return;
    emit(STAGE.COOLDOWN, { seconds: left / 1000, before: what });
    await new Promise((r) =>
      setTimeout(
        r,
        Math.max(0, P.workerEndedAt + P.workerCoolMs - performance.now()),
      ),
    );
  };
  // `onPart(i, out)` streams a feeds list's outputs (VAE tiles) as they are decoded; `onStart` is
  // called before each attempt so a consumer can start over if the .ort attempt fails midway.
  P.runOnnx = async (label, path, feeds, { onPart, onStart } = {}) => {
    await P.coolDown(`the ${label}`);
    try {
      onStart?.();
      return await jobs.run(label, path, feeds, {
        file: P.ortFile[label] || "model.onnx",
        opts: P.ortOpts[label] || null,
        onPart,
      });
    } catch (e) {
      if (P.ortFile[label] && P.ortFile[label] !== "model.onnx") {
        emit(STAGE.WORKER_FALLBACK, {
          label,
          file: P.ortFile[label],
          error: e?.message || e,
        });
        P.ortFile[label] = "model.onnx";
        delete P.ortOpts[label];
        return P.runOnnx(label, path, feeds, { onPart, onStart });
      }
      throw e;
    } finally {
      P.workerEndedAt = performance.now();
    }
  };
  const jobs = createJobRunner({
    workerUrl,
    ortUrl,
    wasmPaths,
    threads,
    cache,
    root: base.root,
    onLog: (text) => emit(STAGE.WORKER, { text }),
  });
  P.workers = jobs.workers;
  const encodeRef = async (chw, res) => {
    await P.ensureText();
    const z = await P.runOnnx("reference encoder", `vae_onnx/enc${res}`, {
      image: { type: "float32", data: chw, dims: [1, 3, res, res] },
    });
    return packLatent(z, res, P.bn);
  };
  P.encodeRef = (chw, res) => lock(() => encodeRef(chw, res));
  // Any width × height (each MIN_SIDE…MAX_SIDE, a multiple of 16). The transformer runs a rectangular token
  // grid (ropeTables carries the aspect); the VAE decoders are fixed-shape squares, so a rectangle
  // is decoded as a grid of overlapping square tiles, all tiles of one image going through one
  // worker session. The area is capped by what the device can bind for the widest activation
  // buffer (limits.js maxAreaFor) and, with oneThing, by the phone budget MAX_AREA_ONE_THING.
  P.maxArea =
    maxArea ??
    maxAreaFor(device.limits, {
      es: ft === "f16" ? 2 : 4,
      cap: oneThing ? MAX_AREA_ONE_THING : MAX_AREA,
    });
  P.sizeLimits = () => ({
    sideStep: SIDE_STEP,
    minSide: MIN_SIDE,
    maxSide: MAX_SIDE,
    maxArea: P.maxArea,
  });
  /** Throws for a size, step count or reference this build cannot run; nothing is loaded. */
  P.validate = (opts) =>
    validateGenerate(opts, {
      sizeLimits: P.sizeLimits(),
      label: "mobile build: ",
    });
  P.generate = (opts) => lock(() => generate(opts));
  const generate = async ({
    prompt,
    res = 256,
    width = res,
    height = res,
    steps = 4,
    seed = 42,
    refTokens = null,
    decoder: dec = decoder, // per-call override of the pipeline's decoder
    lora, // per-call override: false = stock weights, true = the configured `lora`; unset = by step count
    onStep,
    onProgress,
    signal,
  }) => {
    P.checkAbort(signal);
    if (dec !== "full" && dec !== "tiny")
      throw new Error(`decoder must be 'full' or 'tiny', not '${dec}'`);
    const { W, H } = P.validate({ width, height, steps, refTokens });
    const variant = loraVariantForCall(lora, steps, loras); // stock base unless a LoRA is configured for it
    const hTok = H / 16,
      wTok = W / 16,
      S = hTok * wTok,
      T = 128,
      t = {};
    let t0 = performance.now();
    const ck = `${prompt}|${T}`;
    clearTimeout(P.idleTimer);
    let ehs = P.embedCache.get(ck);
    if (!ehs) {
      // oneThing (iPhone): the text encoder's worker (~0.75 GB peak) never runs beside the resident
      // transformer + LoRA + slots; a new prompt re-uploads them (~5 s from OPFS).
      if (oneThing && P.src) {
        emit(STAGE.RELEASE, { reason: "text encoder" });
        P.dropWeights();
      }
      emit(STAGE.ENCODE_PROMPT);
      ehs = await encodePrompt(prompt, T);
      P.embedCache.set(ck, ehs);
    }
    t.te = performance.now() - t0;
    P.checkAbort(signal);
    await P.coolDown("the transformer upload");
    await P.ensureWeights();
    await P.ensureLora(variant);
    P.checkAbort(signal);
    // The reference is always a square (enc128/enc256): its side in tokens is √R.
    const R = refTokens ? refTokens.length / 128 : 0,
      refSide = Math.round(Math.sqrt(R)),
      ekey = `${hTok}x${wTok}|${R}|${variant}`;
    if (!P.engines[ekey]) {
      P.dropEngines();
      const { cos, sin } = ropeTables(S, T, hTok, R, refSide, wTok);
      emit(STAGE.BUILD_ENGINE);
      P.engines[ekey] = {
        eng: await createEngineMobile(device, P.src, {
          S,
          T,
          R,
          ft,
          slots,
          syncBytes,
          lora: P.lora,
        }),
        cos,
        sin,
      };
    }
    const { eng, cos, sin } = P.engines[ekey];
    const sig = kleinSigmas(S, steps);
    let x = randn(S * 128, seed);
    t0 = performance.now();
    eng.setInputs(x, ehs, sig[0], cos, sin, refTokens);
    x = await eng.runLoop(sig, 1000, {
      onStep,
      signal,
      onSegment: (...a) => {
        P.checkAbort();
        onProgress?.(...a);
      },
    });
    P.checkAbort(signal);
    // oneThing (iPhone): the VAE decoder's worker is the run's biggest CPU-side moment (~1.1 GB at
    // 128²); the transformer is not needed until the next prompt, which drops it anyway.
    if (oneThing) {
      emit(STAGE.RELEASE, { reason: "VAE decoder" });
      P.dropWeights();
    }
    t.denoise = performance.now() - t0;
    t.stream = { ...eng.stats };
    t0 = performance.now();
    const z = unpatchify(x, hTok, wTok, P.bn);
    P.checkAbort(signal);
    let rgba;
    if (dec === "tiny") {
      // The TAE takes the whole latent in one worker pass (dynamic shape): no tiles.
      const rgb = await P.runOnnx("VAE decoder", taeDir, {
        z: { type: "float32", data: z, dims: [1, 32, 2 * hTok, 2 * wTok] },
      });
      rgba = planarToRgba(rgb, W, H);
    } else {
      const plan = tilePlan(z, hTok, wTok, DECODERS);
      if (plan.tiles.length > 1)
        emit(STAGE.DECODE, {
          rows: plan.ys.length,
          cols: plan.xs.length,
          px: plan.tp,
        });
      // All tiles go through one worker session; each comes back as soon as it is decoded and is
      // blended into the image at once, so neither side holds more than one decoded tile.
      const feeds = plan.tiles.map((tile) => ({
        z: { type: "float32", data: tile.zt, dims: [1, 32, plan.tl, plan.tl] },
      }));
      let blender;
      await P.runOnnx("VAE decoder", `vae_onnx/r${plan.tp}`, feeds, {
        onStart: () => (blender = createTileBlender(plan, W, H)),
        onPart: (i, rgb) => blender.add(i, rgb),
      });
      rgba = blender.finish();
    }
    t.decode = performance.now() - t0;
    // gpuIdleMs (iPhone): an idle tab holding ~0.9 GB of GPU buffers is what WebKit's periodic
    // footprint check kills. Release after a pause; the next generate re-uploads.
    if (gpuIdleMs)
      P.idleTimer = setTimeout(() => {
        P.dropWeights();
        emit(STAGE.IDLE_RELEASE);
      }, gpuIdleMs);
    return {
      rgba,
      width: W,
      height: H,
      res: W === H ? W : undefined,
      timings: t,
    };
  };

  /** Release everything: in-flight workers, GPU weights, engines, memoised prompts. */
  P.destroy = () => {
    P.destroyed = true;
    clearTimeout(P.idleTimer);
    jobs.terminateAll("pipeline destroyed");
    P.dropWeights();
    P.embedCache.clear();
    textReady = null;
  };
  return P;
}
