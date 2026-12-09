// Desktop pipeline: tokenizer + ORT text encoder -> WGSL transformer FlowMatch loop -> bn denorm
// + unpatchify -> ORT VAE decoder (tiled). The int8 transformer lives on the GPU (~4 GB).
// Component split per the measured verdicts: matmul-dense transformer on hand-written WGSL
// (13-15 TF/s vs ORT's 2-3 on half its shapes; no 4 GB wasm ceiling), conv/LLM-shaped ends on
// onnxruntime-web's wasm execution provider.
import { createEngine, loadWeights, ropeTables } from "./flux2.js";
import { throwIfAborted } from "./rec.js";
import {
  PROMPT_CACHE_BYTES,
  SIDE_STEP,
  MIN_SIDE,
  MAX_SIDE,
  maxAreaFor,
} from "./limits.js";
import { STAGE, progressEmitter } from "./progress.js";
import { createSessionPool } from "./ort-sessions.js";
import { createLru } from "./lru.js";
import { createLock } from "./serialize.js";
import { validateGenerate } from "./validate.js";
import { defaultCache } from "./cache.js";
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
export { kleinSigmas, computeEmpiricalMu, loraVariantFor } from "./sampling.js";
export { resolveBase, TAE_DIR };

// Square VAE decoders in the repo, in latents (r320 / r256 / r128). enc512 exists too but
// overflows ORT-web's shape math, so a reference is encoded at ≤ 256².
const DECODERS = [40, 32, 16];

export async function createPipeline({
  ort,
  PreTrainedTokenizer,
  base,
  tokenizerUrl,
  device,
  ft = "f32",
  log = console.log,
  onEvent = null, // progress as { stage, detail } events (progress.js); supersedes `log` when given
  lora = null, // opt-in LoRA at every step count: 'sprint' (the SANA-Sprint set) or a directory under base
  loraDirs = {}, // opt-in LoRA sets by step count, e.g. { '2step': 'my_lora_2step' }; win over `lora` per count
  weightsDir = "web_weights",
  teDir = "te_onnx",
  decoder = "full", // 'full' (the r* decoders, tiled) | 'tiny' (fal's 2.9M TAE, one pass, softer)
  taeDir = TAE_DIR,
  cache = defaultCache,
  maxArea, // px² cap override; default: what the device can bind (limits.js maxAreaFor)
  promptCacheBytes = PROMPT_CACHE_BYTES, // bound on memoised prompt embeddings (LRU)
}) {
  base = resolveBase(base);
  if (decoder !== "full" && decoder !== "tiny")
    throw new Error(`decoder must be 'full' or 'tiny', not '${decoder}'`);
  loraDirs = loraDirsFrom(lora, loraDirs);
  const emit = progressEmitter({ onEvent, log });
  const {
    cachedFetch,
    cachedRange,
    requestPersistence,
    cacheInfo,
    clearCache,
  } = cache;
  // Durable storage first: without it the browser may evict several GB under pressure.
  const persisted = await requestPersistence();
  const info = await cacheInfo();
  emit(STAGE.CACHE, { backend: info.backend, persisted, bytes: info.bytes });
  const CF = (url, opts = {}) => cachedFetch(url, { retries: 2, ...opts });
  const P = { device, base, decoder, destroyed: false };
  const alive = () => {
    if (P.destroyed) throw new Error("pipeline destroyed");
  };
  emit(STAGE.TOKENIZER);
  P.tok = await loadTokenizer({
    base: tokenizerUrl ?? base.tok ?? TOKENIZER_URL,
    PreTrainedTokenizer,
  });
  // ORT sessions are ephemeral (ort-sessions.js); the text encoder's 1 GB of weights stays in
  // RAM for the tab's life so a session can be re-created from bytes in ~100-300 ms.
  P.ort = createSessionPool({ ort, root: base.root, fetchBytes: CF });
  P.onnxData = P.ort.onnxData;
  P.sessions = P.ort.sessions;
  P.withSession = (path, fn) => (alive(), P.ort.withSession(path, fn));
  emit(STAGE.TEXT_ENCODER, { ramCached: true });
  await P.ort.preload(teDir, {
    onProgress: (l, t, c) =>
      emit(STAGE.TEXT_ENCODER, c ? { cached: true } : { loaded: l, total: t }),
  });
  P.bn = await fetchSmall(`${base.root}/vae_onnx/bn_stats.json`);
  // Weights load lazily AFTER the first prompt encode: Chrome's per-page GPU budget (~5 GB
  // observed on a 24 GB card) cannot host the 1.6 GB TE beside the 3.8 GB transformer, so the
  // two take turns.
  P.weights = null;
  P.engines = {};
  // The stock int8 set is the only transformer download. Every step count runs on it; a LoRA
  // (e.g. the SANA-Sprint set, ~0.39 GB) is applied at run time only when `lora` / `loraDirs`
  // names one for that step count.
  P.ensureWeights = async () => {
    if (P.weights) return;
    const t0 = performance.now();
    P.weights = await loadWeights(device, `${base.root}/${weightsDir}`, {
      cachedFetch: CF,
      cachedRange,
      ft,
      onProgress: (i, n, l, t, cached) =>
        emit(
          STAGE.WEIGHTS,
          cached
            ? { shard: i + 1, shards: n, cached }
            : { shard: i + 1, shards: n, loaded: l, total: t },
        ),
    });
    emit(STAGE.WEIGHTS_READY, {
      variant: "",
      seconds: (performance.now() - t0) / 1000,
    });
  };
  P.dropEngines = () => {
    for (const k of Object.keys(P.engines)) {
      P.engines[k].eng.destroy();
      delete P.engines[k];
    }
  };
  P.dropWeights = () => {
    if (!P.weights) return;
    P.dropEngines();
    for (const buf of P.weights.values()) buf.destroy?.();
    P.weights = null;
  };
  P.lora = null;
  P.loraVariant = null;
  P.ensureLora = async (variant = "") => {
    if (P.loraVariant === variant) return;
    P.dropLora();
    if (variant) {
      if (!loraDirs[variant])
        throw new Error(`unknown LoRA variant '${variant}'`);
      const t0 = performance.now();
      P.lora = await loadWeights(device, `${base.root}/${loraDirs[variant]}`, {
        cachedFetch: CF,
        cachedRange,
        ft,
        onProgress: (i, n, l, t, cached) =>
          emit(
            STAGE.LORA,
            cached ? { variant, cached } : { variant, loaded: l, total: t },
          ),
      });
      if (P.lora.format !== "lora-i8" || !P.lora.rank)
        throw new Error(`${loraDirs[variant]}: not a lora-i8 set`);
      emit(STAGE.LORA_READY, {
        variant,
        rank: P.lora.rank,
        seconds: (performance.now() - t0) / 1000,
      });
    }
    P.loraVariant = variant;
  };
  P.dropLora = () => {
    P.dropEngines(); // plans bake the LoRA dispatches in
    if (P.lora) for (const buf of P.lora.values()) buf.destroy?.();
    P.lora = null;
    P.loraVariant = null;
  };
  P.embedCache = createLru({ maxBytes: promptCacheBytes });
  P.cacheInfo = cacheInfo;
  P.clearCache = clearCache;
  // One job at a time: generate / encodeRef / encodePrompt share the engines and sessions.
  const lock = createLock();
  P.pending = () => lock.pending;

  const encodePrompt = async (prompt, maxLen = 128) => {
    const { ids, mask } = encodePromptIds(P.tok, prompt, maxLen);
    return await P.withSession(teDir, async (te) => {
      const r = await te.run({
        input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [
          1,
          maxLen,
        ]),
        attention_mask: new ort.Tensor("int64", mask, [1, maxLen]),
      });
      return r[te.outputNames[0]].data; // Float32Array [1*maxLen*7680]
    });
  };

  // Public: memoised like generate()'s own encode, so a loop can encode its next prompts up front
  // (the Orin demo's "burst" pattern) and every later generate() skips the text encoder.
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

  /** chw: Float32Array [3*res*res] in [-1,1] -> [R,128] normalised packed latent tokens. */
  const encodeRef = async (chw, res) => {
    const z = await P.withSession(
      `vae_onnx/enc${res}`,
      async (s) =>
        (
          await s.run({
            image: new ort.Tensor("float32", chw, [1, 3, res, res]),
          })
        )[s.outputNames[0]].data,
    );
    return packLatent(z, res, P.bn);
  };
  P.encodeRef = (chw, res) => lock(() => encodeRef(chw, res));

  // Output size: any width × height that is a multiple of SIDE_STEP px (one token), each side
  // MIN_SIDE…MAX_SIDE (limits.js), area within what the device can bind for the widest
  // activation buffer. Denoise cost scales with S = tokens (plus the attention's S²).
  P.MAX_SIDE = MAX_SIDE;
  P.maxArea =
    maxArea ?? maxAreaFor(device.limits, { es: ft === "f16" ? 2 : 4 });
  P.sizeLimits = () => ({
    sideStep: SIDE_STEP,
    minSide: MIN_SIDE,
    maxSide: MAX_SIDE,
    maxArea: P.maxArea,
  });
  /** Throws for a size, step count or reference the pipeline cannot run; nothing is loaded. */
  P.validate = (opts) => validateGenerate(opts, { sizeLimits: P.sizeLimits() });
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
    signal,
  }) => {
    alive();
    if (dec !== "full" && dec !== "tiny")
      throw new Error(`decoder must be 'full' or 'tiny', not '${dec}'`);
    throwIfAborted(signal);
    const { W, H } = P.validate({ width, height, steps, refTokens });
    // Stock distilled weights at any step count; a LoRA only when `lora` / loraDirs names one for it.
    const variant = loraVariantForCall(lora, steps, loraDirs);
    const hTok = H / 16,
      wTok = W / 16,
      S = hTok * wTok,
      T = 128;
    const t = {};
    let t0 = performance.now();
    const ck = `${prompt}|${T}`;
    let ehs = P.embedCache.get(ck);
    if (!ehs) {
      emit(STAGE.ENCODE_PROMPT);
      try {
        ehs = await encodePrompt(prompt, T);
      } catch (e) {
        // Page GPU budget: evict the transformer, encode, reload below. Say why.
        emit(STAGE.WARNING, {
          code: "text-encoder-retry",
          text: `text encoder failed (${e?.message || e}) — releasing the transformer and retrying`,
        });
        P.dropWeights();
        ehs = await encodePrompt(prompt, T);
      }
      P.embedCache.set(ck, ehs);
    }
    t.te = performance.now() - t0;
    throwIfAborted(signal);
    await P.ensureWeights();
    await P.ensureLora(variant);
    throwIfAborted(signal);
    const R = refTokens ? refTokens.length / 128 : 0;
    const refSide = Math.round(Math.sqrt(R)); // encodeRef() always produces a square grid
    // The engine's buffers depend on S only; the RoPE tables carry the aspect ratio.
    const ekey = `${hTok}x${wTok}|${R}|${variant}`;
    if (!P.engines[ekey]) {
      P.dropEngines(); // one configuration resident at a time
      const { cos, sin } = ropeTables(S, T, hTok, R, refSide, wTok);
      emit(STAGE.BUILD_ENGINE);
      P.engines[ekey] = {
        eng: await createEngine(device, P.weights, {
          S,
          T,
          R,
          ft,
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
    x = await eng.runLoop(sig, 1000, { onStep, signal }); // chunked submits, Euler on-GPU
    t.denoise = performance.now() - t0;
    throwIfAborted(signal);
    // tokens [S,128] -> bn denorm -> latent [32, 2hTok, 2wTok] -> tiled decode on ORT's wasm EP.
    // (The WebGPU EP is faster, ~70 ms vs seconds, but a failed session create on the page's
    // shared ~4.9 GB GPU budget was measured to leave the engine's own buffers invalid.)
    t0 = performance.now();
    const z = unpatchify(x, hTok, wTok, P.bn);
    let rgba;
    if (dec === "tiny") {
      // The TAE takes the whole latent in one pass (dynamic shape): no tiles, no blending.
      const rgb = await P.withSession(
        taeDir,
        async (vae) =>
          (
            await vae.run({
              z: new ort.Tensor("float32", z, [1, 32, 2 * hTok, 2 * wTok]),
            })
          )[vae.outputNames[0]].data,
      );
      rgba = planarToRgba(rgb, W, H);
    } else {
      const plan = tilePlan(z, hTok, wTok, DECODERS);
      if (plan.tiles.length > 1)
        emit(STAGE.DECODE, {
          rows: plan.ys.length,
          cols: plan.xs.length,
          px: plan.tp,
        });
      // Each tile is blended into the image as soon as it is decoded (createTileBlender), so at
      // most one decoded tile is alive at a time.
      const model = `vae_onnx/r${plan.tp}`,
        blender = createTileBlender(plan, W, H);
      for (const [i, tile] of plan.tiles.entries()) {
        throwIfAborted(signal);
        const rgb = await P.withSession(
          model,
          async (vae) =>
            (
              await vae.run({
                z: new ort.Tensor("float32", tile.zt, [
                  1,
                  32,
                  plan.tl,
                  plan.tl,
                ]),
              })
            )[vae.outputNames[0]].data,
        );
        blender.add(i, rgb);
      }
      rgba = blender.finish();
    }
    t.decode = performance.now() - t0;
    return {
      rgba,
      width: W,
      height: H,
      res: W === H ? W : undefined,
      timings: t,
    };
  };

  /** Release everything this pipeline holds: ORT sessions, GPU weights, engines, RAM copies.
   *  The GPUDevice is the caller's. */
  P.destroy = () => {
    P.destroyed = true;
    P.ort.destroy();
    P.dropLora();
    P.dropWeights();
    P.embedCache.clear();
  };
  return P;
}
