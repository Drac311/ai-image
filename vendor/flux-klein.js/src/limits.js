// Every tuned budget of the engine in one place, each with the measurement that set it.
// Import from here instead of re-typing a number. None of these change a byte on disk or a
// result; they are throughput / UI-latency / survival knobs, and every one of them was set on a
// specific machine and browser (named next to it) — re-measure before trusting one elsewhere.

// --- GPU submission ---------------------------------------------------------------------------
// Dispatches per command buffer in the resident forward (rec-resident.js). Metal preempts only
// at command-buffer boundaries: one monolithic submit for a whole denoise locked the compositor
// out of the GPU and froze the browser for the run (M1 Pro, Chrome). ~160 keeps the progress
// line painting; batched dispatch cost is 25 µs vs 419 µs per submit, so this is a UI knob, not
// a throughput one.
export const CHUNK_DISPATCHES = 160;

// --- Upload staging ---------------------------------------------------------------------------
// `writeBuffer` copies pile up in the GPU process until a submit is drained. Resident loader
// (flux2.js): several GB of transient staging beachballed a 16 GB unified-memory Mac; 256 MB
// between `onSubmittedWorkDone` drains was the largest step that did not. Streaming loader
// (flux2-mobile.js): the same drain at 64 MB, because the iOS tab is killed at 2 GB total and
// the ~0.2 GB of resident tensors are uploaded while a text-encoder worker's heap may still be
// leaving the process.
export const STAGING_DRAIN_RESIDENT = 256 << 20;
export const STAGING_DRAIN_STREAM = 64 << 20;

// --- Weight streaming ring (rec-stream.js) ------------------------------------------------
// Slot buffers in the ring: with three, the CPU uploads tensor k+1 while the GPU runs k and
// k−1 is still in flight; a fourth slot measured no gain (M1 Pro, int4, 128²/256²), and each
// slot is the largest streamed tensor (81 MB int8 / 41 MB int4 for Klein).
export const STREAM_SLOTS = 3;
// Bytes of run-ahead before `await onSubmittedWorkDone()`: bounds Dawn's staging memory
// without stalling the overlap of OPFS read / upload / compute. 256 MB is the engine default
// (Deno benches, desktops); the mobile pipeline passes 128 MB — half the run-ahead for the
// phone's memory cap at no measured cost (int4 stream 128² 3.6 s / 256² 5.2 s either way).
export const SYNC_BYTES = 256 << 20;
export const SYNC_BYTES_MOBILE = 128 << 20;

// --- ORT sessions -----------------------------------------------------------------------------
// ORT's wasm thread pool spin-waits while a session exists: an idle session cost a CPU core and
// kept fans up. Sessions are released after this much idle — long enough that a burst of
// generations reuses the VAE decoder (create costs 100–300 ms), short enough that an idle tab
// goes quiet. Desktop and the mobile VAE decoder use it; the mobile text encoder releases at
// once (its output is memoised and the transformer is about to need every byte the tab has).
export const ORT_IDLE_MS = 15000;
// Prompt embedding cache bound (bytes). One 128-token embedding is 128×7680 f32 = 3.75 MiB;
// 64 MiB keeps ~17 prompts on desktop, 16 MiB ~4 on a phone.
export const PROMPT_CACHE_BYTES = 64 << 20;
export const PROMPT_CACHE_BYTES_MOBILE = 16 << 20;
// iOS (`oneThing`): a terminated Worker's wasm heap — the TE session is ~1.3 GB of it — leaves
// the process footprint ~8 s after terminate() when the main thread is idle, ~20 s when it is
// busy uploading (Mac Safari 26, footprint(1)); the iPhone is killed at 2 GB while the two
// overlap. The next big allocation waits this long after the last worker ended.
export const WORKER_COOL_MS = 10000;
// iOS: a tab sitting on ~0.9 GB of GPU buffers is what WebKit's periodic footprint check kills,
// and what a crash leaves in the GPU process for the reloaded page to die on. Release the
// transformer after this much idle; the next generate re-uploads it (~5 s on the phone).
export const GPU_IDLE_MS = 25000;

// --- Image size -----------------------------------------------------------------------------
// One token = 16 px; each side 128…1024. The VAE decodes any size as overlapping square tiles
// (latent.js tilePlan), so the side cap is not a decoder limit: it bounds the activation
// buffers (the largest, the fused single-block projection, is St·27648·es — 233 MB at 1024²
// f16; attention itself is fused and materialises no scores) and the time the S² attention
// takes. Per device the real cap is maxAreaFor() below; 1024 is the ceiling it is clamped to.
// (A monolithic 512² decoder or encoder overflows ORT-web's 32-bit shape math — SafeInt
// "Integer overflow" in OrtRun — so the reference is encoded at ≤ 256².)
export const SIDE_STEP = 16;
export const MIN_SIDE = 128;
export const MAX_SIDE = 1024;
// Area budget of the phone build: MAX_AREA everywhere except `oneThing` (iPhone), where 512² is
// what a first cold run survives on a phone; back-to-back runs with new prompts (the text-encoder
// heap and the transformer upload overlap then) are what to watch before moving it (ENGINE.md §5).
export const MAX_AREA = MAX_SIDE * MAX_SIDE;
export const MAX_AREA_ONE_THING = 512 * 512;
// Width of the widest activation row, the fused single-block projection q | k | v | mlp
// (models/flux2.js FB = 3·D + 2·FF); repeated here so the budget math has no import from the
// model module.
const WIDEST_ROW = 3 * 3072 + 2 * 9216;
/** Largest output area (px²) whose widest activation buffer the device can bind: one storage
 *  binding of St·WIDEST_ROW·es bytes, St = image + text + reference tokens. WebGPU has no
 *  free-memory query, so this is the binding-limit cap only; whether the whole activation set
 *  plus the weights fits is only known by allocating it. Clamped to MAX_AREA. `limits` is a
 *  GPUDevice.limits (or adapter.limits). */
export function maxAreaFor(
  limits,
  { es = 2, textTokens = 128, refTokens = 256, cap = MAX_AREA } = {},
) {
  const bytes = Math.min(
    limits?.maxStorageBufferBindingSize ?? 128 << 20,
    limits?.maxBufferSize ?? 256 << 20,
  );
  const St = Math.floor(bytes / (WIDEST_ROW * es));
  const S = St - textTokens - refTokens; // image tokens
  const area = Math.max(0, S) * SIDE_STEP * SIDE_STEP;
  return Math.min(cap, area);
}

// --- Storage (mobile pipeline) --------------------------------------------------------------
// What the mobile build needs on disk: TE 0.38 + embeddings 0.31 + int4 shards 2.3 + VAE, plus
// 0.1 for an optional LoRA, roughly; a quota below it makes the browser refuse to keep the model.
export const NEED_GB = 3.3;
// Site usage this far above the model's own bytes means leftovers from killed tabs (iOS
// partials that "clear cached model" cannot always reach).
export const LEFTOVER_WARN_BYTES = 2 * 2 ** 30;

// --- Documented, not enforced ---------------------------------------------------------------
// A page has one GPU budget shared by every device it creates: ~4.9 GB measured on Chrome with a
// 24 GB card (`bench/budget.html`). It is why the 3.8 GB transformer and the 1.6 GB text encoder
// take turns on desktop (pipeline.js) and why the VAE decoders run on ORT's wasm EP there.
export const PAGE_GPU_BUDGET_GB = 4.9;
// iOS WebContent process cap: the tab is killed at this footprint (syslog "exceeded memory
// limit"); everything in pipeline-mobile.js tagged `oneThing` exists because of it.
export const IOS_TAB_CAP_GB = 2;
