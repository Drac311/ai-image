// Recorder — the part of the WebGPU engine that does not know which model it is running.
//
// A model forward (engine/models/*.js) is straight-line JS that calls `rec.mm(...)`, `rec.push(...)`
// and `rec.copy(...)` in model order. Nothing is dispatched while it runs: every call appends to
// the current *segment* `{loads, copies, disp}` of `rec.segs`, and the segments are replayed by
// the recorder's `forward()` / `run()` / `runLoop()`. Two recorders share this file:
//   rec-resident.js  every weight is a GPU buffer; one segment per copy boundary, replayed as
//                    chunked compute passes (engine/flux2.js — desktop)
//   rec-stream.js    block matmul weights live in the cache and are uploaded into a ring of slot
//                    buffers one matmul at a time; one segment per streamed matmul
//                    (engine/flux2-mobile.js — phones)
// The forward is written once; the recorders differ only in `weightRes` (where a matmul's weight
// comes from) and in how the segments are executed.
//
// Everything static is decided here, at record time: one bind group + uniform buffer per
// dispatch, so the step loop only replays (e1 measured 25 µs vs 419 µs per dispatch — batching
// is the difference between overhead-bound and compute-bound).
import {
  kernelConfig,
  kernelSources,
  attnRows,
  assertK,
  clusterWorkgroupBytes,
} from "./kernels.js";
import { f16From, f16Values } from "./f16.js";

// GPU pipelines belong to a device, not a shape or weight set. Share in-flight compilation
// too: resizing or changing LoRA only needs new buffers and bind groups. Weak keys allow an
// abandoned device to be collected; failed compilations are evicted so callers can retry.
const pipelineCache = new WeakMap();

// The kernel vocabulary, compiled once per device/configuration. `group` > 0 adds the int4
// (group-wise asymmetric) matmul the streaming int4 sets use; `tile` overrides the matmul tile
// (kernels.js defaultTile) for benchmarks; `attention` picks the fused attention variant
// (kernels.js attnSrc: 'cluster' | 'q32'), `lanes` the cluster variant's lanes per query and
// `subgroups` the subgroup-shuffle form, only where the device can run it (canUseSubgroups),
// else the portable form compiles. Left unset, all three come from attentionDefaults (`mobile`
// is the streaming engine's hint). The cluster variant stages 16 keys per tile where the
// workgroup storage allows (16 KB in f16, 24 KB in f32), else 8; portable q32 stages 16 KB in
// f16, 32 KB in f32, so a device with less takes cluster.
export async function compilePipelines(
  device,
  {
    ft = "f32",
    group = 0,
    tile,
    attention,
    lanes,
    subgroups,
    mobile = false,
  } = {},
) {
  const auto = attentionDefaults(device, { mobile });
  attention ??= auto.attention;
  lanes ??= auto.lanes;
  // the measured subgroup form only, never one the caller did not ask for
  subgroups ??=
    attention === auto.attention && lanes === auto.lanes && auto.subgroups;
  subgroups = subgroups && canUseSubgroups(device, attention);
  const storage = device.limits.maxComputeWorkgroupStorageSize;
  if (attention === "q32" && !subgroups && storage < q32WorkgroupBytes(ft))
    attention = "cluster";
  let keys =
    clusterWorkgroupBytes(ft, { keys: 16, subgroups }) <= storage ? 16 : 8;
  if (attention === "q32") lanes = keys = undefined;
  let cache = pipelineCache.get(device);
  if (!cache) {
    cache = new Map();
    pipelineCache.set(device, cache);
    device.lost?.then(() => cache.clear());
  }
  const k = kernelConfig({ ft, tile, limits: device.limits });
  const key = JSON.stringify([
    ft,
    group,
    k.tile,
    attention,
    lanes,
    keys,
    subgroups,
  ]);
  if (cache.has(key)) return cache.get(key);
  const src = kernelSources(k, { group, attention, subgroups, lanes, keys });
  // `tile` and `attnRows` travel with the pipelines they compiled, so a recorder's grid math
  // follows its own pipelines rather than any later configuration.
  const P = {
    ft,
    group,
    tile: k.tile,
    attention,
    lanes,
    keys,
    subgroups,
    attnRows: attnRows({ variant: attention, subgroups, lanes }),
  };
  const mk = (code) =>
    device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: device.createShaderModule({ code }) },
    });
  const pending = (async () => {
    // Keep the existing bounded, sequential compiler workload on memory-constrained devices.
    for (const [k, code] of Object.entries(src)) P[k] = await mk(code);
    return P;
  })();
  cache.set(key, pending);
  try {
    return await pending;
  } catch (error) {
    if (cache.get(key) === pending) cache.delete(key);
    throw error;
  }
}

// The attention form each device ran fastest in bench/attn.html (f16, 1152 / 4224 tokens):
//   M1 Pro, Chrome (subgroups): cluster 8 lanes + subgroups 12.3 / 165 ms — q32 14.8 / 191,
//     cluster 2 lanes 34.8 / 432 (Tint's Metal output for 2 and 4 lanes is slow there).
//   M1 Pro, Safari: cluster 8 lanes 13.0 / 166 ms — 4 lanes 13.5 / 180, q32 17.5 / 223.
//   iPhone, Safari: cluster 4 lanes 15.6 / 270 ms — 8 lanes 18.1 / 334, q32 20.5 / 324.
//   M1 Pro, Firefox (reports no vendor): cluster 4 lanes 20.5 / 166 ms — 8 lanes 20.5 / 176,
//     q32 20.7 / 268, 2 lanes 40.7 / 435.
//   RTX 4090, Deno/Vulkan: cluster 2 lanes 2.0 / 10.6 ms — 4 lanes 1.9 / 12.0, q32 2.2 / 12.3.
// 2 lanes is the slowest form in every Apple browser, so it is kept for NVIDIA; 4 lanes is
// the best or near it everywhere measured and is what an unrecognised adapter gets.
export function attentionDefaults(device, { mobile = false } = {}) {
  const vendor = device.adapterInfo?.vendor;
  if (vendor === "apple") {
    if (canUseSubgroups(device, "cluster"))
      return { attention: "cluster", lanes: 8, subgroups: true };
    return { attention: "cluster", lanes: mobile ? 4 : 8, subgroups: false };
  }
  return {
    attention: "cluster",
    lanes: vendor === "nvidia" && !mobile ? 2 : 4,
    subgroups: false,
  };
}

// Portable q32 stages a 32-key K tile and V tile of 32 vec4<ft> each (kernels.js attnQ32Src).
export const q32WorkgroupBytes = (ft) => 2 * 32 * 32 * (ft === "f16" ? 8 : 16);

// What the attention's subgroup forms need of the device: the `subgroups` feature and an
// adapter that reports its subgroup size range (Chrome does; one that reports none takes the
// portable form). 'cluster' shuffles within 8-lane clusters, so every subgroup must be a
// multiple of 8 wide; 'q32' makes a workgroup one 32-lane subgroup, so the width must be
// exactly 32 (NVIDIA, Apple).
export function canUseSubgroups(device, attention = "cluster") {
  if (!device.features?.has("subgroups")) return false;
  const { subgroupMinSize: lo, subgroupMaxSize: hi } = device.adapterInfo ?? {};
  if (attention === "q32") return lo === 32 && hi === 32;
  return lo >= 8 && lo % 8 === 0 && hi % 8 === 0;
}

// Shared recorder state and helpers. `weights` must provide get(name) → GPUBuffer (small,
// resident tensors) and has(name); a recorder may override `weightRes(name)` to hand a matmul a
// non-resident weight (a slot view) and record the load that fills it. `lora` is
// { get(name), rank } or null.
export function createRecorder(
  device,
  P,
  { ft = "f32", weights, lora = null } = {},
) {
  const e = { device, P, ft, weights, lora, buffers: {}, segs: [], slots: [] };
  const uniforms = [];
  e.es = ft === "f16" ? 2 : 4; // activation element size in bytes
  // --- activation buffers -----------------------------------------------------------------
  e.B = (n, bytes) =>
    (e.buffers[n] = device.createBuffer({
      size: Math.ceil(bytes / 16) * 16,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    }));
  // --- segments ----------------------------------------------------------------------------
  let cur = { loads: [], copies: [], disp: [] };
  e.cur = () => cur;
  e.seg = () => {
    if (cur.loads.length || cur.copies.length || cur.disp.length)
      e.segs.push(cur);
    cur = { loads: [], copies: [], disp: [] };
  };
  e.end = e.seg;
  // --- dispatch helpers --------------------------------------------------------------------
  const uni = (arr) => {
    const b = device.createBuffer({
      size: Math.max(32, arr.byteLength),
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(b, 0, arr);
    uniforms.push(b);
    return b;
  };
  const res = (x) => (x instanceof GPUBuffer ? { buffer: x } : x);
  e.bind = (pipe, bufs) =>
    device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: bufs.map((b, i) => ({ binding: i, resource: res(b) })),
    });
  // u32 uniform, optionally with an f32 at element 12 (bmm's scale; the struct is 64 bytes then)
  const uniOf = (u32s, f32tail) => {
    if (f32tail === undefined) return uni(new Uint32Array(u32s));
    const a = new ArrayBuffer(64);
    new Uint32Array(a).set(u32s);
    new Float32Array(a)[12] = f32tail;
    return uni(new Uint8Array(a));
  };
  // Resources may be GPUBuffers or {buffer, offset, size} views (256-byte-aligned binding offsets
  // are how column windows of a fused buffer are addressed without a copy).
  e.push = (pipe, bufs, u32s, dims, f32tail) =>
    cur.disp.push({
      pipe,
      bg: e.bind(pipe, [uniOf(u32s, f32tail), ...bufs]),
      dims,
    });
  // A buffer copy inside the plan closes the current segment: copies are encoded before the
  // segment's dispatches, so anything already recorded must run first.
  e.copy = (src, dst, dstOff, bytes) => {
    if (cur.disp.length || cur.loads.length) e.seg();
    cur.copies.push({ src, dst, dstOff, bytes });
  };
  // --- weights -----------------------------------------------------------------------------
  e.W = (name) => {
    const w = weights.get(name);
    if (!w) throw new Error("missing weight " + name);
    return w;
  };
  e.has = (name) => weights.has(name);
  e.weightRes = e.W; // resident: the buffer itself
  // --- matmuls -----------------------------------------------------------------------------
  const { wg, tm, tn } = P.tile;
  const grid = (M, N) => [Math.ceil(N / (wg * tn)), Math.ceil(M / (wg * tm))];
  // Matmul uniform (kernels.js MM): [M, K, N, aOff, cOff, acc]; acc = 1 accumulates into C.
  // Run-time LoRA: every matmul whose base has <base>.lora_A/B gets y += (x·Aᵀ)·Bᵀ as two extra
  // int8 dispatches, the second accumulating into the base output (u.acc). Rank 64 → ~100 MB
  // resident and ~4 % more flops instead of a second 3.9 GB fused weight set.
  const loraMM = (base, A, Cb, M, N, Kd, aOff, cOff) => {
    const la = lora?.get(base + ".lora_A.q");
    if (!la) return;
    e.loraMatmuls = (e.loraMatmuls || 0) + 1;
    const r = lora.rank;
    assertK(r, P.tile, `${base} LoRA rank`);
    e.push(
      P.mmi8,
      [A, la, lora.get(base + ".lora_A.s"), e.buffers.lora],
      [M, Kd, r, aOff, 0, 0],
      grid(M, r),
    );
    e.push(
      P.mmi8,
      [
        e.buffers.lora,
        lora.get(base + ".lora_B.q"),
        lora.get(base + ".lora_B.s"),
        Cb,
      ],
      [M, r, N, 0, cOff, 1],
      grid(M, N),
    );
  };
  // C[aOff.., cOff..] = A · Wᵀ by the weight's kind: int4 (`.q4` + `.g4`), int8 (`.q` + `.s`) or
  // f32/f16 (`.weight`), then the LoRA delta if one is loaded. aOff/cOff are row offsets.
  e.mm = (base, A, Cb, M, N, Kd, aOff = 0, cOff = 0) => {
    assertK(Kd, P.tile, base);
    if (e.has(base + ".q4")) {
      const q4 = e.weightRes(base + ".q4");
      e.push(
        P.mmi4,
        [A, q4, e.W(base + ".g4"), Cb],
        [M, Kd, N, aOff, cOff, 0],
        grid(M, N),
      );
    } else if (e.has(base + ".q")) {
      const q = e.weightRes(base + ".q");
      e.push(
        P.mmi8,
        [A, q, e.W(base + ".s"), Cb],
        [M, Kd, N, aOff, cOff, 0],
        grid(M, N),
      );
    } else
      e.push(
        P.mmf32,
        [A, e.W(base + ".weight"), Cb],
        [M, Kd, N, aOff, cOff, 0],
        grid(M, N),
      );
    loraMM(base, A, Cb, M, N, Kd, aOff, cOff);
  };
  // --- host <-> device -----------------------------------------------------------------------
  e.toDev = (a) => (ft === "f16" ? f16From(a) : a);
  e.fromDev = (buf) => (ft === "f16" ? f16Values(buf) : new Float32Array(buf));
  e.readRaw = async (name, bytes) => {
    const srcb = e.buffers[name] ?? name;
    const rb = device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(srcb, 0, rb, 0, bytes);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const a = rb.getMappedRange().slice(0);
    rb.unmap();
    rb.destroy();
    return a;
  };
  // `bytes` is the f32 size the caller wants back; the buffer holds `ft` elements.
  e.read = async (name, bytes) =>
    e.fromDev(await e.readRaw(name, bytes * (ft === "f16" ? 0.5 : 1)));
  e.destroy = () => {
    for (const b of Object.values(e.buffers)) b.destroy?.();
    for (const b of e.slots) b.destroy?.();
    for (const b of uniforms) b.destroy?.();
    uniforms.length = 0;
  };
  return e;
}

// Encode one segment's copies and dispatches into `enc` (one compute pass).
export function encodeSegment(enc, s, disp = s.disp) {
  for (const c of s.copies)
    enc.copyBufferToBuffer(c.src, 0, c.dst, c.dstOff, c.bytes);
  if (disp.length) {
    const pass = enc.beginComputePass();
    for (const d of disp) {
      pass.setPipeline(d.pipe);
      pass.setBindGroup(0, d.bg);
      pass.dispatchWorkgroups(...d.dims);
    }
    pass.end();
  }
}

// The k-step Euler loop with no CPU round-trips: per step, write that step's timestep input,
// run the forward, then x += dt·v on the GPU. `m` is what the model's build() returned:
// { writeTs(t), x, v, n } — the state buffer name, the velocity buffer name, element count.
export function attachRunLoop(e, m) {
  const { device, P } = e;
  // `signal` (AbortSignal): checked before every step and every streamed segment; the loop
  // throws the signal's reason (an AbortError by default) and the GPU finishes what was queued.
  e.runLoop = async (
    sigmas,
    tsScale = 1000,
    { chunk, onStep, onSegment, signal } = {},
  ) => {
    const steps = sigmas.length - 1,
      scratch = [];
    try {
      for (let k = 0; k < steps; k++) {
        throwIfAborted(signal);
        // writeBuffer is queue-ordered: it lands after step k-1's submits, before step k's.
        m.writeTs(sigmas[k] * tsScale);
        await e.forward({
          chunk,
          onSegment: (i, n) => {
            throwIfAborted(signal);
            onSegment?.(k, i, n);
          },
        });
        const a = new ArrayBuffer(32);
        new Uint32Array(a)[0] = m.n;
        new Float32Array(a)[4] = sigmas[k + 1] - sigmas[k];
        const u = device.createBuffer({
          size: 32,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        scratch.push(u);
        device.queue.writeBuffer(u, 0, a);
        const bg = e.bind(P.euler, [u, e.buffers[m.v], e.buffers[m.x]]);
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(P.euler);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(m.n / 256));
        pass.end();
        device.queue.submit([enc.finish()]);
        onStep?.(k + 1, steps);
        await new Promise((r) => setTimeout(r)); // let the page paint the progress line
      }
      await device.queue.onSubmittedWorkDone();
    } finally {
      for (const b of scratch) b.destroy?.();
    }
    return e.fromDev(await e.readRaw(m.x, m.n * e.es)); // final latents, f32 for the caller
  };
}

export function throwIfAborted(signal) {
  if (!signal?.aborted) return;
  throw signal.reason instanceof Error
    ? signal.reason
    : new DOMException("generation aborted", "AbortError");
}
