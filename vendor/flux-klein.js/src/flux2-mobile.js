// Flux2 Klein 4B — streaming ("mobile") engine: the same forward as engine/flux2.js
// (models/flux2.js) recorded on the streaming recorder (rec-stream.js), which pulls each block
// matmul's weights from the cache through a ring of slot buffers instead of keeping them on the
// GPU. This file keeps the public signatures index-mobile.html / pipeline-mobile.js / the Space
// use: createEngineMobile, loadWeightsMobile, ropeTables, f16Values, quantizeRows*.
//
// Modulation / timestep / norm_out weights are stored f16 in the manifest and were matmul'd in f32
// on desktop. Here they are quantized to int8 + per-row f32 scale at load (per-row absmax, the
// converter's scheme), so every matmul uses the one int8 kernel and the f16 copy is not needed.
import { compilePipelines, attachRunLoop } from "./rec.js";
import { createStreamRecorder } from "./rec-stream.js";
import { build, blockCounts } from "./models/flux2.js";
import { STREAM_SLOTS, SYNC_BYTES, STAGING_DRAIN_STREAM } from "./limits.js";
import { f16Values } from "./f16.js";
export { ropeTables } from "./models/flux2.js";
export { f16Values };

export async function createEngineMobile(
  device,
  src,
  {
    S,
    T,
    R = 0,
    nD,
    nS,
    withHead = true,
    ft = "f16",
    slots = STREAM_SLOTS,
    syncBytes = SYNC_BYTES,
    lora = null,
    tile,
    attention,
    attentionLanes,
    subgroups,
  },
) {
  const P = await compilePipelines(device, {
    ft,
    group: src.group,
    tile,
    attention,
    lanes: attentionLanes,
    mobile: true,
    subgroups,
  });
  // a LoRA set loaded with loadWeightsMobile(..., { stream: false }) keeps its tensors in `resident`
  const L = lora ? { get: (n) => lora.resident.get(n), rank: lora.rank } : null;
  const e = createStreamRecorder(device, P, {
    ft,
    src,
    lora: L,
    slots,
    syncBytes,
  });
  Object.assign(e, { S, T, R, St: S + T + R });
  const m = build(e, {
    S,
    T,
    R,
    nD: nD ?? src.nDouble,
    nS: nS ?? src.nSingle,
    withHead,
    lora: L,
  });
  e.finish();
  e.setInputs = m.setInputs;
  attachRunLoop(e, m);
  return e;
}

// Per-row absmax int8 quantization of an [N, K] f32 matrix (the converter's scheme).
export function quantizeRows(
  w,
  N,
  K,
  q = new Int8Array(N * K),
  s = new Float32Array(N),
  r0 = 0,
) {
  for (let r = 0; r < N; r++) {
    let m = 0;
    for (let k = 0; k < K; k++) m = Math.max(m, Math.abs(w[r * K + k]));
    const sc = m / 127 || 1;
    s[r0 + r] = sc;
    for (let k = 0; k < K; k++)
      q[(r0 + r) * K + k] = Math.round(w[r * K + k] / sc);
  }
  return { q, s };
}
// Same result, but from the raw f16 bytes 256 rows at a time: a 108 MB modulation matrix used
// to become a 216 MB Float32Array first — on a phone that transient (×2 matrices, lazy GC) is
// the difference between reaching the first denoising step or not.
export function quantizeRowsF16(raw, N, K) {
  const q = new Int8Array(N * K),
    s = new Float32Array(N),
    u = new Uint16Array(raw),
    R = 256;
  for (let r0 = 0; r0 < N; r0 += R) {
    const n = Math.min(R, N - r0);
    quantizeRows(f16Values(u.subarray(r0 * K, (r0 + n) * K)), n, K, q, s, r0);
  }
  return { q, s };
}

// Weight source: small tensors resident on the GPU; block matmul weights left in the cache and
// described by {url, off, bytes} for streaming. Modulation-family f16 matrices are quantized.
export async function loadWeightsMobile(
  device,
  baseUrl,
  {
    cachedFetch,
    cachedRange,
    onProgress,
    onUpload,
    ft = "f16",
    quantMod = true,
    stream = true,
  } = {},
) {
  const get = cachedFetch ?? (async (u) => (await fetch(u)).arrayBuffer());
  const man = JSON.parse(
    new TextDecoder().decode(await get(`${baseUrl}/manifest.json`)),
  );
  // Every shard's true length is implied by its manifest entries. Check the cached copy
  // against it: a truncated download (proxy dropped mid-stream) or a stale shard from an
  // older manifest would otherwise be read as garbage and come out as noise, forever.
  const shardBytes = new Array(man.shards).fill(0);
  for (const t of man.entries)
    shardBytes[t.shard] = Math.max(shardBytes[t.shard], t.off + t.bytes);
  const ranged = [];
  for (let i = 0; i < man.shards; i++) {
    const url = `${baseUrl}/w${i}.bin`,
      size = shardBytes[i];
    const probe = () => (cachedRange ? cachedRange(url, 0, 4, { size }) : null);
    let ok = await probe();
    if (!ok) {
      let buf = await get(url, {
        onProgress: (l, t, cached) => onProgress?.(i, man.shards, l, t, cached),
        noData: true,
      });
      ok = await probe();
      if (!ok) {
        // no range-capable cache: whole shard stays in RAM
        // Only legitimate when the caller brought no range reader at all (Deno/Node benches).
        // With one, this means the OPFS cache failed — on a phone 2.3 GB resident is a silent
        // tab kill, so fail loudly instead.
        if (cachedRange)
          throw new Error(
            `${url}: cached copy cannot be read back as byte ranges (no OPFS cache) — the streaming build needs one`,
          );
        buf ??= await get(url);
        if (buf.byteLength !== size)
          throw new Error(
            `${url}: got ${buf.byteLength} bytes, manifest implies ${size}`,
          );
        ranged[i] = buf;
      }
    }
    if (ok) ranged[i] = url;
    onProgress?.(i, man.shards, 1, 1, true);
  }
  const readRange = (t) => {
    const s = ranged[t.shard];
    return typeof s === "string"
      ? cachedRange(s, t.off, t.bytes)
      : Promise.resolve(s.slice(t.off, t.off + t.bytes));
  };
  const src = {
    resident: new Map(),
    streamed: new Map(),
    entries: new Map(),
    ...blockCounts(man.entries.map((t) => t.name)),
    group: man.group ?? 0,
    format: man.format,
    rank: man.rank ?? 0,
  };
  const upload = (name, data) => {
    const buf = device.createBuffer({
      size: Math.ceil(data.byteLength / 16) * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buf, 0, data);
    src.resident.set(name, buf);
  };
  const isBlock = (n) => /^(single_)?transformer_blocks\.\d+\./.test(n);
  // stream: false keeps everything resident (small LoRA sets whose names are block names too)
  // manifest entries may say so explicitly (WEIGHTS.md §5); the shipped sets predate the flag
  const streams = (t) =>
    stream &&
    (t.stream ?? ((t.kind === "i8" || t.kind === "i4") && isBlock(t.name)));
  let pending = 0,
    done = 0;
  const residentTotal = man.entries.reduce(
    (a, t) => a + (streams(t) ? 0 : t.bytes),
    0,
  );
  onUpload?.(0, residentTotal); // (bytes uploaded, bytes to upload)
  for (const t of man.entries) {
    src.entries.set(t.name, t);
    if (streams(t)) {
      src.streamed.set(t.name, t);
      continue;
    }
    const raw = await readRange(t);
    if (t.kind === "i8" || t.kind === "f32" || t.kind === "g4")
      upload(t.name, new Uint8Array(raw));
    else if (quantMod && t.shape.length === 2 && t.name.endsWith(".weight")) {
      const [N, K] = t.shape,
        { q, s } = quantizeRowsF16(raw, N, K);
      const base = t.name.slice(0, -".weight".length);
      upload(base + ".q", q);
      upload(base + ".s", s);
    } else if (ft === "f16") upload(t.name, new Uint8Array(raw));
    else upload(t.name, f16Values(raw));
    // writeBuffer copied the bytes: release the JS copy now, not at the GC's leisure
    try {
      raw.transfer?.(0);
    } catch {}
    pending += t.bytes;
    done += t.bytes;
    if (pending > STAGING_DRAIN_STREAM) {
      // limits.js: drain staging, let the page paint
      pending = 0;
      await device.queue.onSubmittedWorkDone();
      await new Promise((r) => setTimeout(r));
      onUpload?.(done, residentTotal);
    }
  }
  src.read = (name) => readRange(src.entries.get(name));
  src.residentBytes = [...src.resident.values()].reduce(
    (a, b) => a + b.size,
    0,
  );
  src.streamedBytes = [...src.streamed.values()].reduce(
    (a, t) => a + t.bytes,
    0,
  );
  return src;
}
