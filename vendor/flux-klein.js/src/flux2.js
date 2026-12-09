// Flux2 Klein 4B — resident WebGPU engine: the whole int8 transformer lives on the GPU.
// `createEngine` = compile the kernel vocabulary (rec.js) + resident recorder (rec-resident.js)
// + the Klein forward recorded once (models/flux2.js). This file keeps the public signatures
// index.html / pipeline.js / the Space use: createEngine, loadWeights, ropeTables.
import { compilePipelines, attachRunLoop } from "./rec.js";
import { createResidentRecorder } from "./rec-resident.js";
import { build, blockCounts } from "./models/flux2.js";
import { STAGING_DRAIN_RESIDENT } from "./limits.js";
import { f16Values } from "./f16.js";
export { ropeTables } from "./models/flux2.js";

export async function createEngine(
  device,
  weights,
  {
    S,
    T,
    R = 0,
    nD,
    nS,
    withHead = true,
    ft = "f32",
    lora = null,
    tile,
    attention,
    attentionLanes,
    subgroups,
  },
) {
  const P = await compilePipelines(device, {
    ft,
    group: weights.group ?? 0,
    tile,
    attention,
    lanes: attentionLanes,
    subgroups,
  });
  const e = createResidentRecorder(device, P, { ft, weights, lora });
  Object.assign(e, { S, T, R, St: S + T + R });
  const m = build(e, {
    S,
    T,
    R,
    nD: nD ?? weights.nDouble,
    nS: nS ?? weights.nSingle,
    withHead,
    lora,
  });
  e.setInputs = m.setInputs;
  attachRunLoop(e, m);
  return e;
}

// Weight loading: shards -> GPU buffers. i8 raw; f16 kept raw in f16 mode, else expanded to
// f32 (f16.js — Float16Array where the engine has it, a scalar fallback elsewhere).
export async function loadWeights(
  device,
  baseUrl,
  { cachedFetch, cachedRange, onProgress, ft = "f32" } = {},
) {
  const get = cachedFetch ?? (async (u) => (await fetch(u)).arrayBuffer());
  const man = JSON.parse(
    new TextDecoder().decode(await get(`${baseUrl}/manifest.json`)),
  );
  // Upload one shard at a time. With OPFS, only one tensor enters RAM; without
  // range reads, only one whole shard stays reachable instead of the entire model.
  const shards = Array.from({ length: man.shards }, () => ({
    bytes: 0,
    entries: [],
  }));
  for (const entry of man.entries) {
    const shard = shards[entry.shard];
    shard.bytes = Math.max(shard.bytes, entry.off + entry.bytes);
    shard.entries.push(entry);
  }

  async function openShard(index, size) {
    const url = `${baseUrl}/w${index}.bin`;
    const probe = () => cachedRange?.(url, 0, Math.min(4, size), { size });
    if (await probe()) return { url, buffer: null };

    const options = {
      onProgress: (loaded, total, cached) =>
        onProgress?.(index, man.shards, loaded, total, cached),
      noData: !!cachedRange,
    };
    let buffer;
    try {
      buffer = await get(url, options);
    } catch (error) {
      // The desktop engine can still run when OPFS is unavailable or full.
      // createCache signals that its cache-only request could not be satisfied.
      if (!error.quota) throw error;
      buffer = await get(url, { ...options, noData: false });
    }
    if (await probe()) return { url, buffer: null };
    buffer ??= await get(url);
    if (buffer.byteLength !== size)
      throw new Error(
        `${url}: got ${buffer.byteLength} bytes, manifest implies ${size}`,
      );
    return { url, buffer };
  }

  const weights = new Map();
  let pendingBytes = 0;
  try {
    for (let index = 0; index < shards.length; index++) {
      const shard = shards[index];
      const { url, buffer } = await openShard(index, shard.bytes);
      onProgress?.(index, man.shards, 1, 1, true);
      for (const entry of shard.entries) {
        // A view avoids copying each tensor out of the fallback shard buffer.
        const raw = buffer
          ? new Uint8Array(buffer, entry.off, entry.bytes)
          : new Uint8Array(
              (await cachedRange(url, entry.off, entry.bytes)) ?? 0,
            );
        if (raw.byteLength !== entry.bytes)
          throw new Error(
            `${entry.name}: missing or truncated weight (${raw.byteLength}/${entry.bytes} bytes)`,
          );
        const data =
          entry.kind === "i8" || entry.kind === "f32" || ft === "f16"
            ? raw
            : f16Values(
                new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2),
              );
        const gpuBuffer = device.createBuffer({
          size: Math.ceil(data.byteLength / 16) * 16,
          usage:
            GPUBufferUsage.STORAGE |
            GPUBufferUsage.COPY_DST |
            GPUBufferUsage.COPY_SRC,
        });
        // Register before writing so an upload failure also releases this buffer.
        weights.set(entry.name, gpuBuffer);
        device.queue.writeBuffer(gpuBuffer, 0, data);
        pendingBytes += data.byteLength;
        if (pendingBytes > STAGING_DRAIN_RESIDENT) {
          pendingBytes = 0;
          await device.queue.onSubmittedWorkDone();
          await new Promise((resolve) => setTimeout(resolve));
        }
      }
    }
  } catch (error) {
    for (const buffer of weights.values()) buffer.destroy();
    throw error;
  }
  Object.assign(weights, blockCounts(weights.keys()));
  weights.format = man.format ?? "int8";
  weights.rank = man.rank ?? 0;
  return weights;
}
