// Streaming recorder: block matmul weights are NOT resident. They are copied into a small ring
// of GPU slot buffers one matmul at a time, straight from the OPFS cache (or HTTP Range off
// disk on localhost), while the GPU runs the previous matmul. Resident on the GPU: activations,
// the small tensors (norms, scales, embedders, modulation) and `slots` slot buffers — ≈ 0.6 GB
// instead of ~4.2 GB. The price is bandwidth: the whole model crosses the bus once per step.
//
// Hazards are handled by queue ordering alone: writeBuffer is queue-ordered, so a write into
// slot i%NS is executed only after every dispatch submitted before it — including the matmul
// that used that slot NS segments ago. The CPU prefetches the next tensor's bytes while the GPU
// computes; `syncBytes` bounds how far the CPU may run ahead (and so Dawn's staging memory).
//
// `src` is what loadWeightsMobile returns: { resident: Map, streamed: Map name → manifest entry,
// read(name) → bytes, group }.
import { createRecorder, encodeSegment, attachRunLoop } from "./rec.js";
import { STREAM_SLOTS, SYNC_BYTES } from "./limits.js";

export function createStreamRecorder(
  device,
  P,
  { ft, src, lora, slots = STREAM_SLOTS, syncBytes = SYNC_BYTES },
) {
  const e = createRecorder(device, P, { ft, weights: src.resident, lora });
  e.src = src;
  e.has = (name) => src.resident.has(name) || src.streamed.has(name);
  // --- weight slots ------------------------------------------------------------------------
  const slotBytes = Math.max(...[...src.streamed.values()].map((t) => t.bytes));
  for (let i = 0; i < slots; i++)
    e.slots.push(
      device.createBuffer({
        size: slotBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      }),
    );
  e.slotBytes = slotBytes;
  let nextSlot = 0;
  // Weight resource for a matmul: resident buffer, or a slot view (and the load that fills it).
  // Each streamed matmul opens a segment, so its upload lands right before its dispatch.
  e.weightRes = (name) => {
    const st = src.streamed.get(name);
    if (!st) return e.W(name);
    e.seg();
    const slot = nextSlot++ % slots;
    e.cur().loads.push({ name, slot, bytes: st.bytes });
    return { buffer: e.slots[slot], offset: 0, size: st.bytes };
  };
  // --- runtime -----------------------------------------------------------------------------
  // One forward = walk the segments: fill this segment's slots (bytes prefetched during the
  // previous segment), then submit its dispatches. Each segment is its own command buffer, so
  // the compositor is never locked out for more than one matmul.
  const readSeg = (s) => Promise.all(s.loads.map((l) => src.read(l.name)));
  e.stats = { readMs: 0, writeMs: 0, syncMs: 0 };
  e.forward = async ({ onSegment } = {}) => {
    let pending = e.segs.length ? readSeg(e.segs[0]) : null,
      sinceSync = 0;
    for (let i = 0; i < e.segs.length; i++) {
      const s = e.segs[i];
      let t0 = performance.now();
      const datas = await pending;
      e.stats.readMs += performance.now() - t0;
      pending = i + 1 < e.segs.length ? readSeg(e.segs[i + 1]) : null; // prefetch while the GPU works
      t0 = performance.now();
      s.loads.forEach((l, k) => {
        device.queue.writeBuffer(e.slots[l.slot], 0, datas[k]);
        sinceSync += l.bytes;
        // writeBuffer copied the bytes. Free the 81 MB chunk now: ~21 of them per step, and on
        // iOS Safari dead ArrayBuffers still count toward the footprint that gets the tab killed.
        try {
          (datas[k].buffer ?? datas[k]).transfer?.(0);
        } catch {}
      });
      e.stats.writeMs += performance.now() - t0;
      const enc = device.createCommandEncoder();
      encodeSegment(enc, s);
      device.queue.submit([enc.finish()]);
      onSegment?.(i + 1, e.segs.length);
      if (sinceSync >= syncBytes) {
        sinceSync = 0;
        t0 = performance.now();
        await device.queue.onSubmittedWorkDone();
        e.stats.syncMs += performance.now() - t0;
      }
    }
  };
  e.run = async () => {
    await e.forward();
    await device.queue.onSubmittedWorkDone();
  };
  e.finish = () => {
    e.end();
    e.streamedBytes = e.segs.reduce(
      (a, s) => a + s.loads.reduce((b, l) => b + l.bytes, 0),
      0,
    );
  };
  return e;
}

export { attachRunLoop };
