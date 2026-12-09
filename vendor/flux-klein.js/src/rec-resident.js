// Resident recorder: every weight is a GPU buffer (weights = Map name → GPUBuffer, as
// loadWeights in flux2.js builds it), so a segment boundary only occurs at a buffer copy
// (Klein: the [ehs; hs] cat before the single blocks). Replay is a handful of submits.
import { createRecorder, encodeSegment, attachRunLoop } from "./rec.js";
import { CHUNK_DISPATCHES } from "./limits.js";

export function createResidentRecorder(device, P, { ft, weights, lora }) {
  const e = createRecorder(device, P, { ft, weights, lora });
  // Work is submitted in bounded chunks rather than one monolithic command buffer: Metal (and
  // every other backend) can only preempt at command-buffer boundaries, so a single all-steps
  // submit froze the entire browser UI on Apple Silicon for the whole denoise. At ~419 µs per
  // submit (e1) the extra dozen submits cost single-digit milliseconds; the queue stays fed,
  // so the GPU never idles between them. Chunking is a UI-latency knob, not a throughput one.
  e.forward = async ({ chunk = CHUNK_DISPATCHES } = {}) => {
    const flush = (fn) => {
      const enc = device.createCommandEncoder();
      fn(enc);
      device.queue.submit([enc.finish()]);
    };
    for (const s of e.segs) {
      if (s.copies.length)
        flush((enc) => encodeSegment(enc, { copies: s.copies, disp: [] }));
      for (let i = 0; i < s.disp.length; i += chunk)
        flush((enc) =>
          encodeSegment(enc, { copies: [], disp: s.disp.slice(i, i + chunk) }),
        );
    }
  };
  // One forward as a single command buffer, then wait (benches and parity taps).
  e.run = async () => {
    const enc = device.createCommandEncoder();
    for (const s of e.segs) encodeSegment(enc, s);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  };
  return e;
}

export { attachRunLoop };
