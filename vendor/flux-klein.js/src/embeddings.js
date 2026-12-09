import { f16Values } from "./f16.js";

// Read each token row once per prompt, including repeated padding. Copy from the output for
// duplicates, so no separate row cache survives the call or needs model-identity invalidation.
export async function gatherEmbeddings(ids, dim, readRow) {
  const out = new Float32Array(ids.length * dim);
  const seen = new Map();
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    const previous = seen.get(id);
    if (previous !== undefined) {
      out.copyWithin(i * dim, previous * dim, (previous + 1) * dim);
      continue;
    }
    const raw = await readRow(id);
    if (!raw || raw.byteLength !== dim * 2)
      throw new Error(`token embeddings: missing or truncated row ${id}`);
    out.set(f16Values(raw), i * dim);
    seen.set(id, i);
  }
  return out;
}
