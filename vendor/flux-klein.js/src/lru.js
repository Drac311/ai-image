// A byte-bounded LRU map for prompt embeddings: get() marks an entry most recently used,
// set() evicts least recently used entries until the total fits `maxBytes`.
// A single value larger than the bound is kept alone (the current prompt must always fit).

/** @param {{ maxBytes: number, sizeOf?: (v: any) => number }} opts */
export function createLru({ maxBytes, sizeOf = (v) => v.byteLength ?? 0 }) {
  if (!(maxBytes > 0)) throw new Error(`createLru: maxBytes must be > 0`);
  const map = new Map(); // insertion order = recency (oldest first)
  let bytes = 0;
  const lru = {
    maxBytes,
    get size() {
      return map.size;
    },
    get bytes() {
      return bytes;
    },
    has: (k) => map.has(k),
    get(k) {
      if (!map.has(k)) return undefined;
      const v = map.get(k);
      map.delete(k);
      map.set(k, v); // move to the newest end
      return v;
    },
    set(k, v) {
      lru.delete(k);
      map.set(k, v);
      bytes += sizeOf(v);
      for (const [oldest] of map) {
        if (bytes <= lru.maxBytes || oldest === k) break;
        lru.delete(oldest);
      }
      return lru;
    },
    delete(k) {
      if (!map.has(k)) return false;
      bytes -= sizeOf(map.get(k));
      map.delete(k);
      return true;
    },
    clear() {
      map.clear();
      bytes = 0;
    },
    keys: () => map.keys(),
  };
  return lru;
}
