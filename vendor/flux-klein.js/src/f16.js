// f16 <-> f32 conversion with a scalar fallback for engines without Float16Array
// (Safari < 26, Chrome < 135, older Deno). Float16Array is used when present: it is the fast path
// and the one every shipped browser build was measured on.
const HAS_F16 = typeof Float16Array !== "undefined";

const cvt = new ArrayBuffer(4),
  cu = new Uint32Array(cvt),
  cf = new Float32Array(cvt);
const f16ToF32 = (h) => {
  const s = (h & 0x8000) << 16,
    ex = (h >> 10) & 0x1f,
    m = h & 0x3ff;
  if (ex === 0) {
    if (m === 0) {
      cu[0] = s;
      return cf[0];
    }
    cf[0] = (s ? -1 : 1) * m * 2 ** -24;
    return cf[0];
  }
  if (ex === 31) {
    cu[0] = s | 0x7f800000 | (m << 13);
    return cf[0];
  }
  cu[0] = s | ((ex + 112) << 23) | (m << 13);
  return cf[0];
};
// round-to-nearest-even, the same rounding Float16Array applies
const f32ToF16 = (v) => {
  cf[0] = v;
  const x = cu[0],
    sign = (x >>> 16) & 0x8000;
  let exp = (x >>> 23) & 0xff,
    mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0); // inf / nan
  exp -= 127 - 15;
  if (exp >= 0x1f) return sign | 0x7c00; // overflow -> inf
  if (exp <= 0) {
    // subnormal or zero
    if (exp < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - exp,
      half = mant >> shift,
      rem = mant & ((1 << shift) - 1),
      mid = 1 << (shift - 1);
    return sign | (half + (rem > mid || (rem === mid && half & 1) ? 1 : 0));
  }
  const half = (exp << 10) | (mant >> 13),
    rem = mant & 0x1fff;
  return sign | (half + (rem > 0x1000 || (rem === 0x1000 && half & 1) ? 1 : 0));
};

/** f16 bytes (ArrayBuffer or Uint16Array view) -> Float32Array. */
export const f16Values = (raw) => {
  const u = raw instanceof Uint16Array ? raw : new Uint16Array(raw);
  const f = new Float32Array(u.length);
  if (HAS_F16) {
    const h = new Float16Array(u.buffer, u.byteOffset, u.length);
    for (let i = 0; i < h.length; i++) f[i] = h[i];
    return f;
  }
  for (let i = 0; i < u.length; i++) f[i] = f16ToF32(u[i]);
  return f;
};

/** Float32Array (or number[]) -> f16 bits as a Uint16Array (a Float16Array where available; both
 *  are accepted by device.queue.writeBuffer). */
export const f16From = (a) => {
  if (HAS_F16) {
    const h = new Float16Array(a.length);
    for (let i = 0; i < a.length; i++) h[i] = a[i];
    return h;
  }
  const u = new Uint16Array(a.length);
  for (let i = 0; i < a.length; i++) u[i] = f32ToF16(a[i]);
  return u;
};

export { HAS_F16, f16ToF32, f32ToF16 };
