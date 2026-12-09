// Latent <-> token <-> pixel plumbing shared by both pipelines: the packed-token layout Klein's
// transformer works in, the tiled VAE decode, and the blend of the tiles into one image.

/** Transformer tokens [S,128] -> bn-denormalised latent [32, 2·hTok, 2·wTok] (unpatchify). */
export function unpatchify(x, hTok, wTok, { mean, std }) {
  const h = hTok,
    w = wTok,
    S = h * w,
    z = new Float32Array(32 * 2 * h * 2 * w);
  for (let s = 0; s < S; s++) {
    const i = Math.floor(s / w),
      j = s % w;
    for (let c = 0; c < 128; c++) {
      const c32 = Math.floor(c / 4),
        ph = (c % 4) >> 1,
        pw = c % 2;
      z[(c32 * 2 * h + (2 * i + ph)) * 2 * w + (2 * j + pw)] =
        x[s * 128 + c] * std[c] + mean[c];
    }
  }
  return z;
}

/** VAE encoder output [1,32,res/8,res/8] -> [R,128] bn-normalised packed tokens (a square
 *  reference image of `res` px). */
export function packLatent(z, res, { mean, std }) {
  const hw = res / 8,
    h = hw / 2,
    w = hw / 2,
    R = h * w,
    out = new Float32Array(R * 128);
  for (let i = 0; i < h; i++)
    for (let j = 0; j < w; j++)
      for (let c = 0; c < 128; c++) {
        const c32 = Math.floor(c / 4),
          ph = (c % 4) >> 1,
          pw = c % 2;
        out[(i * w + j) * 128 + c] =
          (z[(c32 * hw + 2 * i + ph) * hw + 2 * j + pw] - mean[c]) / std[c];
      }
  return out;
}

// The exported decoders are fixed-shape squares (r128/r256/r320 = 16/32/40 latents; a
// monolithic 512² overflows ORT-web's 32-bit shape math). Any W×H is decoded as a grid of square
// tiles of the largest decoder that fits the shorter side, overlapping by ≥ 8 latents (64 px) so
// every seam has receptive-field context, and blended with linear ramps across each overlap
// (weights normalised per pixel). A square that matches a decoder is a single tile.
const OV = 8;
const positions = (L, tl) => {
  if (L === tl) return [0];
  const n = Math.max(2, Math.ceil((L - OV) / (tl - OV)));
  return Array.from({ length: n }, (_, i) =>
    Math.round((i * (L - tl)) / (n - 1)),
  );
};

/** Cut the latent into decoder-sized tiles. `decoders` lists the available square decoders in
 *  latents, largest first. Returns { tl, tp, ys, xs, tiles: [{ oy, ox, zt }] }. */
export function tilePlan(z, hTok, wTok, decoders) {
  const Lh = 2 * hTok,
    Lw = 2 * wTok;
  const tl = decoders.find((v) => v <= Math.min(Lh, Lw));
  if (!tl) throw new Error(`no VAE decoder fits a ${Lw}×${Lh}-latent image`);
  const tp = tl * 8,
    ys = positions(Lh, tl),
    xs = positions(Lw, tl),
    tiles = [];
  for (const oy of ys)
    for (const ox of xs) {
      let zt = z;
      if (ys.length > 1 || xs.length > 1) {
        zt = new Float32Array(32 * tl * tl);
        for (let c = 0; c < 32; c++)
          for (let y = 0; y < tl; y++)
            zt.set(
              z.subarray(
                (c * Lh + oy + y) * Lw + ox,
                (c * Lh + oy + y) * Lw + ox + tl,
              ),
              (c * tl + y) * tl,
            );
      }
      tiles.push({ oy, ox, zt });
    }
  return { tl, tp, ys, xs, tiles };
}

// One ramp per tile position, reused by every tile in that row or column.
function blendProfile(positions, index, latentSide, pixelSide) {
  const weights = new Float32Array(pixelSide).fill(1);
  if (index > 0) {
    const overlap = (positions[index - 1] + latentSide - positions[index]) * 8;
    for (let k = 0; k < overlap; k++)
      weights[k] = Math.min(weights[k], (k + 1) / (overlap + 1));
  }
  if (index < positions.length - 1) {
    const overlap = (positions[index] + latentSide - positions[index + 1]) * 8;
    for (let k = 0; k < overlap; k++) {
      const pixel = pixelSide - 1 - k;
      weights[pixel] = Math.min(weights[pixel], (k + 1) / (overlap + 1));
    }
  }
  return weights;
}

const pixelByte = (value) => Math.round((value * 0.5 + 0.5) * 255);

/** One whole-image decode ([3, H, W] planar floats in [-1,1], e.g. the tiny decoder's output,
 *  which takes any latent size in one pass) -> RGBA of W×H. */
export function planarToRgba(rgb, W, H) {
  const pixels = W * H,
    rgba = new Uint8ClampedArray(pixels * 4);
  for (let i = 0; i < pixels; i++) {
    rgba[4 * i] = pixelByte(rgb[i]);
    rgba[4 * i + 1] = pixelByte(rgb[pixels + i]);
    rgba[4 * i + 2] = pixelByte(rgb[2 * pixels + i]);
    rgba[4 * i + 3] = 255;
  }
  return rgba;
}

/** Decoded tiles ([1,3,tp,tp] each, in `plan.tiles` order, values in [-1,1]) -> RGBA of W×H. */
/** Blends decoded VAE tiles into the output image one tile at a time, so a decoded tile can be
 *  released as soon as it is added instead of every tile waiting in memory for the last one.
 *  `add(index, rgb)` takes the planar [3, tp, tp] float output of tile `plan.tiles[index]`;
 *  `finish()` returns the RGBA image. */
export function createTileBlender(plan, W, H) {
  const { tl, tp, ys, xs } = plan;
  const pixels = W * H;
  const rgba = new Uint8ClampedArray(pixels * 4);
  const added = new Set();
  const expect = (index) => {
    if (!(index >= 0 && index < plan.tiles.length))
      throw new Error(`tile ${index}: the plan has ${plan.tiles.length} tiles`);
    if (added.has(index)) throw new Error(`tile ${index} added twice`);
    added.add(index);
  };
  const done = () => {
    if (added.size !== plan.tiles.length)
      throw new Error(
        `${added.size} of ${plan.tiles.length} tiles decoded before finish()`,
      );
    return rgba;
  };

  // A decoder-sized square needs no blending or full-image accumulation buffers.
  if (ys.length === 1 && xs.length === 1 && W === tp && H === tp)
    return {
      add(index, rgb) {
        expect(index);
        for (let i = 0; i < pixels; i++) {
          rgba[4 * i] = pixelByte(rgb[i]);
          rgba[4 * i + 1] = pixelByte(rgb[pixels + i]);
          rgba[4 * i + 2] = pixelByte(rgb[2 * pixels + i]);
          rgba[4 * i + 3] = 255;
        }
      },
      finish: done,
    };

  const rowWeights = ys.map((_, i) => blendProfile(ys, i, tl, tp));
  const columnWeights = xs.map((_, i) => blendProfile(xs, i, tl, tp));
  const rgb = new Float32Array(3 * pixels);
  const weightSum = new Float32Array(pixels);
  const tilePixels = tp * tp;
  return {
    add(index, tile) {
      expect(index);
      const row = Math.floor(index / xs.length);
      const column = index % xs.length;
      const yWeights = rowWeights[row];
      const xWeights = columnWeights[column];
      const originY = ys[row] * 8;
      const originX = xs[column] * 8;
      for (let y = 0; y < tp; y++) {
        const outputRow = (originY + y) * W + originX;
        const tileRow = y * tp;
        for (let x = 0; x < tp; x++) {
          const weight = yWeights[y] * xWeights[x];
          const outputPixel = outputRow + x;
          const tilePixel = tileRow + x;
          weightSum[outputPixel] += weight;
          rgb[outputPixel] += weight * tile[tilePixel];
          rgb[pixels + outputPixel] += weight * tile[tilePixels + tilePixel];
          rgb[2 * pixels + outputPixel] +=
            weight * tile[2 * tilePixels + tilePixel];
        }
      }
    },
    finish() {
      done();
      for (let i = 0; i < pixels; i++) {
        const weight = weightSum[i] || 1;
        rgba[4 * i] = pixelByte(rgb[i] / weight);
        rgba[4 * i + 1] = pixelByte(rgb[pixels + i] / weight);
        rgba[4 * i + 2] = pixelByte(rgb[2 * pixels + i] / weight);
        rgba[4 * i + 3] = 255;
      }
      return rgba;
    },
  };
}

/** All tiles at once (tests, callers that already hold every output). */
export function blendTiles(outs, plan, W, H) {
  const blender = createTileBlender(plan, W, H);
  outs.forEach((rgb, i) => blender.add(i, rgb));
  return blender.finish();
}

/** Check one output size against the engine's limits. */
export function assertSize(
  W,
  H,
  { sideStep, minSide, maxSide, maxArea = Infinity, label = "" },
) {
  for (const v of [W, H])
    if (!Number.isInteger(v) || v % sideStep || v < minSide || v > maxSide)
      throw new Error(
        `${label}size ${W}×${H}: each side must be a multiple of ${sideStep} between ${minSide} and ${maxSide}`,
      );
  if (W * H > maxArea)
    throw new Error(
      `${label}${W}×${H} is over this device's area budget (${Math.round(Math.sqrt(maxArea))}² px)`,
    );
}
