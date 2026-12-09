// Input validation for generate(), run before any expensive work (text encoder, reference
// encoder, weight loads). Both pipelines and createFluxKlein call this at their entry point.
import { assertSize } from "./latent.js";

const TOKEN_DIM = 128;

/** `steps`: a positive integer; `allowed` restricts it (the mobile build: 4 or 2). */
export function assertSteps(steps, { allowed = null, label = "" } = {}) {
  if (!Number.isInteger(steps) || steps < 1)
    throw new Error(`${label}steps must be a positive integer, not ${steps}`);
  if (allowed && !allowed.includes(steps))
    throw new Error(
      `${label}steps must be one of ${allowed.join(", ")}, not ${steps}`,
    );
}

/** Reference tokens: a Float32Array of R×128 values with R a perfect square (encodeRef()
 *  always produces a square grid, and the RoPE tables assume one). */
export function assertRefTokens(refTokens, { label = "" } = {}) {
  if (refTokens == null) return 0;
  if (!(refTokens instanceof Float32Array))
    throw new Error(`${label}refTokens must be a Float32Array of [R, 128]`);
  const R = refTokens.length / TOKEN_DIM;
  if (!Number.isInteger(R) || R < 1)
    throw new Error(
      `${label}refTokens length ${refTokens.length} is not a multiple of ${TOKEN_DIM}`,
    );
  const side = Math.round(Math.sqrt(R));
  if (side * side !== R)
    throw new Error(
      `${label}refTokens must form a square token grid (${R} tokens is not one)`,
    );
  return R;
}

/** Everything generate() checks before touching a model. Returns the integer size. */
export function validateGenerate(
  { width, height, steps, refTokens },
  { sizeLimits, allowedSteps = null, label = "" },
) {
  // Checked as given: `| 0` would turn 256.9 or 2^32 + 256 into an accepted 256.
  for (const v of [width, height])
    if (!Number.isInteger(v))
      throw new Error(
        `${label}size ${width}×${height}: sides must be integers`,
      );
  const W = width,
    H = height;
  assertSize(W, H, { ...sizeLimits, label });
  assertSteps(steps, { allowed: allowedSteps, label });
  assertRefTokens(refTokens, { label });
  return { W, H };
}
