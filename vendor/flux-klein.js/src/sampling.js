// Scheduler and noise, shared by both pipelines.

// Klein's empirical mu(seqLen, steps) — diffusers' compute_empirical_mu for FLUX.2.
export function computeEmpiricalMu(seqLen, steps) {
  const a1 = 8.73809524e-5,
    b1 = 1.89833333,
    a2 = 0.00016927,
    b2 = 0.45666666;
  if (seqLen > 4300) return a2 * seqLen + b2;
  const m200 = a2 * seqLen + b2,
    m10 = a1 * seqLen + b1;
  const a = (m200 - m10) / 190.0,
    b = m200 - 200.0 * a;
  return a * steps + b;
}

// linspace(1, 1/steps, steps) through the exp-shift, terminal 0 appended — reproduces
// FlowMatchEulerDiscreteScheduler.set_timesteps(sigmas=..., mu=mu). One step is the single
// sigma 1 (linspace(1, 1, 1)), not the 0/0 the general formula would give.
export function kleinSigmas(seqLen, steps) {
  if (!Number.isInteger(steps) || steps < 1)
    throw new Error(
      `kleinSigmas: steps must be a positive integer, not ${steps}`,
    );
  const mu = computeEmpiricalMu(seqLen, steps),
    emu = Math.exp(mu),
    out = [];
  for (let i = 0; i < steps; i++) {
    const s = steps === 1 ? 1 : 1 - (i * (1 - 1 / steps)) / (steps - 1);
    out.push(emu / (emu + (1 / s - 1)));
  }
  out.push(0);
  return out;
}

// Which LoRA set, if any, a step count runs on: the `<steps>step` entry of `loraDirs` when one is
// configured, else the `all` entry (a LoRA applied at every step count — what the `lora` option
// sets), else '' (the stock distilled weights). No LoRA is ever loaded unless the caller asks for
// one; `{ '2step': '' }` also means "none" for that count.
export const LORA_ALL = "all";

export function loraVariantFor(steps, loraDirs) {
  if (!loraDirs) return "";
  const v = `${steps}step`;
  if (v in loraDirs) return loraDirs[v] ? v : "";
  return loraDirs[LORA_ALL] ? LORA_ALL : "";
}

// Named LoRA sets that live in the default weights repo, for the `lora` option: 'sprint' is the
// project's SANA-Sprint few-step distillation (rank 256, int8, ~0.39 GB) — the sub-second 1–2 step
// model; it also runs at any other step count. Any other string is taken as a directory under base.
export const LORA_PRESETS = Object.freeze({
  sprint: "web_weights_lora_sprint",
});

// The per-call `lora` override of generate(): false = the stock weights for this call, true = the
// set configured for every step count (the `all` variant; throws if none was configured), unset =
// the step-count rule above.
export function loraVariantForCall(lora, steps, loraDirs) {
  if (lora === undefined) return loraVariantFor(steps, loraDirs);
  if (!lora) return "";
  if (!loraDirs?.[LORA_ALL])
    throw new Error(
      "generate: lora: true, but no LoRA was configured (set `lora` when creating the engine)",
    );
  return LORA_ALL;
}

// `lora` ('sprint' | '<dir>' | null) folded into the per-variant table as the `all` variant.
// Explicit `loraDirs` entries win over it, per step count.
export function loraDirsFrom(lora, loraDirs) {
  const dir = lora ? (LORA_PRESETS[lora] ?? lora) : "";
  return { ...(dir ? { [LORA_ALL]: dir } : {}), ...(loraDirs || {}) };
}

// Seedable N(0,1): xorshift32 + Box-Muller. The same seed gives the same latents everywhere.
export function randn(n, seed) {
  let s0 = seed >>> 0 || 1;
  const rnd = () => {
    s0 ^= s0 << 13;
    s0 ^= s0 >>> 17;
    s0 ^= s0 << 5;
    return (s0 >>> 0) / 4294967296;
  };
  const a = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u = Math.max(rnd(), 1e-12),
      v = rnd(),
      r = Math.sqrt(-2 * Math.log(u));
    a[i] = r * Math.cos(2 * Math.PI * v);
    if (i + 1 < n) a[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  return a;
}
