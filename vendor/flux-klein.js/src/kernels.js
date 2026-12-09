// WGSL kernels for the Flux2 Klein browser engine. f32 activations (the lab adapter has no
// shader-f16; a f16 build is a dtype swap). Weights: int8 [N,K] + per-row f32 scale — the
// byte-identical layout of radames/flux2-klein-4b-edge — or f32 for the AdaLN stack.
//
// Every generator is a pure function of a kernel config `k` (kernelConfig below), so two
// engines compiling for different dtypes or tiles in the same page cannot interfere.
//   k.ft    activation STORAGE type, 'f32' | 'f16'. Accumulators and reductions are f32 in
//           both modes; scales and rope tables are always f32. f16 halves activation memory
//           and bandwidth and, on hardware with native f16 ALUs (Apple Silicon), most of the
//           math cost.
//   k.sv4   the vec4 of that type; k.en16 the `enable f16;` directive when needed.
//   k.tile  the matmul tile (see defaultTile).

// Matmul tile: tm × tn outputs per thread, wg × wg threads, kt-deep k-tiles in shared memory.
// The register tile is emitted as NAMED SCALARS, never a `var acc: array<f32, N>`: Metal's
// compiler will not unroll the 8x8x16 inner loop, so a dynamically-indexed array lands in
// thread-private (device) memory and every FMA becomes a load+store — measured 15-68 GF/s on an
// M1 Pro (1% of peak) vs 0.9-1.1 TF/s for the same tile with scalar accumulators.
//   vec4:  shared tiles hold vec4 along k ([k/4][row]) and the inner loop is dot() on vec4s —
//          4x fewer shared loads; with f16 tiles 1.2-1.7 TF/s on M1 Pro (the f16 default).
//   tk:    scalar tiles stored [k][row] (contiguous inner-loop reads) — used when vec4 is off.
//   smem:  the shared-memory element type ('f32' | 'f16').
// The f16 config was measured on an M1 Pro (Deno/wgpu → Metal): 8x4 per thread beats 4x4 by
// ~10% per step at 256² and 512² (8x8 and register prefetch both spill and lose ~1.5x) —
// still to be confirmed in Chrome/Tint. The f32 config is the RTX 4090 e1c winner
// (13-15 TF/s: tile 8x8 per thread, 16x16 workgroup, kt 16). Override per engine with the
// `tile` option; the bench takes KLEIN_TILE='{"tm":4,"tn":4}'.
export function defaultTile(ft) {
  return ft === "f16"
    ? { wg: 16, tm: 8, tn: 4, kt: 32, tk: true, smem: "f16", vec4: true }
    : { wg: 16, tm: 8, tn: 8, kt: 16, tk: false, smem: "f32", vec4: false };
}

/** Everything the generators need, derived from the activation type and an optional tile
 *  override (any subset of defaultTile's keys, checked by validateTile). */
export function kernelConfig({ ft = "f32", tile, limits } = {}) {
  const f16 = ft === "f16";
  const full = validateTile({ ...defaultTile(ft), ...tile }, { ft, limits });
  return {
    ft,
    sv4: f16 ? "vec4<f16>" : "vec4f",
    en16: f16 ? "enable f16;" : "",
    tile: full,
  };
}

/** Rejects a tile the generated matmul cannot run: the shapes the kernel assumes (positive
 *  integers, kt a multiple of 4 for vec4 tiles, f16 shared memory only with f16 activations)
 *  and, when `limits` (a GPUDevice's) is given, the workgroup size and shared-memory budget.
 *  K itself is checked per matmul at record time with assertK: the k-loop reads whole tiles. */
/** The k-loop reads whole kt-deep tiles with no bounds check, so every matmul's reduction
 *  dimension — the weight's K and a LoRA's rank — must be a multiple of kt. */
export function assertK(K, tile, label = "matmul") {
  if (!Number.isInteger(K) || K < 1 || K % tile.kt)
    throw new Error(
      `${label}: K=${K} is not a positive multiple of the matmul tile's kt=${tile.kt}`,
    );
}

export function validateTile(tile, { ft = "f32", limits } = {}) {
  const bad = (why) => new Error(`matmul tile ${JSON.stringify(tile)}: ${why}`);
  for (const key of ["wg", "tm", "tn", "kt"])
    if (!Number.isInteger(tile[key]) || tile[key] < 1)
      throw bad(`${key} must be a positive integer`);
  for (const key of ["tk", "vec4"])
    if (typeof tile[key] !== "boolean") throw bad(`${key} must be a boolean`);
  if (tile.smem !== "f32" && tile.smem !== "f16")
    throw bad(`smem must be 'f32' or 'f16'`);
  if (tile.smem === "f16" && ft !== "f16")
    throw bad(`f16 shared memory needs f16 activations`);
  if (tile.kt % 4)
    throw bad(
      `kt must be a multiple of 4 (both tile loaders read 4 k values at a time)`,
    );
  if (limits) {
    const threads = tile.wg * tile.wg;
    if (
      tile.wg > limits.maxComputeWorkgroupSizeX ||
      tile.wg > limits.maxComputeWorkgroupSizeY
    )
      throw bad(`wg ${tile.wg} exceeds the device's workgroup dimension`);
    if (threads > limits.maxComputeInvocationsPerWorkgroup)
      throw bad(
        `${threads} threads exceed maxComputeInvocationsPerWorkgroup ${limits.maxComputeInvocationsPerWorkgroup}`,
      );
    const rows = tile.wg * (tile.tm + tile.tn), // A rows + B rows per k-tile
      bytes = rows * tile.kt * (tile.smem === "f16" ? 2 : 4);
    if (bytes > limits.maxComputeWorkgroupStorageSize)
      throw bad(
        `${bytes} B of shared tiles exceed maxComputeWorkgroupStorageSize ${limits.maxComputeWorkgroupStorageSize}`,
      );
  }
  return tile;
}

/** The whole kernel vocabulary as WGSL sources, keyed by pipeline name. `group` > 0 adds the
 *  int4 (group-wise asymmetric) matmul the streaming int4 sets use; `attention` and
 *  `subgroups` pick the attention variant (see attnSrc for what the device must have). */
export function kernelSources(
  k,
  { group = 0, attention = "cluster", subgroups = false, lanes, keys } = {},
) {
  const src = {
    mmi8: mmSrc(k, "i8"),
    mmf32: mmSrc(k, "f32"),
    attn: attnSrc(k, { variant: attention, subgroups, lanes, keys }),
    lnmod: lnModSrc(k),
    rms: rmsHeadSrc(k),
    rope: ropeSrc(k),
    swiglu: swigluSrc(k),
    addg: addGatedSrc(k),
    silu: siluSrc(k),
    euler: eulerSrc(k),
  };
  if (group) src.mmi4 = mmSrc(k, "i4", { group });
  return src;
}

// Cartesian product of the register tile, as strings from a template of (i, j).
const perOutput = (tm, tn, f) => {
  const out = [];
  for (let i = 0; i < tm; i++) for (let j = 0; j < tn; j++) out.push(f(i, j));
  return out;
};
const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));

// C[m,n] = sum_k A[m,k] * B[n,k] (B pre-transposed), then C *= scale[n] for int8.
// aOff/cOff (rows) let one big cat-buffer serve as source/dest slices without copies.
// u.acc != 0 adds into C instead of overwriting it (the run-time LoRA's second matmul).
//   bkind: "i8" | "f32" | "i4"
//   i4: 8 unsigned nibbles per u32 along K (weight k in bits 4*(k%8)..+4), dequantized while
//   filling the B tile with a per-(row, K-group) f16 pair G = pack2x16float(scale, min):
//   w = q*scale + min. No epilogue scale.
export function mmSrc(k, bkind, { group = 64 } = {}) {
  const { ft: sf, sv4, en16 } = k;
  const { wg, tm, tn, kt, tk, smem, vec4 } = k.tile;
  const R = wg * tm; // rows per workgroup
  const Cn = wg * tn; // columns per workgroup
  const threads = wg * wg;
  const weightDecl = {
    i8: `@group(0) @binding(2) var<storage, read> B: array<u32>;
       @group(0) @binding(3) var<storage, read> S: array<f32>;`,
    i4: `@group(0) @binding(2) var<storage, read> B: array<u32>;
       @group(0) @binding(3) var<storage, read> G: array<u32>;`,
    f32: `@group(0) @binding(2) var<storage, read> B: array<${sv4}>;`,
  }[bkind];
  // Four consecutive weights of row gc starting at column gk, dequantized into v4.
  const loadWeights = {
    i8: `let w = B[(gc*K + gk)/4u]; v4 = vec4f(unpack4xI8(w));`,
    i4: `let nib = B[(gc*K + gk)/8u] >> ((gk & 4u) * 4u);
           let gm = unpack2x16float(G[gc*(K/${group}u) + gk/${group}u]);
           v4 = vec4f(f32(nib & 15u), f32((nib >> 4u) & 15u), f32((nib >> 8u) & 15u), f32((nib >> 12u) & 15u)) * gm.x + gm.y;`,
    f32: `v4 = vec4f(B[(gc*K + gk)/4u]);`,
  }[bkind];
  const cBinding = bkind === "f32" ? 3 : 4;
  const epilogueScale = bkind === "i8" ? `S[c]` : `1.0`;
  const accDecl = perOutput(tm, tn, (i, j) => `var a${i}_${j} = 0.0;`).join(
    " ",
  );
  const storeC = perOutput(
    tm,
    tn,
    (i, j) =>
      `{ let r=row0+lid.y*${tm}u+${i}u; let c=col0+lid.x*${tn}u+${j}u; if (r<M && c<N) {` +
      ` let o = (u.cOff+r)*N + c; C[o] = ${sf}(a${i}_${j} * ${epilogueScale}) + select(${sf}(0.0), C[o], u.acc != 0u); } }`,
  ).join("\n  ");
  const head = `
${en16}
struct MM { M:u32, K:u32, N:u32, aOff:u32, cOff:u32, acc:u32, _p2:u32, _p3:u32 };
@group(0) @binding(0) var<uniform> u: MM;
@group(0) @binding(1) var<storage, read> A: array<${sv4}>;
${weightDecl}
@group(0) @binding(${cBinding}) var<storage, read_write> C: array<${sf}>;`;
  const prologue = `
  let M=u.M; let K=u.K; let N=u.N; let K4=K/4u;
  let row0 = wid.y*${R}u; let col0 = wid.x*${Cn}u;
  ${accDecl}
  let tid = lid.y*${wg}u + lid.x;`;

  if (vec4) {
    const sv = smem === "f16" ? "vec4<f16>" : "vec4f";
    const KQ = kt / 4; // vec4s along k per tile row
    const loadA = range(
      tm,
      (i) => `let af${i} = vec4f(As[q*${R}u + lid.y*${tm}u + ${i}u]);`,
    );
    const loadB = range(
      tn,
      (j) => `let bf${j} = vec4f(Bs[q*${Cn}u + lid.x*${tn}u + ${j}u]);`,
    );
    const fma = perOutput(
      tm,
      tn,
      (i, j) => `a${i}_${j} += dot(af${i}, bf${j});`,
    );
    const compute = `
    workgroupBarrier();
    for (var q=0u; q<${KQ}u; q++) {
      ${loadA.join(" ")}
      ${loadB.join(" ")}
      ${fma.join(" ")}
    }
    workgroupBarrier();`;
    const shared = `
var<workgroup> As: array<${sv}, ${R * KQ}>;
var<workgroup> Bs: array<${sv}, ${Cn * KQ}>;
@compute @workgroup_size(${wg}, ${wg})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {${prologue}`;
    // Global -> v4 for tile entry i of A (rows) or B (columns) of the k-tile starting at kb.
    const fetchA = `let r = i / ${KQ}u; let q = i % ${KQ}u; let gr = row0 + r;
      var v4 = vec4f(0.0);
      if (gr < M) { v4 = vec4f(A[(u.aOff+gr)*K4 + kb/4u + q]); }`;
    const fetchB = `let r = i / ${KQ}u; let q = i % ${KQ}u; let gc = col0 + r; let gk = kb + q*4u;
      var v4 = vec4f(0.0);
      if (gc < N) { ${loadWeights} }`;
    return `${head}${shared}
  for (var kk=0u; kk<K; kk+=${kt}u) {
    let kb = kk;
    for (var i=tid; i < ${R * KQ}u; i+=${threads}u) {
      ${fetchA}
      As[q*${R}u + r] = ${sv}(v4);
    }
    for (var i=tid; i < ${Cn * KQ}u; i+=${threads}u) {
      ${fetchB}
      Bs[q*${Cn}u + r] = ${sv}(v4);
    }${compute}
  }
  ${storeC}
}`;
  }

  // Scalar shared tiles, [k][row] when tk, else [row][k].
  const iA = (r, c) =>
    tk ? `(${c})*${R}u + (${r})` : `(${r})*${kt}u + (${c})`;
  const iB = (r, c) =>
    tk ? `(${c})*${Cn}u + (${r})` : `(${r})*${kt}u + (${c})`;
  const scatter = (T, idx) =>
    ["x", "y", "z", "w"]
      .map(
        (ch, n) => `${T}[${idx("r", n ? `c+${n}u` : "c")}]=${smem}(v4.${ch});`,
      )
      .join(" ");
  const loadA = range(
    tm,
    (i) => `let af${i} = f32(As[${iA(`lid.y*${tm}u+${i}u`, "k2")}]);`,
  );
  const loadB = range(
    tn,
    (j) => `let bf${j} = f32(Bs[${iB(`lid.x*${tn}u+${j}u`, "k2")}]);`,
  );
  const fma = perOutput(tm, tn, (i, j) => `a${i}_${j} += af${i}*bf${j};`);
  return `${head}
var<workgroup> As: array<${smem}, ${R * kt}>;
var<workgroup> Bs: array<${smem}, ${Cn * kt}>;
@compute @workgroup_size(${wg}, ${wg})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {${prologue}
  for (var kk=0u; kk<K; kk+=${kt}u) {
    for (var i=tid; i < ${(R * kt) / 4}u; i+=${threads}u) {
      let r = i / ${kt / 4}u; let c = (i % ${kt / 4}u)*4u;
      let gr = row0 + r; let gk = kk + c;
      var v4 = vec4f(0.0);
      if (gr < M) { v4 = vec4f(A[(u.aOff+gr)*K4 + gk/4u]); }
      ${scatter("As", iA)}
    }
    for (var i=tid; i < ${(Cn * kt) / 4}u; i+=${threads}u) {
      let r = i / ${kt / 4}u; let c = (i % ${kt / 4}u)*4u;
      let gc = col0 + r; let gk = kk + c;
      var v4 = vec4f(0.0);
      if (gc < N) { ${loadWeights} }
      ${scatter("Bs", iB)}
    }
    workgroupBarrier();
    for (var k2=0u; k2<${kt}u; k2++) {
      ${loadA.join(" ")}
      ${loadB.join(" ")}
      ${fma.join(" ")}
    }
    workgroupBarrier();
  }
  ${storeC}
}`;
}

// Fused attention over one head per workgroup column: online softmax, no scores buffer. Two
// generators, both descended from shaders of webgpu-kernels/com.microsoft.MultiHeadAttention
// (Hugging Face, Apache-2.0) specialised to Klein: head dim 128, no bias, no mask, no causal
// bound, and Q/K/V/O addressed the way models/flux2.js lays them out — token rows
// `qs4`/`kvs4`/`os4` vec4s wide with head h at vec4 column h·32, so the fused single-block
// projection is read in place through its binding-offset windows. Both share the uniform (seq
// and the three row strides in vec4 units as u32, scale as the f32 at element 12) and the
// bindings; attnRows gives the queries one workgroup covers, the grid is
// [ceil(seq / rows), HEADS]. Keys past `seq` score -inf (probability 0).
//   cluster (the default; from `attn-flash-prefill-cluster`): 128 lanes, `lanes` (2, 4 or 8)
//     share one query, each holding 32/lanes vec4s of q and of the running output as named
//     scalars, interleaved (lane j owns vec4s j, j+lanes, …) so a cluster's shared-memory reads
//     hit distinct banks — contiguous slices cost 3× in f32 (see mmSrc on why: no per-lane array to spill). K/V are staged `keys` (8 or 16)
//     at a time. The per-lane partial dots are combined by subgroupShuffleXor with `subgroups`
//     (needs subgroups of 8·n lanes), else through shared memory: with 2 or 4 lanes every lane
//     sums its cluster's partials itself after one barrier; with 8, lane j of each cluster sums
//     key j's partials and publishes them after a second. Dots and the softmax state are f32.
//     RTX 4090, f16, 1024² (4224 tokens): 2 lanes × 16 keys 9.9 ms, 4 × 16 13.5 ms, 8 × 8 (the
//     upstream shape) 16.8 ms, q32 12.4 ms. Fewer lanes per query = fewer shared loads per FMA
//     but more registers: 2 lanes hold 128 f32 of q/o per lane (desktop default), 4 lanes 64
//     (the phone default — mobile register files are small; not yet timed on a phone).
//   q32 (`attn-flash-q32-broadcast`): one query per lane, the whole q row (32 vec4) and o row
//     in per-lane arrays indexed by a constant-trip loop. With `subgroups` a workgroup is one
//     32-lane subgroup, each lane loads one key/value row per tile of 64 and the others take it
//     by subgroupShuffle (needs exactly 32-wide subgroups); portable, 64 lanes stage a 32-key
//     tile in workgroup memory. Dots are in `ft` (f16 on f16 activations, as upstream), summed
//     over the head in f32; the softmax state is f32. Kept as an option: its per-lane arrays
//     are what Metal's compiler may spill, and unrolling them into named registers made it
//     1.3–5× slower on the 4090 (register pressure).
export const attnSrc = (
  k,
  { variant = "cluster", subgroups = false, lanes = 2, keys = 16 } = {},
) =>
  variant === "q32"
    ? attnQ32Src(k, { subgroups })
    : attnClusterSrc(k, { subgroups, lanes, keys });
/** Queries per workgroup of the attention variant, for the dispatch grid. */
export const attnRows = ({
  variant = "cluster",
  subgroups = false,
  lanes = 2,
} = {}) => (variant === "q32" ? (subgroups ? 32 : 64) : CLUSTER_WG / lanes);
const CLUSTER_WG = 128;
/** Workgroup storage of the cluster variant: the staged K and V tiles plus, portable, the
 *  partial-dot exchange. */
export const clusterWorkgroupBytes = (
  ft,
  { keys = 16, subgroups = false } = {},
) =>
  keys * 32 * (ft === "f16" ? 8 : 16) * 2 +
  (subgroups ? 0 : keys * CLUSTER_WG * 4);

export const attnQ32Src = (
  { ft: sf, sv4, en16 },
  { subgroups = false } = {},
) => {
  const HD4 = 32,
    QS = subgroups ? 32 : 64, // queries (lanes) per workgroup
    KS = subgroups ? 64 : 32, // keys per tile
    G = KS / 4; // vec4 score groups per tile
  const comp = ["x", "y", "z", "w"];
  const g = range(G, (i) => i);
  const each = (f) =>
    g.flatMap((i) => range(4, (l) => f(i, comp[l], i * 4 + l)));
  // key/value j of the tile: this lane's staged row broadcast by shuffle, or shared memory
  const kOf = (j) =>
    subgroups
      ? `subgroupShuffle(kr${j >> 5}, ${j & 31}u)`
      : `kt[d4*${KS}u + ${j}u]`;
  const vOf = (j) =>
    subgroups
      ? `subgroupShuffle(vr${j >> 5}, ${j & 31}u)`
      : `vt[d4*${KS}u + ${j}u]`;
  const ownRows = (name, buf) =>
    subgroups
      ? `var ${name}0 = ${sv4}(0.0); var ${name}1 = ${sv4}(0.0);
      if (k0 + lane < u.seq) { ${name}0 = ${buf}[(k0 + lane)*u.kvs4 + kvh + d4]; }
      if (k0 + lane + 32u < u.seq) { ${name}1 = ${buf}[(k0 + lane + 32u)*u.kvs4 + kvh + d4]; }`
      : "";
  return `
${en16}
${subgroups ? "enable subgroups;" : ""}
struct AT { seq:u32, qs4:u32, kvs4:u32, os4:u32, _a:vec4u, _b:vec4u, scale:f32, _c:u32, _d:u32, _e:u32 };
@group(0) @binding(0) var<uniform> u: AT;
@group(0) @binding(1) var<storage, read> Q: array<${sv4}>;
@group(0) @binding(2) var<storage, read> K: array<${sv4}>;
@group(0) @binding(3) var<storage, read> V: array<${sv4}>;
@group(0) @binding(4) var<storage, read_write> O: array<${sv4}>;
const NEG_INF = -3.4028234663852886e38;
${
  subgroups
    ? ""
    : `var<workgroup> kt: array<${sv4}, ${HD4 * KS}>;   // [d4][key]
var<workgroup> vt: array<${sv4}, ${HD4 * KS}>;`
}
@compute @workgroup_size(${QS})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u${subgroups ? ", @builtin(subgroup_size) sg: u32" : ""}) {
  ${subgroups ? "if (sg != 32u) { return; }" : ""}
  let h = wid.y; let lane = lid.x;
  let qi = wid.x*${QS}u + lane;
  let valid = qi < u.seq;
  let qb = min(qi, u.seq - 1u)*u.qs4 + h*${HD4}u;
  var qt: array<${sv4}, ${HD4}>;
  var ot: array<vec4f, ${HD4}>;
  for (var d4 = 0u; d4 < ${HD4}u; d4++) {
    qt[d4] = select(${sv4}(0.0), Q[qb + d4], valid);
    ot[d4] = vec4f(0.0);
  }
  var pm = NEG_INF; var pd = 0.0;
  let kvh = h*${HD4}u;
  for (var k0 = 0u; k0 < u.seq; k0 += ${KS}u) {
    ${
      subgroups
        ? ""
        : `// stage the tile, K then V, consecutive lanes reading consecutive d4 of one key row
    for (var i = lane; i < ${2 * HD4 * KS}u; i += ${QS}u) {
      let e = i % ${HD4 * KS}u; let key = e / ${HD4}u; let d4 = e % ${HD4}u;
      let kj = k0 + key;
      let src = kj*u.kvs4 + kvh + d4;
      if (i < ${HD4 * KS}u) { kt[d4*${KS}u + key] = select(${sv4}(0.0), K[src], kj < u.seq); }
      else { vt[d4*${KS}u + key] = select(${sv4}(0.0), V[src], kj < u.seq); }
    }
    workgroupBarrier();`
    }
    ${g.map((i) => `var qk${i} = vec4f(0.0);`).join(" ")}
    for (var d4 = 0u; d4 < ${HD4}u; d4++) {
      let qo = qt[d4];
      ${ownRows("kr", "K")}
      ${each((i, c, j) => `qk${i}.${c} += f32(dot(qo, ${kOf(j)}));`).join("\n      ")}
    }
    ${g.map((i) => `qk${i} *= u.scale;`).join(" ")}
    ${each((i, c, j) => `if (k0 + ${j}u >= u.seq) { qk${i}.${c} = NEG_INF; }`).join(" ")}
    var lm = NEG_INF;
    ${g.map((i) => `lm = max(lm, max(max(qk${i}.x, qk${i}.y), max(qk${i}.z, qk${i}.w)));`).join(" ")}
    let nm = max(pm, lm);
    ${g.map((i) => `qk${i} = select(vec4f(0.0), exp(qk${i} - vec4f(nm)), qk${i} != vec4f(NEG_INF));`).join("\n    ")}
    var ts = 0.0;
    ${g.map((i) => `ts += qk${i}.x + qk${i}.y + qk${i}.z + qk${i}.w;`).join(" ")}
    let dl = pd * exp(pm - nm);
    let dn = max(dl + ts, 1e-7);
    let ratio = dl / dn;
    ${g.map((i) => `qk${i} /= dn;`).join(" ")}
    pm = nm; pd = dn;
    for (var d4 = 0u; d4 < ${HD4}u; d4++) {
      ${ownRows("vr", "V")}
      var acc = vec4f(0.0);
      ${each((i, c, j) => `acc += vec4f(${vOf(j)}) * qk${i}.${c};`).join("\n      ")}
      ot[d4] = ot[d4]*ratio + acc;
    }
    ${subgroups ? "" : "workgroupBarrier();"}
  }
  if (valid) {
    let ob = qi*u.os4 + h*${HD4}u;
    for (var d4 = 0u; d4 < ${HD4}u; d4++) { O[ob + d4] = ${sv4}(ot[d4]); }
  }
}`;
};

export const attnClusterSrc = (
  { ft: sf, sv4, en16 },
  { subgroups = false, lanes = 2, keys = 16 } = {},
) => {
  if (![2, 4, 8].includes(lanes))
    throw new Error(`attention lanes must be 2, 4 or 8, not ${lanes}`);
  if (keys % lanes || keys < 8)
    throw new Error(
      `attention keys must be a multiple of lanes, >= 8, not ${keys}`,
    );
  const LPQ = lanes,
    TK = keys,
    HD4 = 32,
    SLICE = HD4 / LPQ,
    WG = CLUSTER_WG,
    TQ = WG / LPQ;
  const k = range(TK, (i) => i);
  const c = range(SLICE, (i) => i);
  // balanced a (op) b trees keep the dependency chains short
  const tree = (xs, op) => {
    while (xs.length > 1) {
      const n = [];
      for (let i = 0; i < xs.length; i += 2)
        n.push(i + 1 < xs.length ? op(xs[i], xs[i + 1]) : xs[i]);
      xs = n;
    }
    return xs[0];
  };
  const sum = (xs) => tree(xs, (a, b) => `(${a} + ${b})`);
  const q = c.map((i) => `let q${i} = vec4f(Q[qb + ${i * LPQ}u]);`);
  const o = c.map((i) => `var o${i} = vec4f(0.0);`);
  // partial dot of this lane's slice with tile key kk
  const partial = (kk) =>
    sum(
      c.map((i) => `dot(q${i}, vec4f(kt[${kk * HD4}u + lane + ${i * LPQ}u]))`),
    );
  const xors = range(Math.log2(LPQ), (i) => 1 << i);
  const score = k.map((kk) =>
    subgroups
      ? `var s${kk} = ${partial(kk)}; ${xors.map((x) => `s${kk} += subgroupShuffleXor(s${kk}, ${x}u);`).join(" ")}`
      : `red[${kk * WG}u + tid] = ${partial(kk)};`,
  );
  // Portable reduction. 2 or 4 lanes: after one barrier every lane sums its cluster's partials.
  // 8 lanes: lane j of each cluster sums keys j, j+8, … and publishes them at the cluster base;
  // after a second barrier every lane reads them.
  const own = (kk) => sum(range(LPQ, (x) => `red[${kk * WG}u + cb + ${x}u]`));
  const reduce = subgroups
    ? ""
    : LPQ <= 4
      ? `workgroupBarrier();
    ${k.map((kk) => `let s${kk} = ${own(kk)};`).join(" ")}`
      : `workgroupBarrier();
    ${range(
      TK / LPQ,
      (r) => `{ let base = (lane + ${r * LPQ}u)*${WG}u + cb;
      red[base] = ${sum(range(LPQ, (x) => `red[base + ${x}u]`))}; }`,
    ).join("\n    ")}
    workgroupBarrier();
    ${k.map((kk) => `let s${kk} = red[${kk * WG}u + cb];`).join(" ")}`;
  const masked = k.map(
    (kk) =>
      `let t${kk} = select(NEG_INF, s${kk}*u.scale, k0 + ${kk}u < u.seq);`,
  );
  const tmax = tree(
    k.map((kk) => `t${kk}`),
    (a, b) => `max(${a}, ${b})`,
  );
  const prob = k.map(
    (kk) =>
      `let p${kk} = select(0.0, exp(t${kk} - nm), t${kk} != NEG_INF); psum += p${kk};`,
  );
  const accum = c.map(
    (i) =>
      `o${i} = o${i}*corr${k.map((kk) => ` + p${kk}*vec4f(vt[${kk * HD4}u + lane + ${i * LPQ}u])`).join("")};`,
  );
  const store = c.map((i) => `O[ob + ${i * LPQ}u] = ${sv4}(o${i}*inv);`);
  return `
${en16}
${subgroups ? "enable subgroups;" : ""}
struct AT { seq:u32, qs4:u32, kvs4:u32, os4:u32, _a:vec4u, _b:vec4u, scale:f32, _c:u32, _d:u32, _e:u32 };
@group(0) @binding(0) var<uniform> u: AT;
@group(0) @binding(1) var<storage, read> Q: array<${sv4}>;
@group(0) @binding(2) var<storage, read> K: array<${sv4}>;
@group(0) @binding(3) var<storage, read> V: array<${sv4}>;
@group(0) @binding(4) var<storage, read_write> O: array<${sv4}>;
const NEG_INF = -3.4028234663852886e38;
var<workgroup> kt: array<${sv4}, ${TK * HD4}>;   // [key][d4]
var<workgroup> vt: array<${sv4}, ${TK * HD4}>;
${subgroups ? "" : `var<workgroup> red: array<f32, ${TK * WG}>;  // [key][thread] partial dots`}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u${subgroups ? ", @builtin(subgroup_size) sg: u32" : ""}) {
  let h = wid.y; let tid = lid.x;
  ${subgroups ? `if (sg < ${LPQ}u || sg % ${LPQ}u != 0u) { return; }` : ""}
  let lane = tid % ${LPQ}u; let cb = tid - lane;
  let qIdx = wid.x*${TQ}u + tid/${LPQ}u;
  let qb = min(qIdx, u.seq - 1u)*u.qs4 + h*${HD4}u + lane;
  ${q.join(" ")}
  ${o.join(" ")}
  var m = NEG_INF; var l = 0.0;
  let kvh = h*${HD4}u;
  for (var k0 = 0u; k0 < u.seq; k0 += ${TK}u) {
    workgroupBarrier();
    for (var i = tid; i < ${TK * HD4}u; i += ${WG}u) {
      let kj = k0 + i/${HD4}u;
      if (kj < u.seq) { let b4 = kj*u.kvs4 + kvh + i%${HD4}u; kt[i] = K[b4]; vt[i] = V[b4]; }
      else { kt[i] = ${sv4}(0.0); vt[i] = ${sv4}(0.0); }
    }
    workgroupBarrier();
    ${score.join("\n    ")}
    ${reduce}
    ${masked.join(" ")}
    let nm = max(m, ${tmax});
    let corr = select(exp(m - nm), 0.0, m == NEG_INF);
    var psum = 0.0;
    ${prob.join(" ")}
    l = l*corr + psum; m = nm;
    ${accum.join("\n    ")}
  }
  if (qIdx < u.seq) {
    let inv = 1.0/l;
    let ob = qIdx*u.os4 + h*${HD4}u + lane;
    ${store.join(" ")}
  }
}`;
};

// Materialised attention, kept as the reference bench/hf_kernels_deno.mjs checks attnSrc
// against; not compiled by kernelSources. Strided batched matmul: C[z,m,n] = scale * sum_k
// A[z-strided] * B[z-strided]. Covers q@k^T and probs@v purely by stride choice — no transpose
// kernels, no copies. 4x4 register tile as named scalars (see mmSrc: an acc array spills on
// Metal — this kernel measured 20 ms/dispatch on M1 Pro before, ~45 GF/s).
export const bmmSrc = ({ ft: sf, en16 }) => {
  const acc = perOutput(4, 4, (i, j) => `var a${i}_${j} = 0.0;`);
  const fma = perOutput(4, 4, (i, j) => `a${i}_${j} += af${i}*bf${j};`);
  const store = perOutput(
    4,
    4,
    (i, j) =>
      `{ let r=row0+lid.y*4u+${i}u; let c=col0+lid.x*4u+${j}u; if (r<u.M && c<u.N) { C[z*u.cB + r*u.cM + c] = ${sf}(a${i}_${j}*u.scale); } }`,
  );
  const loadA = range(4, (i) => `let af${i} = As[k2*64u + lid.y*4u + ${i}u];`);
  const loadB = range(4, (j) => `let bf${j} = Bs[k2*64u + lid.x*4u + ${j}u];`);
  return `
${en16}
struct BMM { M:u32, N:u32, K:u32, Z:u32,
  aB:u32, aM:u32, aK:u32, bB:u32, bN:u32, bK:u32, cB:u32, cM:u32, scale:f32, _p:u32, _p2:u32, _p3:u32 };
@group(0) @binding(0) var<uniform> u: BMM;
@group(0) @binding(1) var<storage, read> A: array<${sf}>;
@group(0) @binding(2) var<storage, read> B: array<${sf}>;
@group(0) @binding(3) var<storage, read_write> C: array<${sf}>;
var<workgroup> As: array<f32, ${16 * 4 * 16}>;   // [k][row]
var<workgroup> Bs: array<f32, ${16 * 4 * 16}>;   // [k][col]
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let z = wid.z;
  let row0 = wid.y*64u; let col0 = wid.x*64u;
  ${acc.join(" ")}
  let tid = lid.y*16u + lid.x;
  for (var kk=0u; kk<u.K; kk+=16u) {
    for (var i=tid; i<1024u; i+=256u) {
      let r = i/16u; let c = i%16u;
      let gr = row0+r; let gk = kk+c;
      As[c*64u+r] = select(0.0, f32(A[z*u.aB + gr*u.aM + gk*u.aK]), gr<u.M && gk<u.K);
      let gc = col0+r;
      Bs[c*64u+r] = select(0.0, f32(B[z*u.bB + gc*u.bN + gk*u.bK]), gc<u.N && gk<u.K);
    }
    workgroupBarrier();
    for (var k2=0u; k2<16u; k2++) {
      ${loadA.join(" ")}
      ${loadB.join(" ")}
      ${fma.join(" ")}
    }
    workgroupBarrier();
  }
  ${store.join("\n  ")}
}`;
};

// Row softmax in place over N columns; one workgroup per row. The grid is 2-D (x = gx rows per
// batch, y = batches) because rows = HEADS·St passes the 65535 workgroups-per-dimension cap
// above ~816² px on a 1-D grid.
export const softmaxSrc = ({ ft: sf, en16 }) => `
${en16}
struct SM { rows:u32, N:u32, gx:u32, _p2:u32 };
@group(0) @binding(0) var<uniform> u: SM;
@group(0) @binding(1) var<storage, read_write> X: array<${sf}>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let row = wid.y*u.gx + wid.x; if (row >= u.rows) { return; }
  let base = row*u.N; let t = lid.x;
  var m = -3.0e38;
  for (var i=t; i<u.N; i+=256u) { m = max(m, f32(X[base+i])); }
  red[t] = m; workgroupBarrier();
  for (var s=128u; s>0u; s>>=1u) { if (t<s) { red[t]=max(red[t],red[t+s]); } workgroupBarrier(); }
  let mx = red[0]; workgroupBarrier();
  var sum = 0.0;
  for (var i=t; i<u.N; i+=256u) { let e = exp(f32(X[base+i])-mx); X[base+i]=${sf}(e); sum+=e; }
  red[t]=sum; workgroupBarrier();
  for (var s=128u; s>0u; s>>=1u) { if (t<s) { red[t]+=red[t+s]; } workgroupBarrier(); }
  let inv = 1.0/red[0];
  for (var i=t; i<u.N; i+=256u) { X[base+i]=${sf}(f32(X[base+i])*inv); }
}`;

// LayerNorm (no affine, eps 1e-6) + AdaLN modulate: y = (1+scale)*norm(x) + shift.
// scale/shift are 3072-vectors read from the mod buffer at given offsets. One wg per token.
export const lnModSrc = ({ ft: sf, en16 }) => `
${en16}
struct LN { rows:u32, D:u32, srcOff:u32, dstOff:u32, shiftOff:u32, scaleOff:u32, _p:u32, _p2:u32 };
@group(0) @binding(0) var<uniform> u: LN;
@group(0) @binding(1) var<storage, read> X: array<${sf}>;
@group(0) @binding(2) var<storage, read> MOD: array<${sf}>;
@group(0) @binding(3) var<storage, read_write> Y: array<${sf}>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let row = wid.x; let t = lid.x; let D = u.D;
  let src = (u.srcOff+row)*D;
  var s = 0.0;
  for (var i=t; i<D; i+=256u) { s += f32(X[src+i]); }
  red[t]=s; workgroupBarrier();
  for (var k=128u;k>0u;k>>=1u){ if(t<k){red[t]+=red[t+k];} workgroupBarrier(); }
  let mean = red[0]/f32(D); workgroupBarrier();
  var v = 0.0;
  for (var i=t; i<D; i+=256u) { let d=f32(X[src+i])-mean; v+=d*d; }
  red[t]=v; workgroupBarrier();
  for (var k=128u;k>0u;k>>=1u){ if(t<k){red[t]+=red[t+k];} workgroupBarrier(); }
  let inv = inverseSqrt(red[0]/f32(D) + 1e-6);
  for (var i=t; i<D; i+=256u) {
    let n = (f32(X[src+i])-mean)*inv;
    Y[(u.dstOff+row)*D + i] = ${sf}((1.0 + f32(MOD[u.scaleOff+i]))*n + f32(MOD[u.shiftOff+i]));
  }
}`;

// Per-head RMSNorm (head_dim 128) with learned weight, on a [rows, H*128] region.
// grid: x = head, y = token. Also applies to q/k inside the fused single-block buffer via col0.
export const rmsHeadSrc = ({ ft: sf, en16 }) => `
${en16}
struct RH { rows:u32, rowStride:u32, col0:u32, off:u32, _p:u32, _p2:u32, _p3:u32, _p4:u32 };
@group(0) @binding(0) var<uniform> u: RH;
@group(0) @binding(1) var<storage, read_write> X: array<${sf}>;
@group(0) @binding(2) var<storage, read> W: array<${sf}>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let head = wid.x; let row = wid.y; let t = lid.x;
  let base = (u.off+row)*u.rowStride + u.col0 + head*128u;
  let x = f32(X[base+t]);
  red[t] = x*x; workgroupBarrier();
  for (var k=64u;k>0u;k>>=1u){ if(t<k){red[t]+=red[t+k];} workgroupBarrier(); }
  let inv = inverseSqrt(red[0]/128.0 + 1e-6);
  X[base+t] = ${sf}(x*inv*f32(W[t]));
}`;

// Rotary embedding, interleaved pairs, cos/sin [S,128] (values already pair-repeated).
// grid: x = head, y = token; 64 threads = 64 pairs.
export const ropeSrc = ({ ft: sf, en16 }) => `
${en16}
struct RP { rows:u32, rowStride:u32, col0:u32, off:u32, _p:u32, _p2:u32, _p3:u32, _p4:u32 };
@group(0) @binding(0) var<uniform> u: RP;
@group(0) @binding(1) var<storage, read_write> X: array<${sf}>;
@group(0) @binding(2) var<storage, read> COS: array<f32>;
@group(0) @binding(3) var<storage, read> SIN: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let head = wid.x; let row = wid.y; let p = lid.x;
  let base = (u.off+row)*u.rowStride + u.col0 + head*128u + p*2u;
  let c = COS[row*128u + p*2u]; let s = SIN[row*128u + p*2u];
  let x0 = f32(X[base]); let x1 = f32(X[base+1u]);
  X[base]    = ${sf}(x0*c - x1*s);
  X[base+1u] = ${sf}(x1*c + x0*s);
}`;

// SwiGLU: Y[r, 0..H) = silu(X[r, 0..H)) * X[r, H..2H)  (also used in-place region-wise)
export const swigluSrc = ({ ft: sf, en16 }) => `
${en16}
struct SW { rows:u32, H:u32, srcStride:u32, srcOff:u32, dstStride:u32, dstOff:u32, srcCol:u32, dstCol:u32 };
@group(0) @binding(0) var<uniform> u: SW;
@group(0) @binding(1) var<storage, read> X: array<${sf}>;
@group(0) @binding(2) var<storage, read_write> Y: array<${sf}>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let row = gid.y; let i = gid.x;
  if (i >= u.H || row >= u.rows) { return; }
  let g = f32(X[(u.srcOff+row)*u.srcStride + u.srcCol + i]);
  let v = f32(X[(u.srcOff+row)*u.srcStride + u.srcCol + u.H + i]);
  Y[(u.dstOff+row)*u.dstStride + u.dstCol + i] = ${sf}((g/(1.0+exp(-g)))*v);
}`;

// x[dst] += gate ⊙ y  — gate is a 3072-vector from the mod buffer (or all-ones via gateOff=~0)
export const addGatedSrc = ({ ft: sf, en16 }) => `
${en16}
struct AG { rows:u32, D:u32, dstOff:u32, srcOff:u32, gateOff:u32, _p:u32, _p2:u32, _p3:u32 };
@group(0) @binding(0) var<uniform> u: AG;
@group(0) @binding(1) var<storage, read_write> X: array<${sf}>;
@group(0) @binding(2) var<storage, read> Yb: array<${sf}>;
@group(0) @binding(3) var<storage, read> MOD: array<${sf}>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let row = gid.y; let i = gid.x;
  if (i >= u.D || row >= u.rows) { return; }
  var g = 1.0;
  if (u.gateOff != 0xffffffffu) { g = f32(MOD[u.gateOff + i]); }
  let xi = (u.dstOff+row)*u.D + i;
  // The residual stream is the one place magnitudes grow block over block; diffusers'
  // own fp16 path clips at the f16 max for exactly this reason (transformer_flux2.py).
  X[xi] = ${sf}(clamp(f32(X[xi]) + g * f32(Yb[(u.srcOff+row)*u.D + i]), -65504.0, 65504.0));
}`;

// Euler step: x += dt * v (v = model output, x = the generated-token latents)
export const eulerSrc = ({ ft: sf, en16 }) => `
${en16}
struct EU { n:u32, _p:u32, _p2:u32, _p3:u32, dt:f32, _p4:f32, _p5:f32, _p6:f32 };
@group(0) @binding(0) var<uniform> u: EU;
@group(0) @binding(1) var<storage, read> V: array<${sf}>;
@group(0) @binding(2) var<storage, read_write> X: array<${sf}>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u.n) { return; }
  X[gid.x] = ${sf}(f32(X[gid.x]) + u.dt * f32(V[gid.x]));
}`;

// silu in place (for temb -> modulation input)
export const siluSrc = ({ ft: sf, en16 }) => `
${en16}
struct S1 { n:u32, _p:u32, _p2:u32, _p3:u32 };
@group(0) @binding(0) var<uniform> u: S1;
@group(0) @binding(1) var<storage, read> X: array<${sf}>;
@group(0) @binding(2) var<storage, read_write> Y: array<${sf}>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u.n) { return; }
  let x = f32(X[gid.x]); Y[gid.x] = ${sf}(x/(1.0+exp(-x)));
}`;
