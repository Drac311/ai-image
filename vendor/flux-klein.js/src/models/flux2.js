// FLUX.2 Klein 4B — the forward, written once against the recorder interface (engine/rec.js).
// Matches diffusers' transformer_flux2.py at commit-parity with radames/flux2-klein-4b-edge:
// temb chain → embedders → double blocks → cat → single blocks → head. Batch 1, t2i or edit
// (R reference-image tokens appended to the image stream).
//
// No concatenations, no transposes, no scratch copies — three addressing tricks carry that:
//   1. row offsets: text projections write at cOff = 0, image projections at cOff = T, into the
//      same Q/K/V buffers; attention then sees St = T + S + R rows without a cat kernel;
//   2. one `[ehs; hs]` cat by two buffer copies before the single blocks, which then address
//      the one `cat` buffer with aOff slices;
//   3. the fused single-block GEMM (3072 → 27648 = q|k|v|mlp) into `fbig`; q, k, v are column
//      windows addressed by a 256-byte-aligned *binding offset* plus a bmm row stride of 27648.
export const D = 3072,
  HD = 128,
  HEADS = 24,
  FF = 9216,
  TE_IN = 256;

// AdaLN modulation vectors, in the order the modulation linear emits them: shift, scale, gate
// for the attention half, then the same three for the MLP half. Single blocks have only the
// attention half; the head's norm_out emits scale then shift.
const SHIFT = 0,
  SCALE = D,
  GATE = 2 * D;
const ATTN = 0,
  MLP = 3 * D;

// Allocate the activation buffers and record the forward into `rec`. Returns the model hooks
// the recorder's run loop needs: setInputs, writeTs, and the Euler state (x, v, n).
export function build(
  rec,
  { S, T, R = 0, nD, nS, withHead = true, lora = null },
) {
  const { device, P, es } = rec,
    B = rec.B,
    add = rec.push,
    mm = rec.mm,
    W = rec.W;
  const St = S + T + R; // txt + generated + reference tokens
  const SR = S + R; // the image stream the double blocks see
  const FB = 3 * D + 2 * FF; // fused single-block row: q | k | v | mlp (2·FF)
  // --- activation buffers -------------------------------------------------------------------
  B("hs", SR * 128 * es); // packed image tokens (+ reference tokens)
  B("ehs", T * 7680 * es); // text-encoder states, pre-embed width
  B("normS", SR * D * es); // image-stream scratch: LN output, then projection outputs
  B("normT", T * D * es); // the same for the text stream
  B("normSt", St * D * es); // the same for the joint stream of the single blocks
  B("Q", St * D * es);
  B("K", St * D * es);
  B("V", St * D * es);
  B("attn", St * D * es);
  B("tmpS", SR * D * es); // residual stream, image ("hidden_states")
  B("tmpT", T * D * es); // residual stream, text ("encoder_hidden_states")
  B("tmpSt", St * D * es);
  B("ff", SR * 2 * FF * es); // linear_in output (gate | value)
  B("ffT", T * 2 * FF * es);
  B("ffmid", SR * FF * es); // SwiGLU output
  B("ffmidT", T * FF * es);
  B("cat", St * D * es); // [ehs; hs] — the single blocks' residual stream
  B("fbig", St * FB * es); // fused q | k | v | mlp projection
  B("tout", St * (D + FF) * es); // attn | SwiGLU(mlp), the to_out input
  B("out", S * 128 * es); // predicted velocity
  B("tin", TE_IN * es); // timestep sinusoid
  B("t1", D * es);
  B("t1b", D * es);
  B("temb", D * es);
  B("tsil", D * es);
  B("modImg", 6 * D * es);
  B("modTxt", 6 * D * es);
  B("modSingle", 3 * D * es);
  B("nout", 2 * D * es);
  if (lora) B("lora", St * lora.rank * es); // rank-r scratch for the run-time LoRA
  B("cos", St * HD * 4);
  B("sin", St * HD * 4);
  const b = rec.buffers;

  // --- small-op helpers ---------------------------------------------------------------------
  // All row counts are tokens; `off` values are row offsets into the named buffer; `col0` and
  // `stride` address a column window of a wider row (the fused single-block buffer).
  const lnmod = (X, MOD, Y, rows, { shift, scale, srcOff = 0, dstOff = 0 }) =>
    add(P.lnmod, [X, MOD, Y], [rows, D, srcOff, dstOff, shift, scale], [rows]);
  const rms = (X, wname, rows, { stride = D, col0 = 0, off = 0 } = {}) =>
    add(P.rms, [X, W(wname)], [rows, stride, col0, off], [HEADS, rows]);
  const rope = (X, rows, { stride = D, col0 = 0 } = {}) =>
    add(P.rope, [X, b.cos, b.sin], [rows, stride, col0, 0], [HEADS, rows]);
  const addGated = (X, Y, rows, MOD, gate) =>
    add(P.addg, [X, Y, MOD], [rows, D, 0, 0, gate], [Math.ceil(D / 256), rows]);
  const swiglu = (
    X,
    Y,
    rows,
    { srcStride, srcCol = 0, dstStride, dstCol = 0 },
  ) =>
    add(
      P.swiglu,
      [X, Y],
      [rows, FF, srcStride, 0, dstStride, 0, srcCol, dstCol],
      [Math.ceil(FF / 256), rows],
    );
  // Full attention over all St rows in one fused dispatch (kernels.js attnSrc: online softmax,
  // no scores buffer): q, k, v are [St, D] regions of rows `qkvStride` wide (head h at column
  // h·HD); the result lands in `out` with rows `outStride` wide. Strides travel in vec4 units.
  const attention = (Qb, Kb, Vb, qkvStride, out, outStride) =>
    add(
      P.attn,
      [Qb, Kb, Vb, out],
      [St, qkvStride / 4, qkvStride / 4, outStride / 4],
      [Math.ceil(St / P.attnRows), HEADS],
      1 / Math.sqrt(HD),
    );

  // --- temb / modulation head (M=1 chain) ---------------------------------------------------
  const silu = (X, Y) => add(P.silu, [X, Y], [D], [Math.ceil(D / 256)]);
  mm(
    "time_guidance_embed.timestep_embedder.linear_1",
    b.tin,
    b.t1,
    1,
    D,
    TE_IN,
  );
  silu(b.t1, b.t1b);
  mm("time_guidance_embed.timestep_embedder.linear_2", b.t1b, b.temb, 1, D, D);
  silu(b.temb, b.tsil);
  mm("double_stream_modulation_img.linear", b.tsil, b.modImg, 1, 6 * D, D);
  mm("double_stream_modulation_txt.linear", b.tsil, b.modTxt, 1, 6 * D, D);
  mm("single_stream_modulation.linear", b.tsil, b.modSingle, 1, 3 * D, D);
  mm("norm_out.linear", b.tsil, b.nout, 1, 2 * D, D);
  // --- embedders ---------------------------------------------------------------------------
  mm("x_embedder", b.hs, b.tmpS, SR, D, 128);
  mm("context_embedder", b.ehs, b.tmpT, T, D, 7680);
  // from here on the residual streams live in tmpS / tmpT ("hs" / "ehs" of the diffusers code)
  const HS = b.tmpS,
    EHS = b.tmpT;
  // --- double blocks (Flux2TransformerBlock) -------------------------------------------------
  for (let i = 0; i < nD; i++) {
    const p = `transformer_blocks.${i}`;
    // Joint attention: text rows first (cOff 0), then image rows (cOff T) in the same Q/K/V.
    lnmod(HS, b.modImg, b.normS, SR, {
      shift: ATTN + SHIFT,
      scale: ATTN + SCALE,
    });
    lnmod(EHS, b.modTxt, b.normT, T, {
      shift: ATTN + SHIFT,
      scale: ATTN + SCALE,
    });
    mm(`${p}.attn.to_q`, b.normS, b.Q, SR, D, D, 0, T);
    mm(`${p}.attn.to_k`, b.normS, b.K, SR, D, D, 0, T);
    mm(`${p}.attn.to_v`, b.normS, b.V, SR, D, D, 0, T);
    mm(`${p}.attn.add_q_proj`, b.normT, b.Q, T, D, D, 0, 0);
    mm(`${p}.attn.add_k_proj`, b.normT, b.K, T, D, D, 0, 0);
    mm(`${p}.attn.add_v_proj`, b.normT, b.V, T, D, D, 0, 0);
    rms(b.Q, `${p}.attn.norm_q.weight`, SR, { off: T });
    rms(b.K, `${p}.attn.norm_k.weight`, SR, { off: T });
    rms(b.Q, `${p}.attn.norm_added_q.weight`, T);
    rms(b.K, `${p}.attn.norm_added_k.weight`, T);
    rope(b.Q, St);
    rope(b.K, St);
    attention(b.Q, b.K, b.V, D, b.attn, D);
    mm(`${p}.attn.to_out.0`, b.attn, b.normS, SR, D, D, T, 0);
    addGated(HS, b.normS, SR, b.modImg, ATTN + GATE);
    mm(`${p}.attn.to_add_out`, b.attn, b.normT, T, D, D, 0, 0);
    addGated(EHS, b.normT, T, b.modTxt, ATTN + GATE);
    // Feed-forward, image stream then text stream.
    lnmod(HS, b.modImg, b.normS, SR, {
      shift: MLP + SHIFT,
      scale: MLP + SCALE,
    });
    mm(`${p}.ff.linear_in`, b.normS, b.ff, SR, 2 * FF, D);
    swiglu(b.ff, b.ffmid, SR, { srcStride: 2 * FF, dstStride: FF });
    mm(`${p}.ff.linear_out`, b.ffmid, b.normS, SR, D, FF);
    addGated(HS, b.normS, SR, b.modImg, MLP + GATE);
    lnmod(EHS, b.modTxt, b.normT, T, {
      shift: MLP + SHIFT,
      scale: MLP + SCALE,
    });
    mm(`${p}.ff_context.linear_in`, b.normT, b.ffT, T, 2 * FF, D);
    swiglu(b.ffT, b.ffmidT, T, { srcStride: 2 * FF, dstStride: FF });
    mm(`${p}.ff_context.linear_out`, b.ffmidT, b.normT, T, D, FF);
    addGated(EHS, b.normT, T, b.modTxt, MLP + GATE);
  }
  // --- cat = [ehs ; hs] ----------------------------------------------------------------------
  rec.copy(EHS, b.cat, 0, T * D * es);
  rec.copy(HS, b.cat, T * D * es, SR * D * es);
  // --- single blocks (Flux2SingleTransformerBlock) -------------------------------------------
  // Column windows of the fused buffer: q at 0, k at D, v at 2D are byte offsets 0 / 12288 /
  // 24576 (f32) — 256-aligned, so they are binding offsets on the same buffer.
  const win = (col) => ({
    buffer: b.fbig,
    offset: col * es,
    size: b.fbig.size - col * es,
  });
  for (let i = 0; i < nS; i++) {
    const p = `single_transformer_blocks.${i}`;
    lnmod(b.cat, b.modSingle, b.normSt, St, { shift: SHIFT, scale: SCALE });
    mm(`${p}.attn.to_qkv_mlp_proj`, b.normSt, b.fbig, St, FB, D, 0, 0);
    rms(b.fbig, `${p}.attn.norm_q.weight`, St, { stride: FB, col0: 0 });
    rms(b.fbig, `${p}.attn.norm_k.weight`, St, { stride: FB, col0: D });
    rope(b.fbig, St, { stride: FB, col0: 0 });
    rope(b.fbig, St, { stride: FB, col0: D });
    attention(win(0), win(D), win(2 * D), FB, b.tout, D + FF);
    // tout = [attn | SwiGLU(mlp)], the mlp half read from fbig's columns 3D.. and written
    // beside the attention output at column D.
    swiglu(b.fbig, b.tout, St, {
      srcStride: FB,
      srcCol: 3 * D,
      dstStride: D + FF,
      dstCol: D,
    });
    mm(`${p}.attn.to_out`, b.tout, b.normSt, St, D, D + FF, 0, 0);
    addGated(b.cat, b.normSt, St, b.modSingle, GATE);
  }
  // --- head: LN+mod on the img rows of cat with norm_out (scale first, shift second) ---------
  if (withHead) {
    lnmod(b.cat, b.nout, b.normS, S, { shift: D, scale: 0, srcOff: T });
    mm("proj_out", b.normS, b.out, S, 128, D, 0, 0);
  }
  rec.end();

  // --- inputs -------------------------------------------------------------------------------
  // transformer_flux2.py:1236 — the forward scales sigma by 1000 before the sinusoid.
  const writeTs = (t1000) => {
    const half = 128,
      a = new Float32Array(TE_IN);
    for (let i = 0; i < half; i++) {
      const f = Math.exp((-Math.log(10000) * i) / half) * t1000;
      a[i] = Math.cos(f);
      a[half + i] = Math.sin(f);
    }
    device.queue.writeBuffer(b.tin, 0, rec.toDev(a));
  };
  const setInputs = (hs, ehs, tsVal, cos, sin, ref) => {
    device.queue.writeBuffer(b.hs, 0, rec.toDev(hs));
    if (ref && R > 0)
      device.queue.writeBuffer(b.hs, S * 128 * es, rec.toDev(ref));
    device.queue.writeBuffer(b.ehs, 0, rec.toDev(ehs));
    writeTs(tsVal * 1000);
    device.queue.writeBuffer(b.cos, 0, cos);
    device.queue.writeBuffer(b.sin, 0, sin);
  };
  return { setInputs, writeTs, x: "hs", v: "out", n: S * 128 };
}

/** Block counts implied by a manifest's tensor names: the highest transformer_blocks.N and
 *  single_transformer_blocks.N seen, plus one. */
export function blockCounts(names) {
  let nDouble = 0,
    nSingle = 0;
  for (const name of names) {
    const m = name.match(/^(single_)?transformer_blocks\.(\d+)\./);
    if (!m) continue;
    if (m[1]) nSingle = Math.max(nSingle, +m[2] + 1);
    else nDouble = Math.max(nDouble, +m[2] + 1);
  }
  return { nDouble, nSingle };
}
// RoPE tables, f64 in JS — [St,128] pair-repeated, txt rows first (ids all zero).
// The generated image is hTok × wTok tokens (row-major, S = hTok·wTok); wTok defaults to
// hTok so square callers can keep passing a single side. The reference stays square.
export function ropeTables(S, T, hTok, R = 0, refSide = 0, wTok = hTok) {
  // Four 32-column axes: (time, height, width, unused). Text has zero coordinates;
  // generated tokens use time=0, and reference tokens use time=10.
  const axisWidth = 32;
  const rowWidth = 4 * axisWidth;
  const cos = new Float32Array((T + S + R) * rowWidth).fill(1);
  const sin = new Float32Array(cos.length);
  const frequencies = Array.from(
    { length: axisWidth / 2 },
    (_, pair) => 1 / Math.pow(2000, (2 * pair) / axisWidth),
  );

  // Every axis uses the same frequencies. Compute a coordinate's rotation once,
  // then copy it into all rows/axes that share it. Keep angle math in JS f64.
  const rotations = new Map();
  const writeAxis = (offset, coordinate) => {
    if (coordinate === 0) return; // already an identity rotation
    let rotation = rotations.get(coordinate);
    if (!rotation) {
      const c = new Float32Array(axisWidth);
      const s = new Float32Array(axisWidth);
      for (let pair = 0; pair < frequencies.length; pair++) {
        const angle = coordinate * frequencies[pair];
        c[2 * pair] = c[2 * pair + 1] = Math.cos(angle);
        s[2 * pair] = s[2 * pair + 1] = Math.sin(angle);
      }
      rotation = { cos: c, sin: s };
      rotations.set(coordinate, rotation);
    }
    cos.set(rotation.cos, offset);
    sin.set(rotation.sin, offset);
  };
  for (let token = 0; token < S + R; token++) {
    const isReference = token >= S;
    const index = isReference ? token - S : token;
    const width = isReference ? refSide : wTok;
    const offset = (T + token) * rowWidth;
    if (isReference) writeAxis(offset, 10);
    writeAxis(offset + axisWidth, Math.floor(index / width));
    writeAxis(offset + 2 * axisWidth, index % width);
  }
  return { cos, sin };
}
