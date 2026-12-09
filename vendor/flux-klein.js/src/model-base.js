// Where a pipeline finds its model files. Shared by the desktop and mobile pipelines so that
// neither has to import the other.

/** `base` is the model repo root (a URL string) or { root, tok?, te? }; every model directory
 *  hangs off `root`. Returns a copy with the trailing slashes stripped. */
export const resolveBase = (base) => {
  const b = typeof base === "string" ? { root: base } : { ...base };
  if (!b.root) throw new Error("base.root (the weights URL) is required");
  b.root = b.root.replace(/\/+$/, "");
  return b;
};

/** The tiny decoder's directory under root (fal/FLUX.2-Tiny-AutoEncoder, 2.9M params, ~11 MB
 *  fp32, dynamic-shape). Its export bakes in the bn re-normalisation and the latent packing,
 *  so it takes the same `z` the fixed-shape r* decoders do — any W×H in one pass, no tiles. */
export const TAE_DIR = "vae_onnx/tae";
