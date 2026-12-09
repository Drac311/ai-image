// Where are we running: device detection, GPU device creation, ONNX Runtime resolution.

const ua = () => globalThis.navigator?.userAgent ?? "";
export const isIOS = () =>
  /iPhone|iPad|iPod/.test(ua()) ||
  (globalThis.navigator?.platform === "MacIntel" &&
    (globalThis.navigator?.maxTouchPoints ?? 0) > 1);
export const isMobile = () => isIOS() || /Android|Mobile/i.test(ua());

/** Request the WebGPU device the engine wants: high-performance adapter, shader-f16 and
 *  subgroups when the adapter has them (the attention kernel reduces through subgroup shuffles
 *  then), and the storage/buffer limits raised to what the resident int8 set needs. */
export async function requestGpuDevice({
  f16 = true,
  powerPreference = "high-performance",
} = {}) {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu)
    throw new Error(
      "WebGPU is not available here — Chrome/Edge 121+, Safari 18+, or Deno 2.9+ with --unstable-webgpu",
    );
  const adapter = await gpu.requestAdapter({ powerPreference });
  if (!adapter)
    throw new Error(
      "no WebGPU adapter was granted (blocklisted or software-only GPU)",
    );
  const useF16 = f16 && adapter.features.has("shader-f16");
  const device = await adapter.requestDevice({
    requiredFeatures: [
      ...(useF16 ? ["shader-f16"] : []),
      ...(adapter.features.has("subgroups") ? ["subgroups"] : []),
    ],
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(
        2147483644,
        adapter.limits.maxStorageBufferBindingSize,
      ),
      maxBufferSize: Math.min(4294967292, adapter.limits.maxBufferSize),
      maxComputeWorkgroupStorageSize: Math.min(
        49152,
        adapter.limits.maxComputeWorkgroupStorageSize,
      ),
    },
  });
  return { device, adapter, f16: useF16 };
}

/** The wasm files of the installed onnxruntime-web, from a CDN: bundlers do not copy them and the
 *  runtime only needs the URL. Pass `wasmPaths` to serve your own copy (`onnxruntime-web/dist/`). */
export const ortCdnPaths = (ort) => {
  const v = ort?.env?.versions?.web ?? ort?.env?.versions?.common;
  return `https://cdn.jsdelivr.net/npm/onnxruntime-web@${v || "latest"}/dist/`;
};

/** Resolve the ONNX Runtime module: the caller's, a URL, or the installed onnxruntime-web
 *  (wasm build — the engine's ONNX graphs run on the wasm execution provider). */
export async function loadOrt({ ort, ortUrl } = {}) {
  if (ort) return ort;
  if (ortUrl)
    return await import(/* @vite-ignore */ /* webpackIgnore: true */ ortUrl);
  return await import("onnxruntime-web/wasm");
}

/** Configure `ort.env.wasm` the way both pipelines expect. Threads need cross-origin isolation
 *  (COOP/COEP headers); without it ORT runs single-threaded, a few seconds slower per encode. */
export function configureOrt(ort, { wasmPaths, threads } = {}) {
  ort.env.wasm.wasmPaths =
    wasmPaths ?? ort.env.wasm.wasmPaths ?? ortCdnPaths(ort);
  ort.env.wasm.numThreads = threads ?? defaultThreads();
  return ort;
}

/** ORT wasm threads this page can use: up to 8 when cross-origin isolated, else 1. */
export const defaultThreads = () =>
  globalThis.crossOriginIsolated === true
    ? Math.min(8, globalThis.navigator?.hardwareConcurrency || 4)
    : 1;
