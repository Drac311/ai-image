// Modelos grandes en tu equipo, al estilo de chat-ai con Ollama / LM Studio:
// la web detecta stable-diffusion.cpp (sd-server) en tu PC, descarga los modelos que falten
// directamente en su carpeta (File System Access API) y le manda los trabajos.
//
//   FLUX.1 [dev]          GGUF Q8_0 (8 bits, el equivalente a FP8)
//   FLUX.1 Kontext [dev]  GGUF Q8_0 (8 bits)
//   Qwen-Image-Edit       GGUF Q4_K_M (4 bits, el equivalente a NF4)
//   Chroma1-HD            GGUF Q8_0 (8 bits), sin censura y con CFG real + prompt negativo
//   Qwen-Image 2.1 Omni   GGUF Q8_0 (8 bits), sin censura, sigue el prompt al pie de la letra y edita

const HF = (repo, path) => `https://huggingface.co/${repo}/resolve/main/${path}`;

// Archivos que descarga la web (carpeta models/ de stable-diffusion.cpp)
const FILES = {
  "flux-dev-q8": { rel: "diffusion_models/flux1-dev-q8_0.gguf", size: 12842640544, url: HF("leejet/FLUX.1-dev-gguf", "flux1-dev-q8_0.gguf") },
  "kontext-q8": { rel: "diffusion_models/flux1-kontext-dev-Q8_0.gguf", size: 12714452256, url: HF("QuantStack/FLUX.1-Kontext-dev-GGUF", "flux1-kontext-dev-Q8_0.gguf") },
  "clip-l": { rel: "text_encoders/clip_l.safetensors", size: 246144152, url: HF("comfyanonymous/flux_text_encoders", "clip_l.safetensors") },
  "t5-fp8": { rel: "text_encoders/t5xxl_fp8_e4m3fn.safetensors", size: 4893934904, url: HF("comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn.safetensors") },
  "flux-vae": { rel: "vae/ae.safetensors", size: 335304388, url: HF("Comfy-Org/Lumina_Image_2.0_Repackaged", "split_files/vae/ae.safetensors") },
  "qwen-edit-q4": { rel: "diffusion_models/Qwen_Image_Edit-Q4_K_M.gguf", size: 13065746976, url: HF("QuantStack/Qwen-Image-Edit-GGUF", "Qwen_Image_Edit-Q4_K_M.gguf") },
  "qwen-vl-q4": { rel: "text_encoders/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf", size: 4683072512, url: HF("mradermacher/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf") },
  "qwen-vl-mmproj": { rel: "text_encoders/Qwen2.5-VL-7B-Instruct.mmproj-f16.gguf", size: 1354162912, url: HF("mradermacher/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct.mmproj-f16.gguf") },
  "qwen-vae": { rel: "vae/qwen_image_vae.safetensors", size: 253806246, url: HF("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors") },
  // Chroma1-HD reutiliza el T5 y el VAE de FLUX, así que solo hay que bajar el modelo en sí.
  "chroma-q8": { rel: "diffusion_models/Chroma1-HD-Q8_0.gguf", size: 9735409824, url: HF("silveroxides/Chroma1-HD-GGUF", "Chroma1-HD-Q8_0.gguf") },
  // Codificador de Qwen-Image-Edit sin censura. La abliteración solo toca la parte de texto,
  // así que el mmproj (la parte que mira la imagen) es el mismo y no hace falta bajarlo otra vez.
  "qwen-vl-ablit-q4": { rel: "text_encoders/Qwen2.5-VL-7B-Instruct-abliterated.Q4_K_M.gguf", size: 4683073952, url: HF("mradermacher/Qwen2.5-VL-7B-Instruct-abliterated-GGUF", "Qwen2.5-VL-7B-Instruct-abliterated.Q4_K_M.gguf") },
  // Qwen-Image 2.1 sin censura: la afinación Omni v0.2 de ChatR Labs, pensada para anatomía y para
  // ceñirse a cada palabra del prompt. Su GGUF tiene la misma estructura que el oficial de leejet
  // (mismos tamaños salvo 27 KB de metadatos), que es el que recomienda stable-diffusion.cpp.
  "qwen21-omni-q8": { rel: "diffusion_models/qwen-image-2.1-omni-v0.2-Q8_0.gguf", size: 7687183136, url: HF("chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized", "omni_v0.2/qwen-image-2.1-omni-v0.2-Q8_0.gguf") },
  // El prompt lo lee Qwen3-VL-8B, que es un LLM y puede suavizar lo que pides: va abliterado.
  // Q6_K es prácticamente igual que Q8 en un LLM y deja más memoria libre para la imagen.
  "qwen3vl-ablit-q6": { rel: "text_encoders/Qwen3-VL-8B-Instruct-abliterated-v2.0.Q6_K.gguf", size: 6725901408, url: HF("mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2.0-GGUF", "Qwen3-VL-8B-Instruct-abliterated-v2.0.Q6_K.gguf") },
  "qwen3vl-mmproj": { rel: "text_encoders/Qwen3-VL-8B-Instruct-abliterated-v2.0.mmproj-f16.gguf", size: 1159030368, url: HF("mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2.0-GGUF", "Qwen3-VL-8B-Instruct-abliterated-v2.0.mmproj-f16.gguf") },
  "qwen21-vae": { rel: "vae/qwen_image_2.1_vae_bf16.safetensors", size: 675509688, url: HF("Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors") },
  // Escalador para la segunda pasada («mejorar calidad»): 4x-UltraSharp, ESRGAN, 67 MB.
  "upscaler": { rel: "upscale_models/4x-UltraSharp.safetensors", size: 66864028, url: HF("Kim2091/UltraSharp", "4x-UltraSharp.safetensors") },
};

const RE_ABLIT = /abliterated|ablit|uncensored/i;
// Qwen-Image 2.1 y el Qwen-Image-Edit antiguo conviven: cada uno tiene su propio mmproj y su VAE,
// y los detectores tienen que distinguirlos o uno se quedaría con las piezas del otro.
const RE_Q25 = /qwen.?2\.?5/i;
const RE_Q3VL = /qwen.?3.?vl/i;
const RE_Q21 = /qwen.?image.?2\.?1|qwen.?image.?21/i;

// Por cada modelo: receta de sd-server, y por cada pieza el archivo que descargamos y cómo
// reconocer uno equivalente que ya tengas (otra cuantización, de ComfyUI, etc.).
export const MODELS = {
  "flux-dev": {
    recipe: "flux1-dev",
    slots: {
      diffusion_model: { file: "flux-dev-q8", cat: "diffusion_models", match: (n) => /flux.?1.?dev|flux1-dev|flux-dev/i.test(n) && !/kontext|fill|canny|depth|redux|schnell/i.test(n) },
      clip_l: { file: "clip-l", cat: "text_encoders", match: (n) => /clip.?l\b|clip_l/i.test(n) },
      t5xxl: { file: "t5-fp8", cat: "text_encoders", match: (n) => /t5/i.test(n) },
      vae: { file: "flux-vae", cat: "vae", match: (n) => /^(ae|flux.*vae|flux.*ae)\b|^ae\./i.test(n.split("/").pop()) },
    },
    defaults: { steps: 20, guidance: 3.5 },
  },
  "flux-kontext": {
    recipe: "flux1-kontext",
    slots: {
      diffusion_model: { file: "kontext-q8", cat: "diffusion_models", match: (n) => /kontext/i.test(n) },
      clip_l: { file: "clip-l", cat: "text_encoders", match: (n) => /clip.?l\b|clip_l/i.test(n) },
      t5xxl: { file: "t5-fp8", cat: "text_encoders", match: (n) => /t5/i.test(n) },
      vae: { file: "flux-vae", cat: "vae", match: (n) => /^(ae|flux.*vae|flux.*ae)\b|^ae\./i.test(n.split("/").pop()) },
    },
    defaults: { steps: 20, guidance: 2.5 },
  },
  "qwen-edit": {
    recipe: "qwen-image-edit",
    slots: {
      diffusion_model: { file: "qwen-edit-q4", cat: "diffusion_models", match: (n) => /qwen.?image.?edit/i.test(n) },
      llm: { file: "qwen-vl-q4", cat: "text_encoders", match: (n) => /qwen.?2\.?5.?vl/i.test(n) && !/mmproj/i.test(n) && !RE_ABLIT.test(n) },
      llm_vision: { file: "qwen-vl-mmproj", cat: "text_encoders", match: (n) => /mmproj/i.test(n) && RE_Q25.test(n) },
      vae: { file: "qwen-vae", cat: "vae", match: (n) => /qwen.*vae/i.test(n) && !RE_Q21.test(n) },
    },
    defaults: { steps: 20, guidance: 4 },
    cfgKey: "txt_cfg",
  },
  // Mismo modelo de difusión que el anterior, pero con el codificador sin censura: lo que cambia
  // es quién interpreta la instrucción, porque Qwen2.5-VL sí es un LLM y sí puede negarse.
  "qwen-edit-ablit": {
    recipe: "qwen-image-edit",
    slots: {
      diffusion_model: { file: "qwen-edit-q4", cat: "diffusion_models", match: (n) => /qwen.?image.?edit/i.test(n) },
      llm: { file: "qwen-vl-ablit-q4", cat: "text_encoders", match: (n) => /qwen.?2\.?5.?vl/i.test(n) && !/mmproj/i.test(n) && RE_ABLIT.test(n) },
      llm_vision: { file: "qwen-vl-mmproj", cat: "text_encoders", match: (n) => /mmproj/i.test(n) && RE_Q25.test(n) },
      vae: { file: "qwen-vae", cat: "vae", match: (n) => /qwen.*vae/i.test(n) && !RE_Q21.test(n) },
    },
    defaults: { steps: 20, guidance: 4 },
    cfgKey: "txt_cfg",
  },
  "chroma": {
    recipe: "chroma",
    slots: {
      diffusion_model: { file: "chroma-q8", cat: "diffusion_models", match: (n) => /chroma/i.test(n) && !/radiance/i.test(n) },
      t5xxl: { file: "t5-fp8", cat: "text_encoders", match: (n) => /t5/i.test(n) },
      vae: { file: "flux-vae", cat: "vae", match: (n) => /^(ae|flux.*vae|flux.*ae)\b|^ae\./i.test(n.split("/").pop()) },
    },
    defaults: { steps: 26, guidance: 3 },
    // Chroma no usa la guía destilada de FLUX: lleva CFG de verdad, así que el prompt negativo sí funciona.
    cfgKey: "txt_cfg",
    // Chroma no entiende instrucciones ("ponle gafas"): repinta la imagen entera guiándose por el
    // prompt, y la fuerza decide cuánto se aleja del original. Eso es img2img, no edición por orden.
    editMode: "img2img",
  },
  "qwen21-omni": {
    recipe: "qwen-image-21",
    slots: {
      diffusion_model: { file: "qwen21-omni-q8", cat: "diffusion_models", match: (n) => RE_Q21.test(n) && !/edit/i.test(n) },
      llm: { file: "qwen3vl-ablit-q6", cat: "text_encoders", match: (n) => RE_Q3VL.test(n) && !/mmproj/i.test(n) },
      llm_vision: { file: "qwen3vl-mmproj", cat: "text_encoders", match: (n) => /mmproj/i.test(n) && RE_Q3VL.test(n) },
      vae: { file: "qwen21-vae", cat: "vae", match: (n) => RE_Q21.test(n) && /vae/i.test(n) },
    },
    defaults: { steps: 35, guidance: 5 },
    cfgKey: "txt_cfg",
    // La imagen de salida tiene que ser múltiplo de 32 (el VAE comprime 16 y el codificador alinea a 32).
    align: 32,
    // Si hay un codificador abliterado se prefiere, pero el oficial también sirve.
    prefer: { llm: RE_ABLIT },
  },
};

// stable-diffusion.cpp (versión oficial, copiada en este repositorio para poder instalarla desde la web)
export const SD_VERSION = "master-1221-9e2415c";
const PROGRAM = {
  win: { zip: "vendor/sdcpp/sd-win-vulkan-x64.zip", size: 32625056, exe: "sd-server.exe" },
  linux: { zip: "vendor/sdcpp/sd-linux-vulkan-x86_64.zip", size: 45889616, exe: "sd-server" },
};
export function platform() {
  const p = (navigator.userAgentData?.platform || navigator.platform || navigator.userAgent).toLowerCase();
  if (p.includes("win")) return "win";
  if (p.includes("mac") || /iphone|ipad/.test(p)) return "mac";
  if (p.includes("linux") || p.includes("x11")) return "linux";
  return "other";
}
export const canInstallProgram = () => !!PROGRAM[platform()];
export const programSize = () => PROGRAM[platform()]?.size || 0;
export const launcherName = () => (platform() === "win" ? "Iniciar AI Image.bat" : "iniciar-ai-image.sh");
const APP_URL = location.origin + location.pathname.replace(/[^/]*$/, "");

const ORIGIN = location.origin;
const DEFAULT_URL = "http://127.0.0.1:1234";
const KEY_URL = "aiimg:sd-url";
const RELEASES = "https://github.com/leejet/stable-diffusion.cpp/releases/latest";
export const RELEASES_URL = RELEASES;

export const getUrl = () => { try { return localStorage.getItem(KEY_URL) || DEFAULT_URL; } catch { return DEFAULT_URL; } };
export const setUrl = (u) => { try { localStorage.setItem(KEY_URL, u.replace(/\/+$/, "")); } catch {} };

export const totalSize = (id) => [...new Set(Object.values(MODELS[id].slots).map((s) => s.file))].reduce((a, f) => a + FILES[f].size, 0);

// ---------------------------------------------------------------------------------------------
// Detección del programa (sd-server)
// ---------------------------------------------------------------------------------------------

async function api(path, { method = "GET", body, timeout = 8000 } = {}) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeout);
  try {
    const res = await fetch(getUrl() + path, {
      method, signal: ctrl.signal,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw Object.assign(new Error(data?.error?.message || data?.error || `HTTP ${res.status}`), { status: res.status, data });
    return data;
  } finally { clearTimeout(t); }
}

/** { state: 'ok' | 'blocked' | 'off', files: [...], status } */
export async function detect() {
  try {
    const status = await api("/sdcpp/v1/models/status", { timeout: 2500 });
    const list = await api("/sdcpp/v1/model-files", { timeout: 5000 }).catch(() => ({ files: [] }));
    return { state: "ok", status, files: list.files || [] };
  } catch (err) {
    if (err.status) return { state: "error", message: err.message };
    // ¿Responde pero sin permiso para esta web? (petición opaca: solo dice si hay algo escuchando)
    try {
      const ctrl = new AbortController();
      setTimeout(() => ctrl.abort(), 2000);
      await fetch(getUrl() + "/sdcpp/v1/models/status", { mode: "no-cors", signal: ctrl.signal });
      return { state: "blocked" };
    } catch { return { state: "off" }; }
  }
}

// ---------------------------------------------------------------------------------------------
// Carpeta de stable-diffusion.cpp en tu PC
// ---------------------------------------------------------------------------------------------

const idb = () => new Promise((res, rej) => {
  const r = indexedDB.open("ai-image-local-folders", 1);
  r.onupgradeneeded = () => r.result.createObjectStore("h");
  r.onsuccess = () => res(r.result);
  r.onerror = () => rej(r.error);
});
async function kv(mode, fn) {
  const db = await idb();
  return new Promise((res, rej) => {
    const t = db.transaction("h", mode);
    const q = fn(t.objectStore("h"));
    t.oncomplete = () => res(q?.result);
    t.onerror = () => rej(t.error);
  });
}

export const canUseFolders = () => "showDirectoryPicker" in window;

/** Carpeta guardada (sin pedir permiso). */
export async function savedFolder() {
  try { return (await kv("readonly", (s) => s.get("sdcpp"))) || null; } catch { return null; }
}

/** ¿Sigue existiendo la carpeta? Si se mueve, se renombra o se borra, el navegador conserva el
 *  permiso pero cualquier operación da NotFoundError («A requested file or directory could not be
 *  found…»). Antes no se comprobaba y todas las descargas fallaban con ese mensaje en inglés. */
async function folderAlive(h) {
  try { for await (const _ of h.keys()) break; return true; }
  catch (e) { return e?.name !== "NotFoundError"; }
}

let missingName = null;
/** Nombre de la carpeta guardada si ha desaparecido, o null. */
export const missingFolder = () => missingName;

export const folderGoneMsg = (name) =>
  `No encuentro la carpeta «${name}»: parece que se ha movido, renombrado o borrado. Elígela otra vez ` +
  `(la que tiene «Iniciar AI Image.bat»), o una carpeta nueva y la web vuelve a instalarlo todo ahí.`;

/** Permiso de lectura y escritura sobre la carpeta guardada. `ask` pide permiso (necesita un clic). */
export async function folderAccess(ask = false) {
  const h = await savedFolder();
  if (!h) { missingName = null; return null; }
  let p = await h.queryPermission?.({ mode: "readwrite" }) ?? "granted";
  if (p !== "granted" && ask) p = await h.requestPermission({ mode: "readwrite" });
  if (p !== "granted") return null;
  if (!(await folderAlive(h))) { missingName = h.name; return null; }
  missingName = null;
  return h;
}

const PROGRAM_ZIP = "sd-cpp.zip";

/** ¿Está stable-diffusion.cpp en la carpeta? (descomprimido, o su zip listo para que el lanzador lo descomprima) */
async function hasProgram(root) {
  for await (const [name, h] of root.entries())
    if (h.kind === "file" && (/^sd-server(\.exe)?$/i.test(name) || name === PROGRAM_ZIP)) return true;
  return false;
}

/** Elige la carpeta (la de stable-diffusion.cpp, o una vacía para que la web lo instale) y la prepara. */
export async function pickFolder() {
  const h = await showDirectoryPicker({ id: "sdcpp", mode: "readwrite", startIn: "documents" });
  await kv("readwrite", (s) => s.put(h, "sdcpp"));
  await prepareFolder(h);
  return { name: h.name, hasServer: await hasProgram(h) };
}

/** Instala stable-diffusion.cpp en la carpeta: descarga el zip oficial (servido por esta web) y lo descomprime. */
export async function installProgram({ onProgress, signal } = {}) {
  const prog = PROGRAM[platform()];
  if (!prog) throw new Error("La instalación automática solo está disponible en Windows y Linux.");
  const root = await folderAccess(true);
  if (!root) throw new Error(missingName ? folderGoneMsg(missingName) : "Necesito permiso para escribir en la carpeta.");
  const res = await fetch(new URL(prog.zip, APP_URL), { signal });
  if (!res.ok) throw new Error(`No se pudo descargar stable-diffusion.cpp (HTTP ${res.status}).`);
  const total = Number(res.headers.get("content-length")) || prog.size;
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress?.({ loaded, total, file: "stable-diffusion.cpp" });
  }
  const zip = new Uint8Array(loaded);
  let o = 0;
  for (const c of chunks) { zip.set(c, o); o += c.byteLength; }

  // En Windows, Chrome no deja que una web cree .exe ni .dll. Se guarda el zip oficial y el lanzador
  // («Iniciar AI Image.bat») lo descomprime la primera vez con tar, que viene con Windows.
  let extracted = false;
  if (platform() !== "win") {
    try {
      const { unzipSync } = await import("../vendor/fflate/fflate.js");
      const files = unzipSync(zip);
      const names = Object.keys(files).filter((n) => !n.endsWith("/"));
      let i = 0;
      for (const name of names) {
        if (signal?.aborted) throw Object.assign(new Error("Cancelado"), { name: "AbortError" });
        const parts = name.split("/");
        const dir = await dirAt(root, parts.slice(0, -1));
        const fh = await dir.getFileHandle(parts.at(-1), { create: true });
        const w = await fh.createWritable();
        await w.write(files[name]);
        await w.close();
        onProgress?.({ loaded: total, total, file: `Instalando ${++i}/${names.length}` });
      }
      extracted = true;
    } catch (err) {
      if (err?.name === "AbortError") throw err;
      // Este navegador no deja crear algún archivo: el lanzador descomprimirá el zip
    }
  }
  if (!extracted) {
    const fh = await root.getFileHandle(PROGRAM_ZIP, { create: true });
    const w = await fh.createWritable();
    await w.write(zip);
    await w.close();
  }
  await writeText(root, ".ai-image-sdcpp-version", SD_VERSION + "\n");
  await prepareFolder(root);
  if (!(await hasProgram(root))) throw new Error("No se pudo guardar stable-diffusion.cpp en la carpeta.");
}

export async function forgetFolder() { try { await kv("readwrite", (s) => s.delete("sdcpp")); } catch {} }

async function dirAt(root, parts, create = true) {
  let d = root;
  for (const p of parts) d = await d.getDirectoryHandle(p, { create });
  return d;
}

/** Crea models/<categoría> y la configuración local del lanzador oficial (start-server.bat/.sh).
 *  Si ya existe (quizá editada por ti), no se pisa: solo se añade lo que falta. */
async function prepareFolder(root) {
  for (const c of ["diffusion_models", "text_encoders", "vae", "upscale_models"]) await dirAt(root, ["models", c]);
  const args = serverArgs();
  const note = `Creado por AI Image Local (${ORIGIN}): deja que la web use este motor.`;
  // Configuraciones escritas por versiones anteriores no llevan la carpeta de escaladores: se añade
  // esa opción sola, sin tocar lo demás (ni lo que hayas cambiado tú).
  const hiresArg = `--hires-upscalers-dir ${UPSCALERS_DIR}`;
  await upsert(root, "start-server.local.bat", (old) =>
    old == null ? `@echo off\r\nrem ${note}\r\nset "COMMANDLINE_ARGS=${args}"\r\n`
      : !old.includes(`--cors-origins ${ORIGIN}`)
        ? old.replace(/\s*$/, "") + `\r\nrem ${note}\r\nset "COMMANDLINE_ARGS=%COMMANDLINE_ARGS% ${args}"\r\n`
      : !old.includes("--hires-upscalers-dir")
        ? old.replace(/\s*$/, "") + `\r\nrem Mejorar calidad: carpeta de escaladores\r\nset "COMMANDLINE_ARGS=%COMMANDLINE_ARGS% ${hiresArg}"\r\n`
      : null);
  await upsert(root, "start-server.local.sh", (old) =>
    old == null ? `# ${note}\nCOMMANDLINE_ARGS="${args}"\n`
      : !old.includes(`--cors-origins ${ORIGIN}`)
        ? old.replace(/\s*$/, "") + `\n# ${note}\nCOMMANDLINE_ARGS="$COMMANDLINE_ARGS ${args}"\n`
      : !old.includes("--hires-upscalers-dir")
        ? old.replace(/\s*$/, "") + `\n# Mejorar calidad: carpeta de escaladores\nCOMMANDLINE_ARGS="$COMMANDLINE_ARGS ${hiresArg}"\n`
      : null);
  // Lanzador de un doble clic: arranca el motor y abre la web
  await writeText(root, "Iniciar AI Image.bat", [
    "@echo off",
    "title AI Image Local - motor (deja esta ventana abierta)",
    'cd /d "%~dp0"',
    `if not exist "sd-server.exe" if exist "${PROGRAM_ZIP}" (`,
    "  echo Descomprimiendo stable-diffusion.cpp ^(solo la primera vez^)...",
    `  tar -xf "${PROGRAM_ZIP}"`,
    `  if not exist "sd-server.exe" powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -Force -LiteralPath '${PROGRAM_ZIP}' -DestinationPath '.'"`,
    ")",
    'if not exist "sd-server.exe" (',
    "  echo No encuentro sd-server.exe. Vuelve a la web y pulsa ^\"Instalarlo todo^\".",
    "  pause",
    "  exit /b 1",
    ")",
    `start "" "${APP_URL}"`,
    "call start-server.bat",
    "echo.",
    "echo El motor se ha detenido.",
    "pause",
  ].join("\r\n") + "\r\n");
  await writeText(root, "iniciar-ai-image.sh",
    `#!/bin/sh\n# Arranca el motor de AI Image Local y abre la web. Uso: sh iniciar-ai-image.sh\n` +
    `cd "$(dirname "$0")"\n` +
    `if [ ! -f sd-server ] && [ -f ${PROGRAM_ZIP} ]; then unzip -oq ${PROGRAM_ZIP} 2>/dev/null || python3 -m zipfile -e ${PROGRAM_ZIP} .; fi\n` +
    `chmod +x sd-server sd-cli start-server.sh 2>/dev/null\n` +
    `xattr -dr com.apple.quarantine . 2>/dev/null\n(sleep 3; xdg-open "${APP_URL}" 2>/dev/null || open "${APP_URL}" 2>/dev/null) &\n` +
    `exec sh ./start-server.sh\n`);
}

async function upsert(root, name, fn) {
  let old = null;
  try { old = await (await (await root.getFileHandle(name)).getFile()).text(); } catch {}
  const text = fn(old);
  if (text != null) await writeText(root, name, text);
}

async function writeText(root, name, text) {
  const fh = await root.getFileHandle(name, { create: true });
  const w = await fh.createWritable();
  await w.write(text);
  await w.close();
}

export const UPSCALERS_DIR = "models/upscale_models";
export const serverArgs = () => `--cors-origins ${ORIGIN} --offload-to-cpu --diffusion-fa --hires-upscalers-dir ${UPSCALERS_DIR}`;

/** Qué archivos de un modelo están ya en la carpeta. */
async function folderFiles(root, id) {
  const out = {};
  for (const [slot, s] of Object.entries(MODELS[id].slots)) {
    const f = FILES[s.file];
    const parts = ("models/" + f.rel).split("/");
    let size = 0;
    try { size = (await (await (await dirAt(root, parts.slice(0, -1), false)).getFileHandle(parts.at(-1))).getFile()).size; } catch {}
    out[slot] = { ...f, have: Math.min(size, f.size), complete: size === f.size };
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Estado de cada modelo grande
// ---------------------------------------------------------------------------------------------

/** Para un modelo: qué archivo usar en cada pieza (de la lista del servidor o de la carpeta). */
function pickFromServer(id, serverFiles) {
  const sel = {};
  for (const [slot, s] of Object.entries(MODELS[id].slots)) {
    const ours = serverFiles.find((f) => f.id === FILES[s.file].rel || f.id.endsWith("/" + FILES[s.file].rel));
    const alike = serverFiles.filter((f) => f.category === s.cat && s.match(f.name || f.id));
    const pref = MODELS[id].prefer?.[slot];
    const f = ours || (pref && alike.find((x) => pref.test(x.name || x.id))) || alike[0];
    if (f) sel[slot] = f.id;
  }
  return sel;
}

/** Estado combinado: programa + carpeta + archivos. */
export async function modelState(id, detected) {
  const m = MODELS[id];
  const total = totalSize(id);
  const root = await folderAccess(false);
  const folder = root ? await folderFiles(root, id) : null;
  const server = detected?.state === "ok" ? pickFromServer(id, detected.files) : null;
  const slots = Object.keys(m.slots);
  const serverReady = !!server && slots.every((s) => server[s]);
  let have = 0;
  if (folder) {
    const seen = new Set();
    for (const f of Object.values(folder)) if (!seen.has(f.rel)) { seen.add(f.rel); have += f.have; }
  }
  const folderReady = !!folder && Object.values(folder).every((f) => f.complete);
  return {
    program: root ? await hasProgram(root) : null,
    total, have, folder, server, serverReady, folderReady,
    missing: serverReady || folderReady ? 0 : total - have,
    hasFolder: !!(await savedFolder()), folderGranted: !!root, folderMissing: missingName,
  };
}

// ---------------------------------------------------------------------------------------------
// Descarga a la carpeta (reanudable)
// ---------------------------------------------------------------------------------------------

/** Lo que falta por bajar para varios modelos, en orden. Los archivos compartidos (el T5, los VAE,
 *  el mmproj…) se cuentan solo en el primer modelo que los necesita, así que las cifras suman bien. */
export async function plan(ids) {
  const root = await folderAccess(false);
  const seen = new Set();
  const items = [];
  for (const id of ids) {
    const files = root ? await folderFiles(root, id)
      : Object.fromEntries(Object.entries(MODELS[id].slots).map(([k, s]) => [k, { ...FILES[s.file], have: 0, complete: false }]));
    let size = 0, missing = 0;
    for (const f of Object.values(files)) {
      if (seen.has(f.rel)) continue;
      seen.add(f.rel);
      size += f.size;
      missing += f.size - f.have;
    }
    items.push({ id, size, missing });
  }
  return items;
}

const abortErr = () => Object.assign(new Error("Descarga en pausa"), { name: "AbortError" });
const fatal = (msg) => Object.assign(new Error(msg), { fatal: true });
// Esperas entre reintentos, en segundos. Se vuelve a empezar la cuenta cada vez que hay avance, así
// que un archivo de 13 GB puede cortarse muchas veces y seguir: lo que para es no avanzar nada.
const RETRY_WAITS = [5, 15, 30, 60, 90, 120, 180, 300];

function waitFor(s, signal) {
  return new Promise((res, rej) => {
    const t = setTimeout(res, s * 1000);
    signal?.addEventListener("abort", () => { clearTimeout(t); rej(abortErr()); }, { once: true });
  });
}

/** Baja un archivo a su sitio de la carpeta, continuando lo que ya haya. Aguanta cortes de conexión
 *  y el límite de Hugging Face para descargas sin cuenta (HTTP 429): espera y sigue desde el byte
 *  en el que iba, en vez de darlo por fallido a la primera como hacía antes. */
export async function downloadFile(fh, f, { signal, onBytes, onWait } = {}) {
  const name = f.rel.split("/").pop();
  let attempt = 0;
  for (;;) {
    if (signal?.aborted) throw abortErr();
    let start = (await fh.getFile()).size;
    if (start === f.size) return;
    if (start > f.size) start = 0;
    let reason = "", retryAfter = 0, progressed = false;
    try {
      const res = await fetch(f.url, { signal, headers: start ? { Range: `bytes=${start}-` } : undefined });
      if (res.status === 401 || res.status === 403)
        throw fatal(`Hugging Face no deja descargar ${name} sin cuenta. Descárgalo desde ${f.url} y ponlo en models/${f.rel}.`);
      if (res.status === 404) throw fatal(`${name} ya no está en Hugging Face (error 404).`);
      if (res.status === 416 && start > 0) { start = 0; reason = "el servidor no aceptó continuar; empieza de nuevo"; }
      else if (!res.ok) {
        reason = res.status === 429 ? "Hugging Face pide esperar un poco (demasiadas descargas seguidas sin cuenta)"
          : `el servidor respondió ${res.status}`;
        retryAfter = Number(res.headers.get("retry-after")) || 0;
        res.body?.cancel().catch(() => {});
      } else {
        if (start && res.status !== 206) start = 0;
        const w = await fh.createWritable({ keepExistingData: start > 0 });
        if (start) await w.seek(start);
        let loaded = start;
        const reader = res.body.getReader();
        try {
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            await w.write(value);
            loaded += value.byteLength;
            progressed = true;
            onBytes?.(loaded);
          }
        } finally {
          await w.close().catch(() => {}); // lo descargado se guarda aunque se corte
        }
        if (loaded >= f.size) return;
        reason = "se cortó la conexión";
      }
    } catch (e) {
      if (e.fatal) throw e;
      if (e.name === "AbortError" || signal?.aborted) throw abortErr();
      if (e.name === "QuotaExceededError") throw fatal(`No queda espacio en el disco para ${name}.`);
      if (e.name === "NotFoundError") throw fatal(`La carpeta donde se estaba guardando ${name} ha desaparecido (¿se movió o se borró?). Elígela otra vez y la descarga sigue.`);
      if (e.name === "NotAllowedError" || e.name === "SecurityError") throw fatal(`El navegador ya no deja escribir en la carpeta (${e.message}). Vuelve a darle permiso.`);
      reason = `se perdió la conexión (${e.message || e})`;
    }
    if (progressed) attempt = 0;
    if (attempt >= RETRY_WAITS.length)
      throw new Error(`No se pudo descargar ${name}: ${reason}. Vuelve a pulsar y seguirá desde donde se quedó.`);
    const wait = Math.min(600, Math.max(retryAfter, RETRY_WAITS[attempt++]));
    onWait?.({ file: name, reason, wait, attempt });
    await waitFor(wait, signal);
  }
}

export async function downloadModel(id, { onProgress, signal } = {}) {
  const root = await folderAccess(true);
  if (!root) throw fatal(missingName ? folderGoneMsg(missingName) : "Necesito permiso para escribir en la carpeta de stable-diffusion.cpp.");
  await prepareFolder(root);
  const files = await folderFiles(root, id);
  const list = [...new Map(Object.values(files).map((f) => [f.rel, f])).values()];
  const total = list.reduce((a, f) => a + f.size, 0);
  let base = list.reduce((a, f) => a + (f.complete ? f.size : 0), 0);
  let t0 = performance.now(), b0 = base, speed = 0;
  for (const f of list) {
    if (f.complete) continue;
    if (signal?.aborted) throw abortErr();
    const parts = ("models/" + f.rel).split("/");
    const dir = await dirAt(root, parts.slice(0, -1));
    const fh = await dir.getFileHandle(parts.at(-1), { create: true });
    const file = f.rel.split("/").pop();
    let last = f.have || 0;
    await downloadFile(fh, f, {
      signal,
      onBytes: (loaded) => {
        last = loaded;
        const now = performance.now(), cur = base + loaded;
        if (now - t0 > 800) { speed = ((cur - b0) / (now - t0)) * 1000; t0 = now; b0 = cur; }
        onProgress?.({ loaded: cur, total, file, speed });
      },
      onWait: (w) => onProgress?.({ loaded: base + last, total, file, speed: 0, wait: w.wait, reason: w.reason }),
    });
    base += f.size;
  }
  try { await api("/sdcpp/v1/models/refresh", { method: "POST", timeout: 15000 }); } catch {}
}

/* Escalador para «mejorar calidad» */

/** Si está en la carpeta y si el motor lo ve. Para verlo, el motor tiene que arrancar con la carpeta
 *  de escaladores (--hires-upscalers-dir), que las configuraciones antiguas no traían. */
export async function upscalerState() {
  const f = FILES.upscaler;
  const out = { size: f.size, have: 0, file: false, server: false, name: null };
  const root = await folderAccess(false);
  if (root) {
    try {
      const parts = ("models/" + f.rel).split("/");
      const fh = await (await dirAt(root, parts.slice(0, -1), false)).getFileHandle(parts.at(-1));
      out.have = (await fh.getFile()).size;
      out.file = out.have === f.size;
    } catch {}
  }
  try {
    const cap = await api("/sdcpp/v1/capabilities", { timeout: 5000 });
    const ups = (cap.upscalers || []).filter((u) => u.model);
    const u = ups.find((x) => /ultrasharp/i.test(x.name)) || ups[0];
    out.server = true;
    out.name = u?.name || null;
  } catch {}
  return out;
}

export async function downloadUpscaler({ signal, onProgress } = {}) {
  const root = await folderAccess(true);
  if (!root) throw fatal(missingName ? folderGoneMsg(missingName) : "Necesito permiso para escribir en la carpeta.");
  await prepareFolder(root);
  const f = FILES.upscaler;
  const parts = ("models/" + f.rel).split("/");
  const fh = await (await dirAt(root, parts.slice(0, -1))).getFileHandle(parts.at(-1), { create: true });
  const file = parts.at(-1);
  let last = 0;
  await downloadFile(fh, f, {
    signal,
    onBytes: (loaded) => { last = loaded; onProgress?.({ loaded, total: f.size, file }); },
    onWait: (w) => onProgress?.({ loaded: last, total: f.size, file, wait: w.wait, reason: w.reason }),
  });
}

// ---------------------------------------------------------------------------------------------
// Generar y editar
// ---------------------------------------------------------------------------------------------

const toDataUrl = (blob) => new Promise((res, rej) => {
  const r = new FileReader();
  r.onload = () => res(r.result);
  r.onerror = () => rej(r.error);
  r.readAsDataURL(blob);
});

const STAGES = {
  queued: "En cola…", waiting: "Esperando al motor…", preparing: "Cargando el modelo en tu equipo… (la primera vez tarda)",
  conditioning: "Procesando el prompt…", sampling: "Generando", vae_encode: "Analizando la imagen…",
  vae_decode: "Decodificando la imagen…", encoding: "Guardando la imagen…", upscaling: "Ampliando…",
};

export async function run(id, { prompt, negative, width, height, steps, seed, guidance, strength, reference, mask, hires, improve, signal, onEvent, detected }) {
  const m = MODELS[id];
  const files = detected?.files || (await detect()).files || [];
  const models = pickFromServer(id, files);
  const missing = Object.keys(m.slots).filter((s) => !models[s]);
  if (missing.length) throw new Error(`stable-diffusion.cpp no encuentra todos los archivos del modelo (falta: ${missing.join(", ")}). Descárgalos desde la web o pulsa «Actualizar».`);

  let recipe = m.recipe;
  if (m.recipe === "qwen-image-edit") {
    const n = models.diffusion_model;
    if (/2511/.test(n)) recipe = "qwen-image-edit-2511";
    else if (/2509/.test(n)) recipe = "qwen-image-edit-2509";
  }

  // Kontext y Qwen reciben la imagen como referencia de una instrucción; Chroma la recibe como
  // punto de partida que repinta (img2img), y ahí la fuerza es lo que decide cuánto cambia.
  const img2img = m.editMode === "img2img";
  const refUrl = reference ? await toDataUrl(reference) : null;
  // La máscara siempre viaja con init_image, porque sd-server la rechaza sin él. En los modelos de
  // instrucciones la imagen va además como referencia, que es lo que lee la orden, y la fuerza se
  // fija en 1 para que la zona pintada se rehaga entera: quien limita el cambio es la máscara.
  const withInit = refUrl && (img2img || mask);
  // «Mejorar esta imagen»: la imagen entra como punto de partida casi sin tocar (fuerza muy baja) y
  // todo el trabajo lo hace la segunda pasada a más resolución.
  const improveUrl = improve ? await toDataUrl(improve) : null;
  const body = {
    prompt,
    negative_prompt: negative || "",
    width, height,
    seed,
    ref_images: refUrl && !img2img && !improveUrl ? [refUrl] : [],
    ...(improveUrl ? { init_image: improveUrl, strength: 0.12 }
      : withInit ? { init_image: refUrl, strength: img2img ? strength : 1 } : {}),
    ...(mask && !improveUrl ? { mask_image: mask } : {}),
    sample_params: { sample_steps: steps, guidance: { [m.cfgKey || "distilled_guidance"]: guidance } },
    model: { recipe, models },
    output_format: "png",
  };
  // Segunda pasada («hires fix»): se amplía con el escalador y el mismo modelo repasa la imagen a
  // más resolución, que es donde aparecen el detalle fino de piel, pelo, ojos o texto.
  if (hires) {
    body.hires = {
      enabled: true,
      upscaler: hires.upscaler || "Lanczos",
      scale: hires.scale,
      steps: hires.steps,
      denoising_strength: hires.strength,
      upscale_tile_size: 192,
    };
  }
  onEvent?.({ text: "Enviando el trabajo a stable-diffusion.cpp…", fraction: null });
  const job = await api("/sdcpp/v1/img_gen", { method: "POST", body, timeout: 60000 });
  const jobId = job.id;
  const cancel = () => api(`/sdcpp/v1/jobs/${jobId}/cancel`, { method: "POST" }).catch(() => {});
  signal?.addEventListener("abort", cancel, { once: true });

  for (;;) {
    await new Promise((r) => setTimeout(r, 700));
    let j;
    try { j = await api(`/sdcpp/v1/jobs/${jobId}`, { timeout: 15000 }); }
    catch (e) { if (signal?.aborted) throw abort(); continue; }
    if (j.status === "completed") {
      const b64 = j.result?.images?.[0]?.b64_json;
      if (!b64) throw new Error("El motor terminó sin devolver imagen.");
      const blob = await (await fetch("data:image/png;base64," + b64)).blob();
      const bmp = await createImageBitmap(blob);
      const out = { blob, width: bmp.width, height: bmp.height, seed, steps };
      bmp.close();
      return out;
    }
    if (j.status === "failed") throw new Error(j.error?.message || "El motor no pudo generar la imagen.");
    if (j.status === "cancelled") throw abort();
    const p = j.progress || {};
    let text = STAGES[p.stage] || p.stage || "Trabajando…";
    let fraction = null;
    if (p.stage === "sampling" && p.total) { text = `Generando · paso ${p.completed} de ${p.total}`; fraction = p.completed / p.total; }
    if (j.status === "queued" && j.queue_position > 0) text = `En cola (posición ${j.queue_position})`;
    onEvent?.({ text, fraction, stage: p.stage });
  }
}

const abort = () => Object.assign(new Error("Cancelado"), { name: "AbortError" });
