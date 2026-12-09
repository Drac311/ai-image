/* AI Image Local: interfaz. Todo se ejecuta en el navegador (ver engine.js).
 * El historial se guarda en IndexedDB; el modelo, en el almacenamiento privado (OPFS). */
const DEMO = new URLSearchParams(location.search).has("demo");
const E = await import(DEMO ? "./engine-demo.js" : "./engine.js");

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- almacenamiento
const store = {
  get(key, fallback) {
    try { const v = localStorage.getItem("aiimg:" + key); return v === null ? fallback : JSON.parse(v); }
    catch { return fallback; }
  },
  set(key, value) { try { localStorage.setItem("aiimg:" + key, JSON.stringify(value)); } catch {} },
};

const db = {
  _p: null,
  open() {
    this._p ??= new Promise((resolve, reject) => {
      if (!("indexedDB" in window)) return reject(new Error("IndexedDB no disponible"));
      const req = indexedDB.open("ai-image-local", 1);
      req.onupgradeneeded = () => req.result.createObjectStore("history", { keyPath: "id" });
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    return this._p;
  },
  async tx(mode, fn) {
    const conn = await this.open();
    return new Promise((resolve, reject) => {
      const t = conn.transaction("history", mode);
      const req = fn(t.objectStore("history"));
      t.oncomplete = () => resolve(req && req.result);
      t.onerror = () => reject(t.error);
    });
  },
  all() { return this.tx("readonly", (s) => s.getAll()); },
  put(item) { return this.tx("readwrite", (s) => s.put(item)); },
  del(id) { return this.tx("readwrite", (s) => s.delete(id)); },
  clear() { return this.tx("readwrite", (s) => s.clear()); },
};

// ---------------------------------------------------------------- datos
const EXAMPLES = {
  generate: [
    "Retrato de una anciana pescadora, luz de ventana, fotografía de 35 mm",
    "Ciudad flotante entre nubes al amanecer, ilustración detallada",
    "Taza de café humeante sobre una mesa de madera, foto de producto",
    "Cartel minimalista que dice \"VERANO\", tipografía grande, colores cálidos",
  ],
  edit: [
    "Cambia el fondo por una playa al atardecer",
    "Conviértelo en una acuarela suave",
    "Ponle gafas de sol y una chaqueta de cuero",
    "Haz que sea de noche con luces de neón",
  ],
};

const SIZES = [
  [512, 512, "Cuadrado"], [768, 768, "Cuadrado"], [1024, 1024, "Cuadrado"],
  [768, 1024, "Retrato 3:4"], [1024, 768, "Paisaje 4:3"],
  [576, 1024, "Vertical 9:16"], [1024, 576, "Panorámico 16:9"],
];

const state = {
  support: null,
  model: null,               // resultado de scanModel()
  downloading: null,         // AbortController
  mode: store.get("mode", "generate"),
  input: null,               // { blob, url, name, w, h }
  job: null,
  current: null,
  history: [],
  thumbUrls: new Map(),
  resultUrl: null,
  beforeUrl: null,
};

// ---------------------------------------------------------------- arranque
async function init() {
  bind();
  applyMode();
  $("stepsOut").textContent = $("steps").value = store.get("steps", 4);
  const canTranslate = "Translator" in self;
  $("translateRow").hidden = !canTranslate;
  $("translateHint").hidden = canTranslate;
  $("translate").checked = canTranslate && store.get("translate", true);
  loadHistory();

  state.support = await E.checkSupport();
  renderSupport();
  fillSizes();
  await refreshModel();
  refreshView();
}

function renderSupport() {
  const s = state.support;
  $("gpuDot").className = "dot " + (s.webgpu && !s.reason ? "ok" : "bad");
  if (s.webgpu) {
    $("gpuText").textContent = `WebGPU · ${s.adapter}` + (s.threads > 1 ? ` · ${s.threads} hilos` : "");
    $("gpuPill").title = `shader-f16: ${s.f16 ? "sí" : "no"} · tamaño máximo ${Math.floor(Math.sqrt(s.maxArea))}² px · ` +
      (s.threads > 1 ? "multihilo activo" : "un solo hilo de CPU");
  } else {
    $("gpuText").textContent = "Sin WebGPU";
  }
  $("modelQuant").textContent = s.mobile ? "INT4" : "INT8";
  if (s.reason) {
    const msgs = {
      nowebgpu: ["Tu navegador no tiene WebGPU", "Este modelo necesita WebGPU para usar tu tarjeta gráfica desde la web."],
      noadapter: ["No se ha podido acceder a la GPU", "El navegador tiene WebGPU, pero no ha dado acceso a una GPU (puede estar bloqueada o ser solo por software)."],
      smallgpu: ["Tu GPU no admite el tamaño mínimo", "Los límites de memoria de WebGPU en este equipo son demasiado pequeños para el modelo."],
      noopfs: ["Tu navegador no puede guardar el modelo", "Hace falta el almacenamiento privado de archivos (OPFS) para conservar los 5 GB del modelo."],
    };
    const [t, p] = msgs[s.reason];
    $("unsTitle").textContent = t;
    $("unsText").textContent = p;
  }
}

function fillSizes() {
  const sel = $("size");
  const max = state.support?.maxArea || 1024 * 1024;
  sel.innerHTML = "";
  for (const [w, h, label] of SIZES) {
    if (w * h > max) continue;
    const o = document.createElement("option");
    o.value = `${w}x${h}`;
    o.textContent = `${label} · ${w}×${h}${w * h >= 1024 * 1024 ? " (más lento)" : ""}`;
    sel.appendChild(o);
  }
  if (!sel.options.length) {
    const side = Math.max(256, Math.floor(Math.sqrt(max) / 16) * 16);
    sel.innerHTML = `<option value="${side}x${side}">Cuadrado · ${side}×${side}</option>`;
  }
  sel.value = store.get("size", state.support?.mobile ? "512x512" : "768x768");
  if (!sel.value) sel.selectedIndex = Math.min(1, sel.options.length - 1);
}

// ---------------------------------------------------------------- modelo: detección y descarga
async function refreshModel() {
  try { state.model = await E.scanModel(); }
  catch { state.model = { status: "missing", bytes: 0, total: E.TOTAL_BYTES }; }
  renderModel();
}

function renderModel(progress) {
  const m = state.model || { status: "missing", bytes: 0, total: E.TOTAL_BYTES };
  const st = $("modelStatus"), btn = $("dlBtn");
  const dling = !!state.downloading;
  $("modelDot").className = "dot " + (m.status === "ready" ? "ok" : dling || m.status === "partial" ? "busy" : "bad");
  $("needSize").textContent = E.fmtBytes(m.total);

  if (dling) {
    const p = progress || { loaded: m.bytes, total: m.total };
    st.textContent = "Descargando el modelo…";
    $("dlBox").hidden = false;
    $("dlBar").style.width = `${(p.loaded / p.total) * 100}%`;
    $("dlText").textContent = `${E.fmtBytes(p.loaded)} de ${E.fmtBytes(p.total)} · ${Math.floor((p.loaded / p.total) * 100)}%`;
    $("dlSpeed").textContent = p.speed > 0 ? `${E.fmtBytes(p.speed)}/s · ${fmtTime((p.total - p.loaded) / p.speed)}` : "";
    btn.hidden = false;
    btn.textContent = "Pausar";
    $("delModel").hidden = true;
  } else if (m.status === "ready") {
    st.textContent = `Descargado · ${E.fmtBytes(m.total)} en este navegador`;
    $("dlBox").hidden = true;
    btn.hidden = true;
    $("delModel").hidden = false;
  } else if (m.status === "partial") {
    st.textContent = `Descarga a medias · ${E.fmtBytes(m.bytes)} de ${E.fmtBytes(m.total)}`;
    $("dlBox").hidden = false;
    $("dlBar").style.width = `${(m.bytes / m.total) * 100}%`;
    $("dlText").textContent = "Continúa desde donde se quedó";
    $("dlSpeed").textContent = "";
    btn.hidden = false;
    btn.textContent = "Continuar descarga";
    $("delModel").hidden = false;
  } else {
    st.textContent = `No descargado · ${E.fmtBytes(m.total)}`;
    $("dlBox").hidden = true;
    btn.hidden = false;
    btn.textContent = `Descargar modelo (${E.fmtBytes(m.total)})`;
    $("delModel").hidden = true;
  }
  // Aviso si el navegador da poco espacio a esta web (incógnito, Brave, Safari…)
  const warn = $("modelWarn");
  if (m.lowQuota && m.status !== "ready" && !dling && E.storageAdvice) {
    warn.textContent = `Este navegador solo deja guardar ${E.fmtBytes(Math.max(0, m.quota - (m.usage || 0)))} para esta web, ` +
      `y el modelo necesita ${E.fmtBytes(m.total)}. No depende de tu disco. ${E.storageAdvice()}`;
    warn.hidden = false;
  } else warn.hidden = true;
  btn.disabled = !!state.support?.reason || !!state.job;
  $("needDl").textContent = dling ? "Descargando…" : m.status === "partial" ? "Continuar descarga" : `Descargar modelo (${E.fmtBytes(m.total)})`;
  $("needDl").disabled = btn.disabled || dling;
  updateRunState();
}

/** Descarga el modelo. Devuelve true si terminó. */
async function download() {
  if (state.downloading) return false;
  showError("");
  const ctrl = new AbortController();
  state.downloading = ctrl;
  renderModel();
  refreshView();
  try {
    const { persisted } = await E.downloadModel({ signal: ctrl.signal, onProgress: (p) => renderModel(p) });
    state.downloading = null;
    await refreshModel();
    toast(persisted ? "Modelo descargado y guardado." : "Modelo descargado. El navegador podría borrarlo si se queda sin espacio.");
    return state.model.status === "ready";
  } catch (err) {
    state.downloading = null;
    await refreshModel();
    if (err.name === "AbortError" || ctrl.signal.aborted) toast("Descarga en pausa. Puedes continuarla cuando quieras.");
    else showError("No se pudo descargar el modelo: " + (err.message || err) +
      (err.quota ? "" : " Comprueba tu conexión y vuelve a intentarlo: la descarga continúa donde se quedó."));
    return false;
  } finally {
    refreshView();
  }
}

function toggleDownload() {
  if (state.downloading) state.downloading.abort();
  else download();
}

async function removeModel() {
  const ok = await confirmDialog("¿Borrar el modelo del navegador?",
    `Se liberarán ${E.fmtBytes(state.model?.bytes)}. Para volver a usarlo tendrás que descargarlo otra vez.`, "Borrar modelo");
  if (!ok) return;
  await E.deleteModel();
  await refreshModel();
  refreshView();
  toast("Modelo borrado del navegador.");
}

// ---------------------------------------------------------------- modo
function setMode(mode) {
  state.mode = mode;
  store.set("mode", mode);
  applyMode();
}

function applyMode() {
  const edit = state.mode === "edit";
  $("tabGen").setAttribute("aria-selected", String(!edit));
  $("tabEdit").setAttribute("aria-selected", String(edit));
  $("inputBlock").hidden = !edit;
  $("promptLabel").textContent = edit ? "¿Qué quieres cambiar?" : "Describe la imagen";
  $("prompt").placeholder = edit
    ? "Cambia el cielo por una tormenta eléctrica, deja a la persona igual"
    : "Un faro en un acantilado al atardecer, fotografía analógica, grano fino";
  $("runBtn").textContent = edit ? "Editar imagen" : "Generar imagen";
  $("emptyTitle").textContent = edit ? "Sube una imagen y di qué cambiar" : "Tu primera imagen aparecerá aquí";
  $("emptyText").textContent = edit
    ? "Arrástrala al panel, pégala con Ctrl+V o usa «Editar esta imagen» en un resultado."
    : "Escribe lo que quieres y pulsa Generar.";
  renderChips();
  updateRunState();
}

function renderChips() {
  const wrap = $("chips");
  wrap.innerHTML = "";
  for (const text of EXAMPLES[state.mode]) {
    const c = document.createElement("button");
    c.type = "button";
    c.className = "chip";
    c.textContent = text.length > 34 ? text.slice(0, 32) + "…" : text;
    c.title = text;
    c.addEventListener("click", () => { $("prompt").value = text; $("prompt").focus(); updateRunState(); });
    wrap.appendChild(c);
  }
}

function updateRunState() {
  const busy = !!state.job;
  let hint = "Ctrl + Enter para lanzar";
  if (state.support?.reason) hint = "Este navegador no es compatible";
  else if (state.downloading) hint = "Espera a que termine la descarga";
  else if (state.model && state.model.status !== "ready") hint = "Primero se descargará el modelo";
  else if (state.mode === "edit" && !state.input) hint = "Sube la imagen que quieres editar";
  else if (!$("prompt").value.trim()) hint = state.mode === "edit" ? "Escribe qué quieres cambiar" : "Escribe una descripción";
  $("formHint").textContent = busy ? "Trabajando…" : hint;
  $("runBtn").disabled = busy || !!state.support?.reason || !!state.downloading;
  $("cancelBtn").hidden = !busy;
}

// ---------------------------------------------------------------- imagen de entrada
async function setInput(blob, name = "imagen") {
  if (!blob || !blob.type.startsWith("image/")) { toast("Ese archivo no es una imagen."); return; }
  if (blob.size > 30 * 1024 * 1024) { toast("La imagen supera 30 MB."); return; }
  const url = URL.createObjectURL(blob);
  const dims = await new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve({ w: img.naturalWidth, h: img.naturalHeight });
    img.onerror = () => resolve(null);
    img.src = url;
  });
  if (!dims) { URL.revokeObjectURL(url); toast("No se pudo leer la imagen."); return; }
  clearInput(true);
  state.input = { blob, url, name, ...dims };
  $("inputImg").src = url;
  const kb = blob.size / 1024;
  $("inputMeta").textContent = `${dims.w}×${dims.h} · ${kb < 1024 ? Math.round(kb) + " KB" : (kb / 1024).toFixed(1) + " MB"}`;
  // Recuadro del recorte cuadrado central que usa el modelo
  const box = $("cropBox"), r = Math.min(dims.w, dims.h);
  box.style.left = `${((dims.w - r) / 2 / dims.w) * 100}%`;
  box.style.top = `${((dims.h - r) / 2 / dims.h) * 100}%`;
  box.style.width = `${(r / dims.w) * 100}%`;
  box.style.height = `${(r / dims.h) * 100}%`;
  box.hidden = dims.w === dims.h;
  $("dropEmpty").hidden = true;
  $("dropPreview").hidden = false;
  if (state.mode !== "edit") { setMode("edit"); toast("Cambiado a modo Editar."); }
  updateRunState();
}

function clearInput(silent) {
  if (state.input) URL.revokeObjectURL(state.input.url);
  state.input = null;
  $("file").value = "";
  $("inputImg").removeAttribute("src");
  $("dropEmpty").hidden = false;
  $("dropPreview").hidden = true;
  if (!silent) updateRunState();
}

// ---------------------------------------------------------------- vistas
const VIEWS = ["unsupported", "needModel", "empty", "progress", "result"];
const showView = (name) => { for (const v of VIEWS) $(v).hidden = v !== name; };

function refreshView() {
  updateRunState();
  if (state.job) return showView("progress");
  if (state.current) return showView("result");
  if (state.support?.reason) return showView("unsupported");
  if (state.model && state.model.status !== "ready") return showView("needModel");
  showView("empty");
}

function showError(msg) {
  $("error").textContent = msg;
  $("error").hidden = !msg;
}

// ---------------------------------------------------------------- ejecución
async function run() {
  if (state.job || state.downloading || state.support?.reason) return;
  showError("");
  const edit = state.mode === "edit";
  const prompt = $("prompt").value.trim();
  if (edit && !state.input) { toast("Sube la imagen que quieres editar."); $("drop").focus(); return; }
  if (!prompt) { toast(edit ? "Escribe qué quieres cambiar." : "Escribe una descripción."); $("prompt").focus(); return; }

  // Traducir al inglés (traductor integrado de Chrome, en el dispositivo). Se prepara ya,
  // mientras dura el clic del usuario, porque Chrome lo exige para descargar el idioma.
  const translating = $("translate").checked ? toEnglish(prompt).catch(() => null) : Promise.resolve(null);

  // Si el modelo no está descargado, se descarga primero
  if (state.model?.status !== "ready" && !(await download())) return;

  const [width, height] = $("size").value.split("x").map(Number);
  const steps = Number($("steps").value);
  const seedTxt = $("seed").value.trim();
  const seed = seedTxt === "" ? Math.floor(Math.random() * 2 ** 31) : Math.max(0, parseInt(seedTxt, 10) || 0);
  const reference = edit ? state.input.blob : null;
  const ctrl = new AbortController();
  state.job = { ctrl, steps, runStart: null, firstFraction: 0, t0: performance.now() };
  setProgress({ text: $("translate").checked ? "Traduciendo el prompt…" : "Preparando el modelo…", fraction: null });
  refreshView();
  renderModel();

  const english = await translating;
  const promptUsed = english && english.trim() && english.trim() !== prompt ? english.trim() : prompt;
  const meta = { mode: state.mode, prompt, promptUsed, width, height, steps, size: $("size").value, inputBlob: reference };

  try {
    const out = await E.run({ prompt: promptUsed, width, height, steps, seed, reference, signal: ctrl.signal, onEvent: onEngineEvent });
    const elapsed = (performance.now() - state.job.t0) / 1000;
    const item = {
      id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
      created: Date.now(), ...meta,
      seed: out.seed, width: out.width, height: out.height, elapsed: Math.round(elapsed * 10) / 10,
      blob: out.blob,
    };
    state.history.unshift(item);
    db.put(item).catch(() => toast("No se pudo guardar en el historial."));
    finishJob();
    showItem(item);
    $("seed").placeholder = `Aleatoria (última: ${out.seed})`;
  } catch (err) {
    const aborted = ctrl.signal.aborted || err?.name === "AbortError";
    finishJob();
    if (aborted) toast("Cancelado.");
    else { console.error(err); showError(friendlyError(err)); }
  }
}

// ---------------------------------------------------------------- traducción (Chrome, en el dispositivo)
let translators = {};
// Las APIs integradas a veces no responden (componente sin instalar): nunca esperar indefinidamente.
const within = (ms, p) => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error("timeout")), ms))]);
async function toEnglish(text) {
  try { return await within(90000, toEnglishInner(text)); }
  catch { toast("No se pudo traducir el prompt; se usa tal cual."); return null; }
}
async function toEnglishInner(text) {
  if (!("Translator" in self)) return null;
  let source = "es";
  if ("LanguageDetector" in self) {
    try {
      const det = await within(4000, LanguageDetector.create());
      const [top] = await within(4000, det.detect(text));
      if (top?.detectedLanguage === "en" && top.confidence > 0.5) return null; // ya está en inglés
      if (top?.detectedLanguage && top.detectedLanguage !== "und" && top.confidence > 0.5) source = top.detectedLanguage;
    } catch {}
  }
  const opts = { sourceLanguage: source, targetLanguage: "en" };
  const av = await within(5000, Translator.availability(opts));
  if (av === "unavailable") return null;
  translators[source] ??= Translator.create({
    ...opts,
    monitor(m) {
      m.addEventListener("downloadprogress", (e) => {
        if (state.job) setProgress({ text: `Descargando el traductor ${Math.round(e.loaded * 100)}%`, fraction: e.loaded });
      });
    },
  }).catch((e) => { delete translators[source]; throw e; });
  const tr = await translators[source];
  return await within(15000, tr.translate(text));
}

function friendlyError(err) {
  const msg = String(err?.message || err);
  if (/device.?lost|out of memory|OutOfMemory|allocation|createBuffer/i.test(msg))
    return "La GPU se quedó sin memoria. Prueba un tamaño más pequeño, cierra otras pestañas pesadas y vuelve a intentarlo.";
  if (/fetch|network|Load failed/i.test(msg))
    return "Falló una descarga (" + msg + "). Comprueba tu conexión y vuelve a intentarlo.";
  return "Algo falló al ejecutar el modelo: " + msg;
}

function onEngineEvent(ev) {
  const job = state.job;
  if (!job) return;
  const d = ev.detail || {};
  if (ev.stage === "warning") {
    if (d.code === "device-lost") showError("Se perdió el acceso a la GPU. Recarga la página y vuelve a intentarlo.");
    else if (d.code === "quota") showError(`Falta espacio de almacenamiento: hacen falta unos ${d.needGB} GB.`);
    return;
  }
  let text = E.describeEvent(ev);
  if (text === null) return;
  let fraction = E.progressFraction(ev);
  if (ev.stage === "denoise") {
    if (d.steps) job.steps = d.steps;
    else text = `Generando · paso ${d.step} de ${job.steps}`;
    fraction = d.steps ? d.step / d.steps : (d.step - 1 + (d.n ? d.i / d.n : 1)) / job.steps;
    if (job.runStart === null) { job.runStart = performance.now(); job.firstFraction = fraction; }
  }
  setProgress({ text, fraction, stage: ev.stage });
}

function setProgress({ text, fraction, stage }) {
  const job = state.job;
  const ring = $("progressPct").parentElement;
  const determinate = fraction != null && isFinite(fraction);
  ring.classList.toggle("indeterminate", !determinate);
  const pct = determinate ? Math.max(0, Math.min(100, Math.round(fraction * 100))) : 0;
  ring.style.setProperty("--p", pct);
  $("progressPct").textContent = determinate ? pct + "%" : "";
  $("progressBar").style.width = pct + "%";
  $("progressMsg").textContent = text;

  let eta = "";
  if (job && stage === "denoise" && job.runStart !== null && fraction > job.firstFraction) {
    const per = (performance.now() - job.runStart) / (fraction - job.firstFraction);
    eta = `Quedan ~${fmtTime(((1 - fraction) * per) / 1000)}`;
  } else if (stage && /weights|text-encoder|embeddings/.test(stage)) {
    eta = "La primera imagen de cada visita tarda más: hay que subir el modelo a la GPU.";
  }
  $("progressEta").textContent = eta;
}

function finishJob() {
  state.job = null;
  refreshView();
  renderModel();
}

function cancel() {
  if (!state.job) return;
  $("progressMsg").textContent = "Cancelando…";
  state.job.ctrl.abort();
}

// ---------------------------------------------------------------- resultado
function showItem(item) {
  state.current = item;
  if (state.resultUrl) URL.revokeObjectURL(state.resultUrl);
  if (state.beforeUrl) URL.revokeObjectURL(state.beforeUrl);
  state.resultUrl = URL.createObjectURL(item.blob);
  state.beforeUrl = item.inputBlob ? URL.createObjectURL(item.inputBlob) : null;

  $("resultImg").src = state.resultUrl;
  const hasBefore = !!state.beforeUrl;
  for (const id of ["beforeWrap", "compareRange", "splitLine", "tagBefore", "tagAfter"]) $(id).hidden = !hasBefore;
  if (hasBefore) {
    $("beforeImg").src = state.beforeUrl;
    $("beforeImg").classList.add("cover");
    $("compareRange").value = 50;
    $("frame").style.setProperty("--split", "50%");
  }
  const kind = item.mode === "edit" ? "Edición" : "Generación";
  const secs = item.elapsed ? ` · ${item.elapsed} s` : "";
  $("resultInfo").innerHTML =
    `<strong>${kind}</strong> · ${item.width}×${item.height} · ${item.steps} pasos · semilla ${item.seed}${secs}<br>` +
    `<span title="${escapeHtml(item.prompt)}">${escapeHtml(truncate(item.prompt, 120))}</span>` +
    (item.promptUsed && item.promptUsed !== item.prompt
      ? `<br><span class="muted" title="${escapeHtml(item.promptUsed)}">Enviado al modelo: ${escapeHtml(truncate(item.promptUsed, 120))}</span>` : "");
  $("downloadBtn").href = state.resultUrl;
  $("downloadBtn").download = `ai-image_${item.mode}_${item.seed}.png`;
  showError("");
  showView("result");
  renderHistory();
}

function reuse(item) {
  if (!item) return;
  setMode(item.mode || "generate");
  $("prompt").value = item.prompt;
  if (item.size && [...$("size").options].some((o) => o.value === item.size)) $("size").value = item.size;
  $("steps").value = item.steps;
  $("stepsOut").textContent = item.steps;
  $("seed").value = item.seed;
  if (item.inputBlob) setInput(item.inputBlob, "original.png");
  updateRunState();
  toast("Ajustes cargados, semilla incluida.");
}

function useAsInput(item) {
  if (!item) return;
  setInput(new File([item.blob], `resultado_${item.seed}.png`, { type: "image/png" }));
  setMode("edit");
  $("prompt").value = "";
  $("seed").value = "";
  $("prompt").focus();
  toast("Imagen lista para editar. Escribe qué quieres cambiar.");
}

// ---------------------------------------------------------------- historial
async function loadHistory() {
  try { state.history = ((await db.all()) || []).sort((a, b) => b.created - a.created); }
  catch { state.history = []; }
  renderHistory();
}

function renderHistory() {
  const wrap = $("history");
  const ids = new Set(state.history.map((i) => i.id));
  for (const [id, url] of state.thumbUrls) if (!ids.has(id)) { URL.revokeObjectURL(url); state.thumbUrls.delete(id); }
  wrap.innerHTML = "";
  $("histCount").textContent = state.history.length ? `(${state.history.length})` : "";
  $("clearHistory").hidden = !state.history.length;
  if (!state.history.length) {
    wrap.innerHTML = `<p class="history-empty">Las imágenes que crees se guardan aquí, solo en este navegador.</p>`;
    return;
  }
  for (const item of state.history) {
    let url = state.thumbUrls.get(item.id);
    if (!url) { url = URL.createObjectURL(item.blob); state.thumbUrls.set(item.id, url); }
    const el = document.createElement("div");
    el.className = "thumb" + (state.current?.id === item.id ? " active" : "");
    el.tabIndex = 0;
    el.setAttribute("role", "button");
    el.setAttribute("aria-label", "Ver: " + item.prompt);
    el.title = item.prompt;
    el.innerHTML =
      `<img src="${url}" alt="" loading="lazy">` +
      `<span class="tmodel">${item.mode === "edit" ? "Edición" : "Generada"}</span>` +
      `<button type="button" class="tdel" aria-label="Eliminar del historial" title="Eliminar">×</button>`;
    el.addEventListener("click", (e) => { if (!e.target.closest(".tdel") && !state.job) showItem(item); });
    el.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && !state.job) { e.preventDefault(); showItem(item); } });
    el.querySelector(".tdel").addEventListener("click", async () => {
      state.history = state.history.filter((i) => i.id !== item.id);
      try { await db.del(item.id); } catch {}
      if (state.current?.id === item.id) { state.current = null; refreshView(); }
      renderHistory();
    });
    wrap.appendChild(el);
  }
}

// ---------------------------------------------------------------- utilidades
function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
const truncate = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);
function fmtTime(sec) {
  if (!isFinite(sec)) return "";
  sec = Math.max(0, Math.round(sec));
  if (sec < 60) return `${sec} s`;
  if (sec < 3600) return `${Math.round(sec / 60)} min`;
  return `${Math.floor(sec / 3600)} h ${Math.round((sec % 3600) / 60)} min`;
}

let toastTimer;
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 3000);
}

function confirmDialog(title, text, yes) {
  const d = $("confirm");
  $("confirmTitle").textContent = title;
  $("confirmText").textContent = text;
  $("confirmYes").textContent = yes;
  d.returnValue = "";
  d.showModal();
  return new Promise((res) => d.addEventListener("close", () => res(d.returnValue === "ok"), { once: true }));
}

// ---------------------------------------------------------------- eventos
function bind() {
  $("form").addEventListener("submit", (e) => { e.preventDefault(); run(); });
  $("cancelBtn").addEventListener("click", cancel);
  $("prompt").addEventListener("input", updateRunState);
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); run(); }
  });
  $("tabGen").addEventListener("click", () => setMode("generate"));
  $("tabEdit").addEventListener("click", () => setMode("edit"));

  $("dlBtn").addEventListener("click", toggleDownload);
  $("needDl").addEventListener("click", () => download());
  $("delModel").addEventListener("click", removeModel);

  $("steps").addEventListener("input", () => { $("stepsOut").textContent = $("steps").value; store.set("steps", Number($("steps").value)); });
  $("size").addEventListener("change", () => store.set("size", $("size").value));
  $("translate").addEventListener("change", () => store.set("translate", $("translate").checked));
  $("seedRandom").addEventListener("click", () => { $("seed").value = ""; toast("Semilla aleatoria."); });

  const drop = $("drop");
  $("file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) setInput(f, f.name); });
  $("clearInput").addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); clearInput(); });
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) setInput(f, f.name); });
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => {
    if (drop.contains(e.target)) return;
    e.preventDefault();
    const f = e.dataTransfer?.files[0];
    if (f && f.type.startsWith("image/")) setInput(f, f.name);
  });
  document.addEventListener("paste", (e) => {
    for (const it of e.clipboardData?.items || []) {
      if (it.type.startsWith("image/")) {
        const f = it.getAsFile();
        if (f) { e.preventDefault(); setInput(f, "pegada.png"); toast("Imagen pegada."); }
        return;
      }
    }
  });

  $("compareRange").addEventListener("input", (e) => $("frame").style.setProperty("--split", e.target.value + "%"));
  $("useAsInput").addEventListener("click", () => useAsInput(state.current));
  $("reuseBtn").addEventListener("click", () => reuse(state.current));

  $("clearHistory").addEventListener("click", async () => {
    const ok = await confirmDialog("¿Borrar todo el historial?", "Se eliminarán las imágenes guardadas en este navegador. El modelo no se borra.", "Borrar historial");
    if (!ok) return;
    try { await db.clear(); } catch {}
    state.history = [];
    state.current = null;
    renderHistory();
    refreshView();
    toast("Historial borrado.");
  });

  window.addEventListener("beforeunload", (e) => {
    if (state.downloading || state.job) { e.preventDefault(); e.returnValue = ""; }
  });
}

init();
