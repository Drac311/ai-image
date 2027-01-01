/* AI Image Local: interfaz.
 * Dos motores, como chat-ai:
 *  - En el navegador: FLUX.2 Klein 4B con WebGPU (engine.js).
 *  - En tu equipo: FLUX.1 dev, FLUX.1 Kontext y Qwen-Image-Edit con stable-diffusion.cpp (local.js),
 *    que la web detecta sola y al que descarga los modelos en su carpeta.
 * El historial se guarda en IndexedDB. */
const DEMO = new URLSearchParams(location.search).has("demo");
// Versión de la web (la misma que se ve en la esquina): evita que el navegador mezcle archivos de versiones distintas
const V = new URL(import.meta.url).search;
const E = await import((DEMO ? "./engine-demo.js" : "./engine.js") + V);
const L = await import("./local.js" + V);
const TR = await import("./translate.js" + V);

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
const MODELS = [
  { id: "klein", name: "FLUX.2 Klein 4B", short: "Klein", engine: "browser", quant: "INT8", modes: ["generate", "edit"],
    desc: "Rápido y sin instalar nada: se ejecuta dentro del navegador.", steps: [1, 8, 4] },
  { id: "flux-dev", name: "FLUX.1 [dev]", short: "FLUX dev", engine: "local", quant: "Q8 · 8 bits", modes: ["generate"],
    desc: "Máxima calidad creando imágenes desde texto.", steps: [8, 50, 20], guidance: [1, 8, 3.5] },
  { id: "flux-kontext", inpaint: true, name: "FLUX.1 Kontext [dev]", short: "Kontext", engine: "local", quant: "Q8 · 8 bits", modes: ["edit", "generate"],
    desc: "Edita con instrucciones manteniendo personajes y estilo.", steps: [8, 50, 20], guidance: [1, 8, 2.5] },
  { id: "qwen-edit", inpaint: true, name: "Qwen-Image-Edit", short: "Qwen Edit", engine: "local", quant: "Q4 · 4 bits", modes: ["edit"],
    desc: "Edición precisa; muy bueno cambiando texto dentro de la imagen.", steps: [8, 50, 20], guidance: [1, 8, 4], negative: true },
  { id: "chroma", inpaint: true, name: "Chroma1-HD", short: "Chroma", engine: "local", quant: "Q8 · 8 bits", modes: ["generate", "edit"],
    desc: "Sin censura: reaprende la anatomía y los estilos que FLUX dev no llegó a entrenar.", steps: [10, 50, 26], guidance: [1, 9, 4],
    negative: true, editMode: "img2img", strength: [0.2, 0.95, 0.6], guidanceHint: "Súbela a 5 o 6 si no te hace caso; bájala si salen colores quemados." },
  { id: "qwen21-omni", inpaint: true, name: "Qwen-Image 2.1 sin censura", short: "Qwen 2.1", engine: "local", quant: "Q8 · 8 bits", modes: ["generate", "edit"],
    desc: "El más fiel al prompt: sigue cada detalle, sabe anatomía y también edita. Más lento que Chroma.",
    steps: [12, 60, 35], guidance: [1, 10, 5], negative: true,
    guidanceHint: "5 es lo recomendado. Súbela a 6 o 7 si ignora algún detalle; bájala si la imagen sale dura." },
  { id: "qwen-edit-ablit", inpaint: true, name: "Qwen-Image-Edit sin censura", short: "Qwen sin censura", engine: "local", quant: "Q4 · 4 bits", modes: ["edit"],
    desc: "El mismo Qwen Edit, con el codificador abliterado: no reinterpreta ni suaviza lo que le pides.", steps: [8, 50, 20], guidance: [1, 8, 4], negative: true },
];
const modelById = (id) => MODELS.find((m) => m.id === id) || MODELS[0];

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
  // img2img: se describe el resultado completo, no la orden.
  repaint: [
    "La misma escena pintada al óleo, pinceladas gruesas",
    "La misma persona, retrato de estudio en blanco y negro",
    "La misma composición como ilustración de anime",
    "La misma escena de noche, iluminada por neones",
  ],
};

const SIZES = [
  [512, 512, "Cuadrado"], [768, 768, "Cuadrado"], [1024, 1024, "Cuadrado"],
  [768, 1024, "Retrato 3:4"], [1024, 768, "Paisaje 4:3"],
  [576, 1024, "Vertical 9:16"], [1024, 576, "Panorámico 16:9"],
  [1280, 1280, "Grande"], [1024, 1536, "Retrato grande 2:3"], [1536, 1024, "Paisaje grande 3:2"],
];

const state = {
  support: null,
  model: null,               // estado de Klein (scanModel)
  modelId: store.get("modelId", "klein"),
  downloading: null,         // { ctrl, id }
  mode: store.get("mode", "generate"),
  detected: { state: "off", files: [] },
  local: {},                 // modelState() por modelo grande
  input: null,
  job: null,
  current: null,
  history: [],
  thumbUrls: new Map(),
  resultUrl: null,
  beforeUrl: null,
};
const cur = () => modelById(state.modelId);
const isLocal = () => cur().engine === "local";

// ---------------------------------------------------------------- arranque
async function init() {
  if (!MODELS.some((m) => m.id === state.modelId)) state.modelId = "klein";
  bind();
  renderModels();
  applyModel();
  // La traducción ya no depende de que el navegador traiga la suya: el traductor es propio.
  $("translateRow").hidden = false;
  $("translateHint").hidden = true;
  $("translate").checked = store.get("translate", true);
  $("trBox").hidden = !$("translate").checked;
  renderTr();
  $("hq").checked = !!store.get("hq", false);
  $("hqDetail").value = store.get("hqDetail", 0.35);
  renderHq();
  refreshUpscaler();
  // Si ya se descargó en otra visita, se carga desde la caché sin pedir nada y sin volver a bajarlo.
  TR.isCached().then((cached) => {
    if (!cached) return;
    trCached = true;
    renderTr();
    TR.load().then(() => { trCached = false; renderTr(null); })
      .catch((e) => { trCached = false; renderTr(String(e?.message || e)); });
  });
  loadHistory();

  state.support = await E.checkSupport();
  renderSupport();
  fillSizes();
  await refreshModel();
  refreshView();
  pollLocal();
}

function renderSupport() {
  const s = state.support;
  $("gpuDot").className = "dot " + (s.webgpu && !s.reason ? "ok" : "bad");
  $("gpuText").textContent = s.webgpu ? `WebGPU · ${s.adapter}` + (s.threads > 1 ? ` · ${s.threads} hilos` : "") : "Sin WebGPU";
  if (s.webgpu) $("gpuPill").title = `Tamaño máximo en el navegador: ${Math.floor(Math.sqrt(s.maxArea))}² px`;
  $("modelQuant").textContent = s.mobile ? "INT4" : "INT8";
  if (s.reason) {
    const msgs = {
      nowebgpu: ["Tu navegador no tiene WebGPU", "Klein necesita WebGPU. Puedes usar los modelos grandes de tu equipo, o abrir la web en Chrome o Edge."],
      noadapter: ["No se ha podido acceder a la GPU", "El navegador tiene WebGPU, pero no ha dado acceso a una GPU. Puedes usar los modelos grandes de tu equipo."],
      smallgpu: ["Tu GPU no admite el tamaño mínimo", "Los límites de WebGPU en este equipo son demasiado pequeños para Klein."],
      noopfs: ["Tu navegador no puede guardar el modelo", "Hace falta el almacenamiento privado de archivos (OPFS)."],
    };
    const [t, p] = msgs[s.reason];
    $("unsTitle").textContent = t;
    $("unsText").textContent = p;
  }
}

function fillSizes() {
  const sel = $("size");
  const prev = sel.value || store.get("size", state.support?.mobile ? "512x512" : "768x768");
  const max = isLocal() ? 1536 * 1536 : state.support?.maxArea || 1024 * 1024;
  sel.innerHTML = "";
  for (const [w, h, label] of SIZES) {
    if (w * h > max || (!isLocal() && Math.max(w, h) > 1024)) continue;
    const o = document.createElement("option");
    o.value = `${w}x${h}`;
    o.textContent = `${label} · ${w}×${h}`;
    sel.appendChild(o);
  }
  if (!sel.options.length) {
    const side = Math.max(256, Math.floor(Math.sqrt(max) / 16) * 16);
    sel.innerHTML = `<option value="${side}x${side}">Cuadrado · ${side}×${side}</option>`;
  }
  sel.value = prev;
  if (!sel.value) sel.value = isLocal() ? "1024x1024" : "768x768";
  if (!sel.value) sel.selectedIndex = 0;
}

// ---------------------------------------------------------------- lista de modelos
function modelBadge(m) {
  if (m.engine === "browser") {
    const st = state.model?.status;
    if (state.support?.reason) return ["bad", "No compatible con este navegador"];
    if (state.downloading?.id === "klein") return ["busy", "Descargando…"];
    return st === "ready" ? ["ok", "Descargado"] : st === "partial" ? ["busy", "Descarga a medias"] : ["bad", `Sin descargar · ${E.fmtBytes(E.TOTAL_BYTES)}`];
  }
  const ls = state.local[m.id];
  const d = state.detected.state;
  if (state.downloading?.id === m.id) return ["busy", "Descargando…"];
  if (d === "ok" && ls?.serverReady) return ["ok", "Listo en tu equipo"];
  if (ls?.folderReady) return ["busy", d === "ok" ? "Descargado · pulsa Actualizar" : "Descargado · arranca el motor"];
  if (d === "blocked") return ["bad", "El motor bloquea esta web"];
  if (ls && ls.have > 0) return ["busy", `Descarga a medias · ${E.fmtBytes(ls.have)} de ${E.fmtBytes(ls.total)}`];
  return ["bad", `Sin descargar · ${E.fmtBytes(L.totalSize(m.id))}`];
}

function renderModels() {
  const wrap = $("models");
  // Se crean una vez y luego solo se actualizan, para no perder clics mientras se refresca el estado
  if (wrap.children.length !== MODELS.length) {
    wrap.innerHTML = "";
    for (const m of MODELS) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "model";
      b.dataset.id = m.id;
      b.setAttribute("role", "radio");
      const tags = [m.modes.includes("generate") ? "Generar" : "", m.modes.includes("edit") ? "Editar" : "", m.inpaint ? "Pincel" : ""].filter(Boolean);
      b.innerHTML =
        `<span class="model-name">${m.name}</span>` +
        `<span class="badge ${m.engine}">${m.engine === "browser" ? "Navegador" : "Tu equipo"}</span>` +
        `<span class="model-desc">${m.desc}</span>` +
        `<span class="model-tags">${tags.map((t) => `<span class="pill">${t}</span>`).join("")}<span class="pill">${m.quant}</span></span>` +
        `<span class="model-state"><span class="dot"></span><span class="st"></span></span>`;
      b.addEventListener("click", () => selectModel(m.id));
      wrap.appendChild(b);
    }
  }
  for (const b of wrap.children) {
    const m = modelById(b.dataset.id);
    const [dot, text] = modelBadge(m);
    b.setAttribute("aria-checked", String(m.id === state.modelId));
    b.querySelector(".model-state .dot").className = "dot " + dot;
    b.querySelector(".model-state .st").textContent = text;
  }
}

function selectModel(id) {
  if (state.job) return;
  state.modelId = id;
  store.set("modelId", id);
  renderModels();
  applyModel();
  refreshView();
  if (isLocal()) pollLocal(true);
}

function applyModel() {
  const m = cur();
  $("modelCard").hidden = m.engine !== "browser";
  $("localCard").hidden = m.engine !== "local";
  if (!m.modes.includes(state.mode)) state.mode = m.modes[0];
  $("tabGen").disabled = !m.modes.includes("generate");
  $("tabEdit").disabled = !m.modes.includes("edit");
  $("tabGen").title = $("tabGen").disabled ? `${m.name} solo edita imágenes` : "";
  $("tabEdit").title = $("tabEdit").disabled ? `${m.name} solo crea imágenes desde texto` : "";
  const [smin, smax, sdef] = m.steps;
  const steps = $("steps");
  steps.min = smin; steps.max = smax;
  steps.value = store.get("steps:" + m.id, sdef);
  $("stepsOut").textContent = steps.value;
  $("stepsHint").textContent = m.engine === "browser"
    ? "4 es el equilibrio recomendado. Más pasos = algo más nítido y más lento."
    : `${sdef} es lo recomendado para este modelo. Menos pasos = más rápido, pero peor.`;
  $("guidanceField").hidden = !m.guidance;
  if (m.guidance) {
    const g = $("guidance");
    g.min = m.guidance[0]; g.max = m.guidance[1];
    g.value = store.get("guidance:" + m.id, m.guidance[2]);
    $("guidanceOut").textContent = Number(g.value).toFixed(1);
    $("guidanceHint").textContent = m.guidanceHint
      || "Cuánto se ciñe al prompt. Súbela si el modelo no te hace caso, bájala si la imagen sale dura o quemada.";
  }
  $("negativeField").hidden = !m.negative;
  renderHq();
  if (m.negative) $("negative").value = store.get("negative:" + m.id, "");
  if (m.strength) {
    const s = $("strength");
    s.min = m.strength[0]; s.max = m.strength[1];
    s.value = store.get("strength:" + m.id, m.strength[2]);
    $("strengthOut").textContent = Number(s.value).toFixed(2);
  }
  if (state.support) fillSizes();
  if (m.engine === "local") renderLocal();
  applyMode();
}

// ---------------------------------------------------------------- Klein: detección y descarga
async function refreshModel() {
  try { state.model = await E.scanModel(); }
  catch { state.model = { status: "missing", bytes: 0, total: E.TOTAL_BYTES }; }
  renderModel();
  renderModels();
}

function renderModel(progress) {
  const m = state.model || { status: "missing", bytes: 0, total: E.TOTAL_BYTES };
  const st = $("modelStatus"), btn = $("dlBtn");
  const dling = state.downloading?.id === "klein";
  $("modelDot").className = "dot " + (m.status === "ready" ? "ok" : dling || m.status === "partial" ? "busy" : "bad");
  $("needSize").textContent = E.fmtBytes(m.total);
  if (dling) {
    const p = progress || { loaded: m.bytes, total: m.total };
    st.textContent = "Descargando el modelo…";
    showDl("dl", p);
    btn.hidden = false; btn.textContent = "Pausar";
    $("delModel").hidden = true;
  } else if (m.status === "ready") {
    st.textContent = `Descargado · ${E.fmtBytes(m.total)} en este navegador`;
    $("dlBox").hidden = true; btn.hidden = true; $("delModel").hidden = false;
  } else if (m.status === "partial") {
    st.textContent = `Descarga a medias · ${E.fmtBytes(m.bytes)} de ${E.fmtBytes(m.total)}`;
    showDl("dl", { loaded: m.bytes, total: m.total }, "Continúa desde donde se quedó");
    btn.hidden = false; btn.textContent = "Continuar descarga"; $("delModel").hidden = false;
  } else {
    st.textContent = `No descargado · ${E.fmtBytes(m.total)}`;
    $("dlBox").hidden = true; btn.hidden = false;
    btn.textContent = `Descargar modelo (${E.fmtBytes(m.total)})`; $("delModel").hidden = true;
  }
  const warn = $("modelWarn");
  if (m.lowQuota && m.status !== "ready" && !dling && E.storageAdvice) {
    warn.textContent = `Este navegador solo deja guardar ${E.fmtBytes(Math.max(0, m.quota - (m.usage || 0)))} para esta web, ` +
      `y el modelo necesita ${E.fmtBytes(m.total)}. No depende de tu disco. ${E.storageAdvice()}`;
    warn.hidden = false;
  } else if (m.status === "ready") {
    // Klein lleva un codificador de texto diminuto: conviene decirlo antes de que parezca un fallo.
    warn.textContent = "Klein entiende el texto con un codificador muy pequeño, así que se salta los detalles " +
      "y los prompts largos. Para que se respete lo que pides, usa Chroma o FLUX dev en tu equipo.";
    warn.hidden = false;
  } else warn.hidden = true;
  btn.disabled = !!state.support?.reason || !!state.job || (!!state.downloading && !dling);
  $("needDl").textContent = dling ? "Descargando…" : m.status === "partial" ? "Continuar descarga" : `Descargar modelo (${E.fmtBytes(m.total)})`;
  $("needDl").disabled = btn.disabled || dling;
  updateRunState();
}

function showDl(prefix, p, note) {
  const box = $(prefix === "dl" ? "dlBox" : "lcDlBox");
  box.hidden = false;
  $(prefix === "dl" ? "dlBar" : "lcDlBar").style.width = `${Math.min(100, (p.loaded / p.total) * 100)}%`;
  $(prefix === "dl" ? "dlText" : "lcDlText").textContent = note ||
    `${E.fmtBytes(p.loaded)} de ${E.fmtBytes(p.total)} · ${Math.floor((p.loaded / p.total) * 100)}%` + (p.file ? ` · ${p.file}` : "");
  $(prefix === "dl" ? "dlSpeed" : "lcDlSpeed").textContent = p.wait
    ? `${p.reason}. Sigue sola en ${p.wait} s.`
    : !note && p.speed > 0 ? `${E.fmtBytes(p.speed)}/s · ${fmtTime((p.total - p.loaded) / p.speed)}` : "";
}

async function downloadKlein() {
  if (state.downloading) return false;
  showError("");
  const ctrl = new AbortController();
  state.downloading = { ctrl, id: "klein" };
  renderModel(); renderModels(); refreshView();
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
  } finally { refreshView(); }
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

// ---------------------------------------------------------------- tu equipo: detección, carpeta y descarga
let pollTimer = null;
async function pollLocal(now = false) {
  clearTimeout(pollTimer);
  if (!now && document.hidden) { pollTimer = setTimeout(pollLocal, 15000); return; }
  if (!DEMO) state.detected = await L.detect();
  state.folderName = (await L.savedFolder())?.name || null;
  for (const m of MODELS.filter((m) => m.engine === "local")) {
    try { state.local[m.id] = await L.modelState(m.id, state.detected); } catch {}
  }
  renderModels();
  if (isLocal()) renderLocal();
  renderLocalDialog();
  const next = isLocal() || $("localDlg").open ? (state.detected.state === "ok" ? 15000 : 4000) : 30000;
  pollTimer = setTimeout(pollLocal, next);
}

function renderLocal(progress) {
  const m = cur();
  if (m.engine !== "local") return;
  const ls = state.local[m.id];
  const d = state.detected;
  $("lcName").textContent = m.name;
  $("lcQuant").textContent = m.quant;
  const eng = $("lcEngine"), edot = $("lcEngineDot");
  if (d.state === "ok") { edot.className = "dot ok"; eng.textContent = "stable-diffusion.cpp conectado"; }
  else if (d.state === "blocked") { edot.className = "dot bad"; eng.textContent = "stable-diffusion.cpp está abierto, pero no deja entrar a esta web"; }
  else if (d.state === "error") { edot.className = "dot bad"; eng.textContent = "stable-diffusion.cpp responde con error: " + d.message; }
  else if (ls?.program) { edot.className = "dot bad"; eng.textContent = `Instalado. Para arrancarlo, doble clic en «${L.launcherName()}» en la carpeta «${state.folderName}»`; }
  else { edot.className = "dot bad"; eng.textContent = "No encuentro stable-diffusion.cpp (cerrado o sin permiso para esta web)"; }

  const files = $("lcFiles"), fdot = $("lcFilesDot"), btn = $("lcDlBtn");
  const dling = state.downloading?.id === m.id;
  btn.hidden = true;
  $("lcDlBox").hidden = true;
  if (dling) {
    fdot.className = "dot busy";
    files.textContent = state.downloading.kind === "program" ? "Instalando stable-diffusion.cpp en tu carpeta…" : "Descargando el modelo en tu carpeta…";
    showDl("lc", progress || { loaded: ls?.have || 0, total: ls?.total || L.totalSize(m.id) });
    btn.hidden = false; btn.textContent = "Pausar";
  } else if (ls?.serverReady) {
    fdot.className = "dot ok";
    files.textContent = "Modelo listo";
  } else if (ls?.folderMissing) {
    fdot.className = "dot bad";
    files.textContent = `No encuentro la carpeta «${ls.folderMissing}»: ¿se movió o se borró?`;
    btn.hidden = false; btn.textContent = "Elegir la carpeta otra vez";
  } else if (ls?.hasFolder && ls.folderGranted && ls.program === false && d.state !== "ok" && L.canInstallProgram()) {
    fdot.className = "dot bad";
    files.textContent = `Falta instalar stable-diffusion.cpp en «${state.folderName}»`;
    btn.hidden = false; btn.textContent = "Instalarlo todo";
  } else if (ls?.folderReady) {
    fdot.className = "dot busy";
    files.textContent = d.state === "ok" ? "Descargado, pero el motor aún no lo ve" : "Descargado en tu carpeta";
    if (d.state === "ok") { btn.hidden = false; btn.textContent = "Actualizar lista del motor"; }
  } else if (!ls?.hasFolder) {
    fdot.className = "dot bad";
    files.textContent = `Sin instalar · ${E.fmtBytes(L.totalSize(m.id))}`;
    btn.hidden = false; btn.textContent = "Instalarlo todo";
  } else {
    fdot.className = "dot " + (ls.have > 0 ? "busy" : "bad");
    files.textContent = ls.have > 0
      ? `Descarga a medias · ${E.fmtBytes(ls.have)} de ${E.fmtBytes(ls.total)}`
      : `Sin descargar · ${E.fmtBytes(ls.total)}`;
    if (ls.have > 0) showDl("lc", { loaded: ls.have, total: ls.total }, "Continúa desde donde se quedó");
    btn.hidden = false;
    btn.textContent = !ls.folderGranted ? "Dar permiso y descargar" : ls.have > 0 ? "Continuar descarga" : `Descargar (${E.fmtBytes(ls.missing)})`;
  }
  btn.disabled = !!state.job || (!!state.downloading && !dling);
  $("needLocalBtn").textContent = !btn.hidden && btn.textContent !== "Pausar" ? btn.textContent : "Instalarlo todo";
  $("needLocalBtn").disabled = !!state.downloading;
  $("modelSize").textContent = E.fmtBytes(L.totalSize(m.id));
  $("progSize").textContent = E.fmtBytes(L.programSize() || 33e6);
  $("launcherName").textContent = L.launcherName();
  const st = $("needLocalStatus");
  if (ls?.program && (ls.folderReady || ls.serverReady) && d.state !== "ok") {
    st.innerHTML = `Todo instalado en «${escapeHtml(state.folderName)}». <strong>Último paso:</strong> haz doble clic en <code class="inline">${escapeHtml(L.launcherName())}</code> dentro de esa carpeta y deja la ventana abierta. La web lo detectará sola.`;
    st.hidden = false;
  } else st.hidden = true;
  updateRunState();
}

async function localButton() {
  const m = cur();
  const ls = state.local[m.id];
  if (state.downloading?.id === m.id) { state.downloading.ctrl.abort(); return; }
  if (ls?.folderReady && state.detected.state === "ok") {
    try { await fetch(L.getUrl() + "/sdcpp/v1/models/refresh", { method: "POST" }); } catch {}
    await pollLocal(true);
    return;
  }
  await setupAll();
}

/** Lo hace todo: carpeta → programa → modelo. Solo queda abrir el lanzador. */
async function setupAll() {
  if (state.downloading) return;
  if (!L.canUseFolders()) { openLocalDialog(); return; }
  let ls = state.local[cur().id];
  if (!ls?.hasFolder) { if (!(await chooseFolder())) return; }
  else if (!ls.folderGranted && !(await L.folderAccess(true))) {
    if (!L.missingFolder()) { showError("Necesito permiso para usar la carpeta."); return; }
    toast(L.folderGoneMsg(L.missingFolder()));
    if (!(await chooseFolder())) return;
  }
  await continueSetup();
}

async function continueSetup() {
  await pollLocal(true);
  let ls = state.local[cur().id];
  if (ls?.program === false && state.detected.state !== "ok") {
    if (!L.canInstallProgram()) { openLocalDialog(); return; }
    if (!(await installSd())) return;
    await pollLocal(true);
    ls = state.local[cur().id];
  }
  if (!ls?.serverReady && !ls?.folderReady && !(await downloadLocal(cur().id))) return;
  await pollLocal(true);
  if (state.detected.state !== "ok") {
    toast(`Listo. Haz doble clic en «${L.launcherName()}» en la carpeta «${state.folderName}».`);
    refreshView();
  }
}

async function installSd() {
  showError("");
  const ctrl = new AbortController();
  state.downloading = { ctrl, id: cur().id, kind: "program" };
  renderLocal(); renderModels();
  try {
    await L.installProgram({ signal: ctrl.signal, onProgress: (p) => renderLocal(p) });
    toast("stable-diffusion.cpp instalado y configurado.");
    return true;
  } catch (err) {
    if (err.name === "AbortError" || ctrl.signal.aborted) toast("Instalación cancelada.");
    else showError("No se pudo instalar stable-diffusion.cpp: " + (err.message || err) +
      " Puedes descargarlo de GitHub y descomprimirlo en la carpeta (Configurar → opciones).");
    return false;
  } finally {
    state.downloading = null;
    await pollLocal(true);
  }
}

async function downloadLocal(id) {
  if (state.downloading) return false;
  showError("");
  const ctrl = new AbortController();
  state.downloading = { ctrl, id };
  renderLocal(); renderModels();
  try {
    await L.downloadModel(id, { signal: ctrl.signal, onProgress: (p) => renderLocal(p) });
    state.downloading = null;
    toast("Modelo descargado en la carpeta de stable-diffusion.cpp.");
    await pollLocal(true);
    return true;
  } catch (err) {
    state.downloading = null;
    await pollLocal(true);
    if (err.name === "AbortError" || ctrl.signal.aborted) toast("Descarga en pausa. Puedes continuarla cuando quieras.");
    else showError("No se pudo descargar: " + (err.message || err));
    return false;
  }
}

function openLocalDialog() {
  $("sdUrl").value = L.getUrl();
  $("manualArgs").hidden = L.canUseFolders();
  $("manualCmd").textContent = `start-server.bat ${L.serverArgs()}`;
  $("pickFolder").disabled = !L.canUseFolders();
  renderLocalDialog();
  $("localDlg").showModal();
  pollLocal(true);
}

async function renderLocalDialog() {
  const d = state.detected;
  const h = await L.savedFolder();
  await L.folderAccess(false);
  $("folderState").textContent = h && L.missingFolder() ? `«${h.name}» ya no existe o se ha movido: elígela otra vez` : h ? `Conectada: «${h.name}»` : L.canUseFolders() ? "Sin conectar" : "Tu navegador no permite conectar carpetas (usa Chrome o Edge)";
  $("forgetFolder").hidden = !h;
  const box = $("lcStatusBox");
  if (d.state === "ok") {
    const n = d.files.length;
    box.innerHTML = `<b>Conectado</b> a ${escapeHtml(L.getUrl())}. El motor ve ${n} archivo${n === 1 ? "" : "s"} de modelos.`;
  } else if (d.state === "blocked") {
    box.innerHTML = `<b>El motor está abierto, pero no deja entrar a esta web.</b> ` +
      (h ? `Ciérralo y vuelve a abrirlo con <code class="inline">start-server.bat</code>: ya está configurado en tu carpeta.`
         : `Conecta su carpeta (paso 2) o arráncalo con: <code class="inline">${escapeHtml(L.serverArgs())}</code>`);
  } else if (d.state === "error") {
    box.innerHTML = `<b>El motor responde con un error:</b> ${escapeHtml(d.message)}`;
  } else {
    box.innerHTML = `<b>No encuentro stable-diffusion.cpp</b> en ${escapeHtml(L.getUrl())}. Arráncalo con <code class="inline">start-server.bat</code> (paso 3). ` +
      `Si ya estaba abierto, ciérralo y vuelve a abrirlo así: ${h ? "la web ya lo dejó configurado en tu carpeta para aceptar esta página" : `necesita arrancar con <code class="inline">${escapeHtml(L.serverArgs())}</code>`}. ` +
      `Si Chrome pregunta por acceso a la red local, permítelo.`;
  }
}

async function chooseFolder() {
  try {
    const r = await L.pickFolder();
    toast(`Carpeta «${r.name}» conectada.` + (r.hasServer ? " stable-diffusion.cpp ya está dentro." : ""));
    await pollLocal(true);
    return true;
  } catch (err) {
    if (err?.name !== "AbortError") showError("No se pudo conectar la carpeta: " + (err.message || err));
    await pollLocal(true);
    return false;
  }
}

// ---------------------------------------------------------------- modo
function setMode(mode) {
  if (!cur().modes.includes(mode)) return;
  state.mode = mode;
  store.set("mode", mode);
  applyMode();
}

function applyMode() {
  const edit = state.mode === "edit";
  const m = cur();
  // img2img no entiende órdenes: hay que describir el resultado, no el cambio.
  const repaint = edit && m.editMode === "img2img";
  $("tabGen").setAttribute("aria-selected", String(!edit));
  $("tabEdit").setAttribute("aria-selected", String(edit));
  $("inputBlock").hidden = !edit;
  $("cropHint").hidden = m.engine !== "browser";
  $("strengthField").hidden = !(edit && m.strength);
  // Ver (zoom, mover, ampliar) y pintar son cosas distintas: el zoom sirve con cualquier modelo,
  // pero solo los locales con pincel aceptan una máscara. Antes iban juntos, y con Klein puesto de
  // serie el zoom tampoco aparecía.
  const canView = edit && !!state.input;
  const canPaint = canView && m.engine === "local" && !!m.inpaint;
  state.canPaint = canPaint;
  $("brushBar").hidden = !canView;
  $("paintTools").hidden = !canPaint;
  $("noPaint").hidden = !(canView && !canPaint);
  if (canView && !canPaint) renderNoPaint(m);
  $("maskCanvas").hidden = !canView;
  $("crop").classList.toggle("painting", canView);
  $("crop").classList.toggle("viewonly", canView && !canPaint);
  $("brushRing").hidden = !canPaint || brush.mode === "move";
  $("cropExpand").hidden = !canView;
  $("brushBig").textContent = canPaint ? "Ampliar para pintar" : "Ampliar la imagen";
  $("cropExpand").title = canPaint ? "Ampliar para pintar (doble clic en la imagen)" : "Ampliar la imagen (doble clic)";
  $("bigTitle").textContent = canPaint ? "Pinta la zona que quieres cambiar" : "Vista ampliada";
  $("brushHint").innerHTML = canPaint
    ? "Pinta encima la zona que quieres cambiar; lo que dejes sin pintar se queda igual. Rueda del ratón para el zoom, «Mover» (o Shift) para arrastrar. En la vista ampliada: <b>B</b> pincel, <b>E</b> borrador, <b>M</b> mover, <b>[</b> y <b>]</b> grosor, <b>0</b> encuadre."
    : "Rueda del ratón para el zoom y arrastra para mover la imagen. <b>0</b> vuelve al encuadre.";
  if (canView) { if (view.zoom === view.min || !view.touched) resetView(); else { clampPan(); applyView(); } } else { $("cropPan").style.transform = ""; closeBig(); }
  $("promptLabel").textContent = repaint ? "Describe la imagen que quieres" : edit ? "¿Qué quieres cambiar?" : "Describe la imagen";
  $("prompt").placeholder = repaint
    ? "Retrato al óleo de la misma persona, luz cálida de estudio"
    : edit
    ? "Cambia el cielo por una tormenta eléctrica, deja a la persona igual"
    : "Un faro en un acantilado al atardecer, fotografía analógica, grano fino";
  $("runBtn").textContent = edit ? "Editar imagen" : "Generar imagen";
  $("sizeField").hidden = edit && isLocal();
  $("emptyTitle").textContent = edit ? "Sube una imagen y di qué cambiar" : "Tu primera imagen aparecerá aquí";
  $("emptyText").textContent = edit
    ? "Arrástrala al panel, pégala con Ctrl+V o usa «Editar esta imagen» en un resultado."
    : "Escribe lo que quieres y pulsa Generar.";
  updateCropBox();
  renderChips();
  updateRunState();
}

function renderChips() {
  const wrap = $("chips");
  wrap.innerHTML = "";
  const key = state.mode === "edit" && cur().editMode === "img2img" ? "repaint" : state.mode;
  for (const text of EXAMPLES[key]) {
    const c = document.createElement("button");
    c.type = "button";
    c.className = "chip";
    c.textContent = text.length > 34 ? text.slice(0, 32) + "…" : text;
    c.title = text;
    c.addEventListener("click", () => { $("prompt").value = text; $("prompt").focus(); updateRunState(); });
    wrap.appendChild(c);
  }
}

function blocker() {
  const m = cur();
  if (m.engine === "browser") {
    if (state.support?.reason) return "Este navegador no puede ejecutar Klein";
    if (state.downloading?.id === "klein") return "Espera a que termine la descarga";
    if (state.model && state.model.status !== "ready") return "Primero se descargará el modelo";
  } else {
    const ls = state.local[m.id];
    if (state.downloading?.id === m.id) return "Espera a que termine la descarga";
    if (state.detected.state === "blocked") return "El motor bloquea esta web: pulsa Configurar";
    if (state.detected.state !== "ok") return ls?.folderReady ? "Arranca stable-diffusion.cpp" : "Configura el motor de tu equipo";
    if (!ls?.serverReady) return ls?.hasFolder ? "Primero se descargará el modelo" : "Faltan los archivos del modelo";
  }
  return null;
}

function updateRunState() {
  const busy = !!state.job;
  let hint = blocker() || "Ctrl + Enter para lanzar";
  if (!blocker()) {
    if (state.mode === "edit" && !state.input) hint = "Sube la imagen que quieres editar";
    else if (!$("prompt").value.trim()) hint = state.mode === "edit" ? "Escribe qué quieres cambiar" : "Escribe una descripción";
  }
  $("formHint").textContent = busy ? "Trabajando…" : hint;
  const m = cur();
  $("runBtn").disabled = busy || (m.engine === "browser" && (!!state.support?.reason || state.downloading?.id === "klein")) ||
    (m.engine === "local" && state.downloading?.id === m.id);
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
  resetMask();
  view.touched = false;
  $("inputImg").src = url;
  const kb = blob.size / 1024;
  $("inputMeta").textContent = `${dims.w}×${dims.h} · ${kb < 1024 ? Math.round(kb) + " KB" : (kb / 1024).toFixed(1) + " MB"}`;
  $("dropEmpty").hidden = true;
  $("dropPreview").hidden = false;
  if (state.mode !== "edit") {
    if (!cur().modes.includes("edit")) selectModel("flux-kontext");
    setMode("edit");
    toast("Cambiado a modo Editar.");
  }
  updateCropBox();
  updateRunState();
}

/** Klein usa el recorte cuadrado central; los modelos grandes usan la imagen entera. */
function updateCropBox() {
  const box = $("cropBox"), d = state.input;
  if (!d || cur().engine !== "browser" || d.w === d.h) { box.hidden = true; return; }
  const r = Math.min(d.w, d.h);
  box.style.left = `${((d.w - r) / 2 / d.w) * 100}%`;
  box.style.top = `${((d.h - r) / 2 / d.h) * 100}%`;
  box.style.width = `${(r / d.w) * 100}%`;
  box.style.height = `${(r / d.h) * 100}%`;
  box.hidden = false;
}

function clearInput(silent) {
  if (state.input) URL.revokeObjectURL(state.input.url);
  state.input = null;
  $("file").value = "";
  $("inputImg").removeAttribute("src");
  $("dropEmpty").hidden = false;
  $("dropPreview").hidden = true;
  resetMask();
  if (!silent) updateRunState();
}

/* ---------- Pincel de inpainting ---------- */

// Dos lienzos del mismo tamaño. El visible se ve teñido encima de la foto; el de datos guarda la
// máscara como la espera sd-server: blanco donde hay que repintar, negro donde se respeta el original.
const brush = { view: null, data: null, mode: "paint", size: 44, drawing: false, last: null, painted: false };

/** La máscara no necesita los megapíxeles de la foto: el servidor la reescala al tamaño de salida. */
function maskSize(w, h) {
  const s = Math.min(1, Math.sqrt((1536 * 1536) / (w * h)));
  return [Math.max(64, Math.round(w * s)), Math.max(64, Math.round(h * s))];
}

function resetMask() {
  const c = $("maskCanvas"), d = state.input;
  brush.view = brush.data = null;
  brush.painted = false;
  brush.drawing = false;
  brush.last = null;
  if (!d) return;
  const [w, h] = maskSize(d.w, d.h);
  c.width = w; c.height = h;
  brush.view = c.getContext("2d");
  brush.view.clearRect(0, 0, w, h);
  const off = document.createElement("canvas");
  off.width = w; off.height = h;
  brush.data = off.getContext("2d");
  brush.data.fillStyle = "#000";
  brush.data.fillRect(0, 0, w, h);
}

function setTool(mode) {
  brush.mode = mode;
  for (const [id, on] of [["brushPaint", mode === "paint"], ["brushErase", mode === "erase"], ["brushMove", mode === "move"]]) {
    $(id).classList.toggle("is-on", on);
    $(id).setAttribute("aria-pressed", String(on));
  }
  $("crop").classList.toggle("moving", mode === "move");
  $("brushRing").hidden = mode === "move";
}

function brushPoint(e) {
  const c = $("maskCanvas"), r = c.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * c.width, ((e.clientY - r.top) / r.height) * c.height];
}

function strokeTo(p) {
  if (!state.canPaint || !brush.view || !brush.data) return;
  const c = $("maskCanvas");
  const shown = c.getBoundingClientRect().width || c.width;
  // El grosor se mide sobre lo que se ve, para que el pincel se sienta igual en cualquier foto.
  const w = Math.max(1, brush.size * (c.width / shown));
  const erase = brush.mode === "erase";
  for (const [ctx, color, op] of [
    [brush.view, "#ff3366", erase ? "destination-out" : "source-over"],
    [brush.data, erase ? "#000" : "#fff", "source-over"],
  ]) {
    ctx.globalCompositeOperation = op;
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.lineWidth = w;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.beginPath();
    if (brush.last) {
      ctx.moveTo(brush.last[0], brush.last[1]);
      ctx.lineTo(p[0], p[1]);
      ctx.stroke();
    } else {
      ctx.arc(p[0], p[1], w / 2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalCompositeOperation = "source-over";
  }
  brush.last = p;
  if (!erase) brush.painted = true;
}

/* ---------- Zoom y desplazamiento de la imagen a editar ---------- */

// Al pintar, el recuadro es una ventana fija y la imagen se amplía y se arrastra dentro. Como el
// trazo se calcula contra el rectángulo real del lienzo, el zoom sale gratis: cuanto más cerca,
// menos píxeles reales cubre el mismo pincel, y por eso se puede afinar tanto.
const view = { zoom: 1, min: 1, x: 0, y: 0, panning: false, from: null };

function applyView() {
  $("cropPan").style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.zoom})`;
  // El porcentaje se cuenta desde «imagen entera a la vista», que es lo que el usuario llama 100 %.
  $("zoomOut2").textContent = Math.round((view.zoom / view.min) * 100) + "%";
  renderBrushSize();
}

function clampPan() {
  const crop = $("crop"), pan = $("cropPan");
  const w = pan.offsetWidth * view.zoom, h = pan.offsetHeight * view.zoom;
  const cw = crop.clientWidth, ch = crop.clientHeight;
  view.x = w <= cw ? (cw - w) / 2 : Math.min(0, Math.max(cw - w, view.x));
  view.y = h <= ch ? (ch - h) / 2 : Math.min(0, Math.max(ch - h, view.y));
}

function renderNoPaint(m) {
  $("noPaintWhy").textContent = m.engine === "browser"
    ? `${m.name} se ejecuta dentro del navegador y no puede pintar zonas concretas: reescribe la imagen entera.`
    : `${m.name} solo crea imágenes desde texto, no puede pintar sobre una que ya tengas.`;
  const picks = $("noPaintPicks");
  picks.replaceChildren(...MODELS.filter((x) => x.inpaint).map((x) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "tool";
    b.textContent = x.short;
    b.title = x.desc;
    b.addEventListener("click", () => { selectModel(x.id); setMode("edit"); });
    return b;
  }));
}

/* La vista ampliada no duplica nada: se mudan el recuadro y la barra del pincel al diálogo y
   vuelven a su sitio al cerrar, así que el lienzo y lo ya pintado siguen siendo los mismos. */
function openBig() {
  if ($("bigDlg").open) return;
  $("bigStage").append($("crop"));
  $("bigTools").append($("brushBar"));
  $("bigDlg").showModal();
  requestAnimationFrame(resetView);
}

function closeBig() {
  if ($("bigDlg").open) $("bigDlg").close();
}

function restoreBig() {
  $("dropPreview").prepend($("crop"));
  $("inputBlock").insertBefore($("brushBar"), $("cropHint"));
  requestAnimationFrame(resetView);
}

/** Zoom con el que la imagen entera cabe en la ventana: es el punto de partida y el mínimo. */
function fitZoom() {
  const crop = $("crop"), pan = $("cropPan");
  const w = pan.offsetWidth, h = pan.offsetHeight;
  if (!w || !h) return 1;
  return Math.min(1, crop.clientWidth / w, crop.clientHeight / h);
}

function resetView() {
  view.min = fitZoom();
  view.zoom = view.min;
  view.x = view.y = 0;
  clampPan();
  applyView();
}

function zoomAt(factor, clientX, clientY) {
  const crop = $("crop").getBoundingClientRect();
  const px = clientX - crop.left, py = clientY - crop.top;
  const z = Math.min(24 * view.min, Math.max(view.min, view.zoom * factor));
  const k = z / view.zoom;
  // El punto bajo el cursor se queda donde está
  view.x = px - (px - view.x) * k;
  view.y = py - (py - view.y) * k;
  view.zoom = z;
  view.touched = true;
  clampPan();
  applyView();
}

/** Cuántos píxeles reales de la imagen cubre el pincel con el zoom actual. */
function brushRealPx() {
  const c = $("maskCanvas");
  const shown = c.getBoundingClientRect().width;
  return shown > 0 ? Math.max(1, Math.round(brush.size * (c.width / shown))) : brush.size;
}

function renderBrushSize() {
  if (!state.input) return;
  $("brushSizeOut").textContent = `${brush.size} · ${brushRealPx()} px`;
  const ring = $("brushRing");
  ring.style.width = ring.style.height = brush.size + "px";
}

/** Null si no hay nada pintado, incluso si se pintó y luego se borró todo. */
function maskDataUrl() {
  if (!brush.data || !brush.painted) return null;
  const { width: w, height: h } = brush.data.canvas;
  const px = brush.data.getImageData(0, 0, w, h).data;
  for (let i = 0; i < px.length; i += 4) if (px[i] > 127) return brush.data.canvas.toDataURL("image/png");
  return null;
}

/** Tamaño de salida para editar con un modelo grande: el de la imagen, a ~1 megapíxel. */
function editSize(w, h, align = 16) {
  const s = Math.sqrt((1024 * 1024) / (w * h));
  const r = (x) => Math.max(256, Math.min(2048, Math.round((x * s) / align) * align));
  return [r(w), r(h)];
}

// ---------------------------------------------------------------- vistas
const VIEWS = ["unsupported", "needModel", "needLocal", "empty", "progress", "result"];
const showView = (name) => { for (const v of VIEWS) $(v).hidden = v !== name; };

function refreshView() {
  updateRunState();
  if (state.job) return showView("progress");
  if (state.current) return showView("result");
  if (cur().engine === "browser") {
    if (state.support?.reason) return showView("unsupported");
    if (state.model && state.model.status !== "ready") return showView("needModel");
  } else if (state.detected.state !== "ok" || !state.local[cur().id]?.serverReady) {
    return showView("needLocal");
  }
  showView("empty");
}

function showError(msg) {
  $("error").textContent = msg;
  $("error").hidden = !msg;
}

// ---------------------------------------------------------------- ejecución
async function run() {
  if (state.job) return;
  showError("");
  const m = cur();
  const edit = state.mode === "edit";
  const prompt = $("prompt").value.trim();
  if (edit && !state.input) { toast("Sube la imagen que quieres editar."); $("drop").focus(); return; }
  if (!prompt) { toast(edit ? "Escribe qué quieres cambiar." : "Escribe una descripción."); $("prompt").focus(); return; }

  const negative = m.negative ? $("negative").value.trim() : "";
  if (m.negative) store.set("negative:" + m.id, negative);

  // Traducción al inglés (Chrome, en el dispositivo). Se prepara durante el clic.
  const translating = $("translate").checked ? toEnglish(prompt).catch(() => null) : Promise.resolve(null);
  const translatingNeg = $("translate").checked && negative ? toEnglish(negative).catch(() => null) : Promise.resolve(null);

  if (m.engine === "browser") {
    if (state.support?.reason || state.downloading) return;
    if (state.model?.status !== "ready" && !(await downloadKlein())) return;
  } else {
    if (state.downloading) return;
    await pollLocal(true);
    const ls = state.local[m.id];
    if (state.detected.state !== "ok" && (!ls?.hasFolder || ls.program === false || (!ls.folderReady && !ls.serverReady))) {
      await setupAll();
      if (state.detected.state !== "ok") return;
    }
    if (!state.local[m.id]?.serverReady && !state.local[m.id]?.folderReady) { if (!(await downloadLocal(m.id))) return; }
    if (state.detected.state !== "ok") {
      showError(state.detected.state === "blocked"
        ? "stable-diffusion.cpp no deja entrar a esta web. Ciérralo y ábrelo con start-server.bat (la web ya lo configuró), o pulsa Configurar."
        : `Falta arrancar el motor: haz doble clic en «${L.launcherName()}» dentro de la carpeta «${state.folderName || "de AI Image"}» y vuelve a pulsar. (Si ya estaba abierto, ciérralo y ábrelo así.)`);
      return;
    }
    if (!state.local[m.id]?.serverReady) {
      try { await fetch(L.getUrl() + "/sdcpp/v1/models/refresh", { method: "POST" }); } catch {}
      await pollLocal(true);
    }
  }

  const steps = Number($("steps").value);
  const seedTxt = $("seed").value.trim();
  const seed = seedTxt === "" ? Math.floor(Math.random() * 2 ** 31) : Math.max(0, parseInt(seedTxt, 10) || 0);
  const reference = edit ? state.input.blob : null;
  let [width, height] = $("size").value.split("x").map(Number);
  if (edit && m.engine === "local") [width, height] = editSize(state.input.w, state.input.h, L.MODELS[m.id]?.align || 16);
  // Algunos modelos exigen múltiplos de 32 también al generar
  const al = L.MODELS[m.id]?.align;
  if (al && m.engine === "local") { width = Math.round(width / al) * al; height = Math.round(height / al) * al; }
  const guidance = m.guidance ? Number($("guidance").value) : undefined;
  const strength = edit && m.strength ? Number($("strength").value) : undefined;
  const hires = m.engine === "local" && $("hq").checked ? hiresFor(steps, Number(store.get("hqScale", 2))) : null;

  const ctrl = new AbortController();
  state.job = { ctrl, steps, runStart: null, firstFraction: 0, t0: performance.now() };
  setProgress({ text: $("translate").checked ? "Traduciendo el prompt…" : "Preparando el modelo…", fraction: null });
  refreshView();
  renderModel();
  renderLocal();

  const english = await translating;
  const promptUsed = english && english.trim() && english.trim() !== prompt ? english.trim() : prompt;

  // Si se pidió traducir y no se pudo, el prompt llegaría en español y el modelo haría poco caso.
  // Antes eso pasaba en silencio y la imagen salía igual: ahora se avisa y decide el usuario.
  if ($("translate").checked && promptUsed === prompt && !TR.looksEnglish(prompt)) {
    setProgress({ text: "", fraction: null });
    const go = await confirmDialog(
      "El prompt iría en español",
      "No se pudo traducir, así que el modelo recibiría el texto en español y es casi seguro que no haga lo que le pides: estos modelos entienden el inglés mucho mejor. Descarga el traductor desde «Traducir al inglés», o escribe el prompt en inglés.",
      "Generar igualmente",
    );
    if (!go) { finishJob(); return; }
  }
  const englishNeg = await translatingNeg;
  const negativeUsed = englishNeg && englishNeg.trim() ? englishNeg.trim() : negative;
  const meta = { mode: state.mode, model: m.id, prompt, promptUsed, width, height, steps, size: $("size").value, inputBlob: reference,
    ...(hires ? { hires: { scale: hires.scale, upscaler: hires.upscaler, strength: hires.strength } } : {}) };

  try {
    const out = m.engine === "browser"
      ? await E.run({ prompt: promptUsed, width, height, steps, seed, reference, signal: ctrl.signal, onEvent: onKleinEvent })
      : await L.run(m.id, { prompt: promptUsed, negative: negativeUsed, width, height, steps, seed, guidance, strength, reference,
          mask: edit && m.inpaint ? maskDataUrl() : null, hires,
          signal: ctrl.signal, detected: state.detected, onEvent: (p) => setProgress(p) });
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
    else { console.error(err); showError(friendlyError(err, m)); }
  }
}

// ---------------------------------------------------------------- traducción (Chrome, en el dispositivo)
const translators = {};
const within = (ms, p) => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error("timeout")), ms))]);
/* ---------- Traductor local: estado en pantalla ---------- */

let trBusy = false;
let trError = null;
let trCached = false;

function renderTr(err) {
  if (err !== undefined) trError = err;
  const dot = $("trDot"), st = $("trState"), btn = $("trGet");
  dot.className = "dot";
  btn.hidden = true;
  if (TR.isLoaded()) {
    dot.classList.add("ok");
    st.textContent = "Traductor listo · ya funciona sin conexión";
  } else if (trCached) {
    dot.classList.add("busy");
    st.textContent = "Traductor ya descargado · cargándolo…";
  } else if (trBusy) {
    dot.classList.add("busy");
    st.textContent = "Descargando el traductor…";
  } else if (trError) {
    dot.classList.add("bad");
    st.textContent = "No se pudo descargar: " + trError;
    btn.hidden = false;
    btn.textContent = "Reintentar";
  } else {
    st.textContent = "Traductor sin descargar · unos 80 MB, una sola vez";
    btn.hidden = false;
    btn.textContent = "Descargar traductor";
  }
}

function trProgress(f) {
  const pct = Math.round(f * 100);
  $("trDlBox").hidden = f >= 1;
  $("trDlBar").style.width = pct + "%";
  $("trDlText").textContent = `Descargando el traductor… ${pct}%`;
}

async function toEnglish(text) {
  try { return await within(90000, toEnglishInner(text)); }
  catch { toast("No se pudo traducir el prompt; se usa tal cual."); return null; }
}
async function toEnglishInner(text) {
  if (TR.looksEnglish(text)) return null;
  // Primero el traductor propio: funciona en cualquier navegador y, una vez descargado, sin red.
  try {
    const out = await TR.translate(text, (f) => {
      if (state.job) setProgress({ text: `Descargando el traductor ${Math.round(f * 100)}%`, fraction: f });
      trProgress(f);
    });
    renderTr();
    if (out) return out;
  } catch (e) {
    renderTr(String(e?.message || e));
  }
  return await chromeTranslate(text);
}

/** Respaldo: el traductor que trae Chrome, por si el modelo propio no se puede descargar. */
async function chromeTranslate(text) {
  if (!("Translator" in self)) return null;
  let source = "es";
  if ("LanguageDetector" in self) {
    try {
      const det = await within(4000, LanguageDetector.create());
      const [top] = await within(4000, det.detect(text));
      if (top?.detectedLanguage === "en" && top.confidence > 0.5) return null;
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

function friendlyError(err, m) {
  const msg = String(err?.message || err);
  if (m.engine === "local") {
    if (/fetch|network/i.test(msg)) return "Se perdió la conexión con stable-diffusion.cpp. ¿Sigue abierto? " + msg;
    if (/memory|alloc|vram/i.test(msg)) return "Tu equipo se quedó sin memoria para este modelo. Prueba un tamaño más pequeño. (" + msg + ")";
    return "stable-diffusion.cpp no pudo terminar: " + msg;
  }
  if (/device.?lost|out of memory|OutOfMemory|allocation|createBuffer/i.test(msg))
    return "La GPU se quedó sin memoria. Prueba un tamaño más pequeño, cierra otras pestañas pesadas y vuelve a intentarlo.";
  if (/fetch|network|Load failed/i.test(msg))
    return "Falló una descarga (" + msg + "). Comprueba tu conexión y vuelve a intentarlo.";
  return "Algo falló al ejecutar el modelo: " + msg;
}

function onKleinEvent(ev) {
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
  }
  setProgress({ text, fraction, stage: ev.stage === "denoise" ? "sampling" : ev.stage });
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
  if (job && stage === "sampling" && determinate) {
    if (job.runStart === null || fraction < job.firstFraction) { job.runStart = performance.now(); job.firstFraction = fraction; }
    else if (fraction > job.firstFraction) {
      const per = (performance.now() - job.runStart) / (fraction - job.firstFraction);
      eta = `Quedan ~${fmtTime(((1 - fraction) * per) / 1000)}`;
    }
  } else if (stage && /weights|text-encoder|embeddings|preparing/.test(stage)) {
    eta = "La primera imagen tarda más: hay que cargar el modelo en la GPU.";
  }
  $("progressEta").textContent = eta;
}

function finishJob() {
  state.job = null;
  refreshView();
  renderModel();
  renderLocal();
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
  const mname = item.model ? modelById(item.model).name : "";
  const secs = item.elapsed ? ` · ${item.elapsed} s` : "";
  $("resultInfo").innerHTML =
    `<strong>${kind}</strong>${mname ? " · " + escapeHtml(mname) : ""} · ${item.width}×${item.height} · ${item.steps} pasos · semilla ${item.seed}${secs}` +
    (item.hires ? ` · <span class="ok-text">mejorada ×${String(item.hires.scale).replace(".", ",")} con ${escapeHtml(item.hires.upscaler)}</span>` : "") + `<br>` +
    `<span title="${escapeHtml(item.prompt)}">${escapeHtml(truncate(item.prompt, 120))}</span>` +
    // Siempre se enseña lo que recibió el modelo: es lo primero que hay que mirar cuando el
    // resultado no se parece a lo pedido, y si fue en español ya explica casi siempre el porqué.
    (item.promptUsed
      ? `<br><span class="${TR.looksEnglish(item.promptUsed) ? "muted" : "warn-text"}" title="${escapeHtml(item.promptUsed)}">` +
        `Enviado al modelo: ${escapeHtml(truncate(item.promptUsed, 120))}` +
        (TR.looksEnglish(item.promptUsed) ? "" : " · sin traducir, por eso puede no hacerte caso") +
        `</span>` : "");
  $("downloadBtn").href = state.resultUrl;
  $("downloadBtn").download = `ai-image_${item.model || item.mode}_${item.seed}.png`;
  showError("");
  showView("result");
  renderHistory();
}

function reuse(item) {
  if (!item) return;
  if (item.model && MODELS.some((m) => m.id === item.model)) selectModel(item.model);
  setMode(item.mode || "generate");
  $("prompt").value = item.prompt;
  if (item.size && [...$("size").options].some((o) => o.value === item.size)) $("size").value = item.size;
  $("steps").value = item.steps;
  $("stepsOut").textContent = $("steps").value;
  $("seed").value = item.seed;
  if (item.inputBlob) setInput(item.inputBlob, "original.png");
  updateRunState();
  toast("Ajustes cargados, semilla incluida.");
}

function useAsInput(item) {
  if (!item) return;
  if (!cur().modes.includes("edit")) selectModel(state.local["flux-kontext"]?.serverReady ? "flux-kontext" : "klein");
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
    const label = item.model && modelById(item.model)?.id === item.model ? modelById(item.model).short : item.mode === "edit" ? "Edición" : "Generada";
    el.innerHTML =
      `<img src="${url}" alt="" loading="lazy">` +
      `<span class="tmodel">${escapeHtml(label)}</span>` +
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
  toastTimer = setTimeout(() => t.classList.remove("show"), 3500);
}


/* ---------- Mejorar calidad (segunda pasada) ---------- */

// La imagen se amplía con un escalador (4x-UltraSharp) y el mismo modelo la repasa a más
// resolución: ahí aparecen el detalle fino de piel, pelo, ojos o texto que a 1 MP no cabe.
const hq = { up: null, busy: false };

async function refreshUpscaler() {
  try { hq.up = await L.upscalerState(); } catch { hq.up = null; }
  renderHq();
  return hq.up;
}

function renderHq() {
  const m = cur();
  const local = m.engine === "local";
  $("hqBox").hidden = !local;
  $("hqOpts").hidden = !$("hq").checked;
  const scale = String(store.get("hqScale", 2));
  for (const b of document.querySelectorAll("#hqOpts [data-scale]")) b.setAttribute("aria-pressed", String(b.dataset.scale === scale));
  $("hqDetailOut").textContent = Number($("hqDetail").value).toFixed(2);
  const u = hq.up, dot = $("hqDot"), st = $("hqState"), get = $("hqGet");
  get.hidden = true;
  dot.className = "dot";
  if (hq.busy) {
    dot.classList.add("busy");
    st.textContent = "Descargando el mejorador…";
  } else if (!u) {
    st.textContent = "Comprobando el mejorador…";
  } else if (u.name) {
    dot.classList.add("ok");
    st.textContent = `Amplía con ${u.name}`;
  } else if (u.file) {
    dot.classList.add("busy");
    st.textContent = u.server
      ? `Descargado, pero el motor no lo ve: cierra la ventana del motor y vuelve a abrir «${L.launcherName()}».`
      : "Descargado. Arranca el motor para usarlo.";
  } else {
    dot.classList.add("bad");
    st.textContent = `Sin el mejorador se amplía con Lanczos, que da peor resultado.`;
    get.hidden = false;
    get.textContent = u.have > 0 ? "Continuar descarga" : `Descargar el mejorador (${E.fmtBytes(u.size)})`;
  }
}

async function getUpscaler() {
  if (hq.busy || state.downloading) return;
  const saved = await L.savedFolder();
  if (!saved || !(await L.folderAccess(true))) {
    if (L.missingFolder()) toast(L.folderGoneMsg(L.missingFolder()));
    if (!(await chooseFolder())) return;
  }
  hq.busy = true; renderHq();
  const ctrl = new AbortController();
  state.downloading = { ctrl, id: "upscaler", kind: "upscaler" };
  try {
    await L.downloadUpscaler({ signal: ctrl.signal, onProgress: (p) => {
      $("hqState").textContent = p.wait ? `${p.reason}. Sigue sola en ${p.wait} s.` : `Descargando el mejorador… ${Math.floor((p.loaded / p.total) * 100)} %`;
    } });
    toast(`Mejorador descargado. Si el motor ya estaba abierto, ciérralo y vuelve a abrir «${L.launcherName()}» para que lo vea.`);
  } catch (e) { showError("No se pudo descargar el mejorador: " + (e?.message || e)); }
  finally { hq.busy = false; state.downloading = null; await refreshUpscaler(); }
}

/** Opciones de la segunda pasada para una petición, o null si no toca. */
function hiresFor(steps, scale) {
  const u = hq.up;
  return {
    upscaler: u?.name || "Lanczos",
    scale,
    steps: Math.max(8, Math.round(steps * 0.5)),
    strength: Number($("hqDetail").value),
  };
}

/** «Mejorar calidad» sobre una imagen ya hecha: entra como punto de partida casi sin tocar y todo el
 *  trabajo lo hace la segunda pasada. Sirve para cualquier imagen del historial, también de Klein. */
async function improveItem(item) {
  if (!item || state.job || state.downloading) return;
  showError("");
  const gen = (id) => { const x = modelById(id); return x && x.engine === "local" && x.modes.includes("generate") ? x : null; };
  const m = gen(item.model) || gen(cur().id) || ["qwen21-omni", "chroma", "flux-dev"].map(gen).find((x) => x && state.local[x.id]?.serverReady);
  if (!m) { toast("Para mejorar la calidad hace falta un modelo de tu equipo que genere: Qwen-Image 2.1, Chroma o FLUX.1 [dev]."); return; }
  await pollLocal(true);
  if (state.detected.state !== "ok") {
    showError(`Falta arrancar el motor: haz doble clic en «${L.launcherName()}» dentro de tu carpeta y vuelve a pulsar.`);
    return;
  }
  if (!state.local[m.id]?.serverReady) { toast(`${m.name} no está descargado en tu carpeta. Elige otro modelo o descárgalo.`); return; }
  await refreshUpscaler();
  const lm = L.MODELS[m.id], al = lm.align || 16;
  const width = Math.round(item.width / al) * al, height = Math.round(item.height / al) * al;
  const scale = Math.round(Math.min(Number(store.get("hqScale", 2)), 2560 / Math.max(width, height)) * 100) / 100;
  if (scale < 1.2) { toast("Esta imagen ya es grande: ampliarla más la haría demasiado pesada para el motor."); return; }
  const steps = lm.defaults.steps;
  const prompt = item.promptUsed || item.prompt || "";
  const ctrl = new AbortController();
  state.job = { ctrl, steps, runStart: null, firstFraction: 0, t0: performance.now() };
  setProgress({ text: `Mejorando la calidad con ${m.short}…`, fraction: null });
  refreshView(); renderModel(); renderLocal();
  try {
    const hires = hiresFor(steps, scale);
    const out = await L.run(m.id, {
      prompt, negative: "", width, height, steps, seed: item.seed ?? Math.floor(Math.random() * 2 ** 31),
      guidance: lm.defaults.guidance, improve: item.blob, hires,
      signal: ctrl.signal, detected: state.detected, onEvent: (p) => setProgress(p),
    });
    const elapsed = (performance.now() - state.job.t0) / 1000;
    const next = {
      id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6), created: Date.now(),
      mode: item.mode, model: m.id, prompt: item.prompt, promptUsed: prompt, steps, size: item.size,
      improvedFrom: item.id, hires: { scale, upscaler: hires.upscaler, strength: hires.strength },
      seed: out.seed, width: out.width, height: out.height, elapsed: Math.round(elapsed * 10) / 10, blob: out.blob,
    };
    state.history.unshift(next);
    db.put(next).catch(() => toast("No se pudo guardar en el historial."));
    finishJob();
    showItem(next);
  } catch (err) {
    const aborted = ctrl.signal.aborted || err?.name === "AbortError";
    finishJob();
    if (aborted) toast("Cancelado.");
    else { console.error(err); showError(friendlyError(err, m)); }
  }
}

/* ---------- Descargar todo ---------- */

// Todo seguido, con una sola barra. El avance se suma en bytes de verdad (no en porcentajes por
// pieza), que es lo que permite dar una velocidad y un tiempo restante que no mientan.
const TR_BYTES = 80e6;
const dl = { running: false, ctrl: null, items: [], total: 0, done: 0, samples: [], now: "", err: "", errors: {}, waitUntil: 0, waitWhy: "", tick: 0 };

function fmtEta(s) {
  if (!isFinite(s) || s < 0) return "calculando…";
  s = Math.round(s);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60), h = Math.floor(m / 60);
  if (h) return `${h} h ${String(m % 60).padStart(2, "0")} min`;
  return `${m} min ${String(s % 60).padStart(2, "0")} s`;
}

/** Qué hay que bajar y cuánto falta de cada cosa. */
async function buildAllItems() {
  await pollLocal(true);
  const items = [];
  const trHave = TR.isLoaded() || (await TR.isCached());
  items.push({ key: "tr", name: "Traductor español → inglés", where: "navegador", size: TR_BYTES, missing: trHave ? 0 : TR_BYTES });
  const km = state.model || {};
  const kTotal = km.total || E.TOTAL_BYTES || 0;
  items.push({ key: "klein", name: "FLUX.2 Klein 4B", where: "navegador", size: kTotal,
    missing: km.status === "ready" ? 0 : Math.max(0, kTotal - (km.bytes || 0)) });
  const anyLocal = Object.values(state.local || {}).find((x) => x) || {};
  const serverUp = state.detected?.state === "ok";
  if (L.canInstallProgram()) {
    const have = serverUp || anyLocal.program === true;
    items.push({ key: "program", name: "Motor stable-diffusion.cpp", where: "tu equipo", size: L.programSize(), missing: have ? 0 : L.programSize() });
  }
  const up = await L.upscalerState().catch(() => null);
  if (up) items.push({ key: "upscaler", name: "Mejorador de calidad (4x-UltraSharp)", where: "tu equipo", size: up.size,
    missing: up.file || up.name ? 0 : up.size - (up.have || 0) });
  const localIds = MODELS.filter((m) => m.engine === "local").map((m) => m.id);
  for (const it of await L.plan(localIds)) {
    const m = modelById(it.id);
    const ready = state.local[it.id]?.serverReady || state.local[it.id]?.folderReady;
    items.push({ key: it.id, name: m.name, where: "tu equipo", size: it.size, missing: ready ? 0 : it.missing });
  }
  for (const it of items) {
    it.pick = it.missing > 0;
    it.state = it.missing > 0 ? "todo" : "have";
    // El motivo del último fallo se conserva al recalcular la lista: antes se perdía y solo
    // quedaba un «no se pudo descargar» sin explicación.
    if (it.missing > 0 && dl.errors[it.key]) { it.state = "bad"; it.err = dl.errors[it.key]; }
    if (!it.missing) delete dl.errors[it.key];
  }
  return items;
}

function renderAll() {
  const list = $("allList");
  list.replaceChildren(...dl.items.map((it) => {
    const li = document.createElement("li");
    li.className = "all-item " + ({ have: "have", ok: "ok", run: "run", bad: "bad" }[it.state] || "");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = it.pick;
    cb.disabled = dl.running || it.state === "have";
    cb.addEventListener("change", () => { it.pick = cb.checked; renderAll(); });
    const nm = document.createElement("span");
    nm.className = "nm";
    nm.append(it.name, Object.assign(document.createElement("span"), { className: "where", textContent: it.where }));
    const sz = Object.assign(document.createElement("span"), { className: "sz",
      textContent: it.missing > 0 && it.missing < it.size ? `${E.fmtBytes(it.missing)} de ${E.fmtBytes(it.size)}` : E.fmtBytes(it.size) });
    const st = Object.assign(document.createElement("span"), { className: "st", textContent: ({
      have: "Ya lo tienes", todo: it.pick ? (it.missing < it.size ? "Pendiente · continúa donde se quedó" : "Pendiente") : "No se descargará",
      run: "Descargando…", ok: "Descargado", bad: "Falló: " + (it.err || "") + (dl.running ? "" : " · Se reintentará al pulsar"), wait: "En cola",
    })[it.state] || "" });
    li.append(cb, nm, sz, st);
    return li;
  }));
  const todo = dl.items.filter((it) => it.pick && it.state !== "have" && it.state !== "ok");
  const sum = todo.reduce((a, it) => a + it.missing, 0);
  $("allSum").innerHTML = dl.running ? "" : sum
    ? `Se van a descargar <b>${todo.length}</b> ${todo.length === 1 ? "cosa" : "cosas"}: <b>${E.fmtBytes(sum)}</b> en total.`
    : "Ya tienes todo lo marcado.";
  $("allGo").disabled = dl.running || !sum;
  $("allGo").textContent = dl.items.some((it) => it.missing > 0 && it.missing < it.size) ? "Continuar descarga" : "Descargar todo";
  $("allPause").hidden = !dl.running;
  $("allErr").hidden = !dl.err;
  $("allErr").textContent = dl.err;
  renderAllProgress();
}

function renderAllProgress() {
  const on = dl.running || dl.done > 0;
  $("allProg").hidden = !on;
  const frac = dl.total ? Math.min(1, dl.done / dl.total) : 0;
  const t = performance.now() / 1000;
  const old = dl.samples.find((x) => t - x[0] <= 10) || dl.samples[0];
  const speed = old && t - old[0] > 0.5 ? (dl.done - old[1]) / (t - old[0]) : 0;
  $("allBar").style.width = (frac * 100).toFixed(1) + "%";
  $("allDone").textContent = `${E.fmtBytes(dl.done)} de ${E.fmtBytes(dl.total)} · ${Math.floor(frac * 100)} %`;
  $("allSpeed").textContent = dl.running ? (speed > 0 ? `${E.fmtBytes(speed)}/s` : "") : "";
  const waiting = dl.running && dl.waitUntil > Date.now();
  $("allEta").textContent = dl.running
    ? (waiting ? `esperando ${Math.ceil((dl.waitUntil - Date.now()) / 1000)} s` : "quedan " + fmtEta(speed > 0 ? (dl.total - dl.done) / speed : NaN))
    : (frac >= 1 ? "terminado" : "en pausa");
  $("allNow").textContent = !dl.running ? "" : waiting
    ? `${dl.now}: ${dl.waitWhy}. Sigue sola en ${Math.ceil((dl.waitUntil - Date.now()) / 1000)} s, desde donde iba.`
    : dl.now;
  // El botón de arriba enseña cómo va aunque la ventana esté cerrada
  const bar = $("allOpenBar");
  bar.hidden = !dl.running;
  bar.firstElementChild.style.width = (frac * 100).toFixed(1) + "%";
  $("allOpenText").textContent = dl.running
    ? `Descargando ${Math.floor(frac * 100)} %${speed > 0 ? " · " + fmtEta((dl.total - dl.done) / speed) : ""}`
    : "Descargar todo";
}

function bumpAll(delta) {
  if (!(delta > 0)) return;
  dl.done += delta;
  const t = performance.now() / 1000;
  dl.samples.push([t, dl.done]);
  while (dl.samples.length > 2 && t - dl.samples[0][0] > 12) dl.samples.shift();
  renderAllProgress();
}

async function openAll() {
  $("allDlg").showModal();
  if (!dl.running) {
    dl.err = "";
    $("allList").replaceChildren(Object.assign(document.createElement("li"), { className: "hint-left", textContent: "Comprobando qué tienes ya…" }));
    dl.items = await buildAllItems();
  }
  renderAll();
}

async function runAll() {
  if (dl.running || state.downloading) return;
  const todo = dl.items.filter((it) => it.pick && it.missing > 0 && it.state !== "ok");
  if (!todo.length) return;
  // La carpeta se pide lo primero, mientras el clic todavía cuenta como gesto del usuario.
  if (todo.some((it) => it.where === "tu equipo")) {
    if (!L.canUseFolders()) { dl.err = "Tu navegador no deja conectar carpetas: usa Chrome o Edge para descargar los modelos de tu equipo."; renderAll(); return; }
    const saved = await L.savedFolder();
    if (!saved) { if (!(await chooseFolder())) return; }
    else if (!(await L.folderAccess(true))) {
      // Si la carpeta ha desaparecido se pide otra en el acto, aún dentro del clic; antes se
      // intentaba igual y cada modelo fallaba con un NotFoundError en inglés.
      if (!L.missingFolder()) { dl.err = "Necesito permiso para escribir en la carpeta."; renderAll(); return; }
      toast(L.folderGoneMsg(L.missingFolder()));
      if (!(await chooseFolder())) { dl.err = L.folderGoneMsg(L.missingFolder() || saved.name); renderAll(); return; }
    }
    dl.errors = {};
    dl.items = await buildAllItems();
    for (const it of dl.items) if (!todo.some((x) => x.key === it.key)) it.pick = false;
  }
  const run = dl.items.filter((it) => it.pick && it.missing > 0);
  const ctrl = new AbortController();
  Object.assign(dl, { running: true, ctrl, err: "", done: 0, samples: [], total: run.reduce((a, it) => a + it.missing, 0) });
  for (const it of run) { it.state = "wait"; it._missing0 = it.missing; }
  state.downloading = { ctrl, id: "all", kind: "all" };
  renderModels(); renderLocal(); renderModel();
  addEventListener("beforeunload", warnUnload);
  dl.tick = setInterval(renderAllProgress, 1000);
  try {
    for (const it of run) {
      if (ctrl.signal.aborted) break;
      it.state = "run";
      dl.now = it.name;
      renderAll();
      let last = null;
      const track = (loaded, file, p) => {
        if (last === null) last = loaded;
        bumpAll(loaded - last);
        last = loaded;
        if (file) dl.now = `${it.name} · ${file}`;
        if (p?.wait) { dl.waitUntil = Date.now() + p.wait * 1000; dl.waitWhy = p.reason; }
        else if (p && !p.wait) dl.waitUntil = 0;
        renderAllProgress();
      };
      try {
        if (it.key === "tr") await TR.load((f) => track(f * TR_BYTES));
        else if (it.key === "klein") await E.downloadModel({ signal: ctrl.signal, onProgress: (p) => track(p.loaded, p.file, p) });
        else if (it.key === "program") await L.installProgram({ signal: ctrl.signal, onProgress: (p) => track(p.loaded, p.file, p) });
        else if (it.key === "upscaler") await L.downloadUpscaler({ signal: ctrl.signal, onProgress: (p) => track(p.loaded, p.file, p) });
        else await L.downloadModel(it.key, { signal: ctrl.signal, onProgress: (p) => track(p.loaded, p.file, p) });
        it.state = "ok";
        it.missing = 0;
        delete dl.errors[it.key];
        if (it.key === "tr") { trCached = false; renderTr(null); }
        if (it.key === "klein") await refreshModel();
      } catch (err) {
        if (err?.name === "AbortError" || ctrl.signal.aborted) { it.state = "todo"; break; }
        it.state = "bad";
        it.err = err?.message || String(err);
        dl.errors[it.key] = it.err;
      }
      dl.waitUntil = 0;
      // Se cuadra el total con lo que de verdad quedaba de esta pieza
      const doneSoFar = run.filter((x) => x.state === "ok").reduce((a, x) => a + x._missing0, 0);
      if (doneSoFar > dl.done) bumpAll(doneSoFar - dl.done);
      renderAll();
    }
  } finally {
    const paused = ctrl.signal.aborted;
    clearInterval(dl.tick);
    dl.waitUntil = 0;
    dl.running = false;
    state.downloading = null;
    removeEventListener("beforeunload", warnUnload);
    const bad = run.filter((it) => it.state === "bad");
    dl.err = bad.length ? `No se pudo terminar: ${bad.map((it) => it.name).join(", ")}. El motivo de cada uno está en la lista. Lo descargado se conserva: al volver a pulsar sigue desde ahí.` : "";
    await refreshModel();
    await pollLocal(true);
    await refreshUpscaler();
    renderTr(TR.isLoaded() ? null : undefined);
    dl.items = await buildAllItems();
    renderAll();
    renderModels(); renderLocal(); renderModel();
    if (paused) toast("Descarga en pausa. Pulsa «Continuar descarga» cuando quieras.");
    else if (!bad.length) toast(run.some((it) => it.where === "tu equipo")
      ? `Todo descargado. Arranca el motor con «${L.launcherName()}» en la carpeta.` : "Todo descargado.");
  }
}

function warnUnload(e) { e.preventDefault(); e.returnValue = ""; }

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

  $("dlBtn").addEventListener("click", () => (state.downloading?.id === "klein" ? state.downloading.ctrl.abort() : downloadKlein()));
  $("needDl").addEventListener("click", () => downloadKlein());
  $("delModel").addEventListener("click", removeModel);
  $("lcDlBtn").addEventListener("click", localButton);
  $("lcSetup").addEventListener("click", openLocalDialog);
  $("needLocalBtn").addEventListener("click", setupAll);
  $("needLocalMore").addEventListener("click", openLocalDialog);
  $("pickFolder").addEventListener("click", async () => {
    if (await chooseFolder()) { $("localDlg").close(); continueSetup(); }
  });
  $("forgetFolder").addEventListener("click", async () => { await L.forgetFolder(); await pollLocal(true); toast("Carpeta olvidada."); });
  $("sdUrlSave").addEventListener("click", () => { L.setUrl($("sdUrl").value.trim() || "http://127.0.0.1:1234"); pollLocal(true); toast("Dirección guardada."); });
  $("localDlg").addEventListener("close", () => { pollLocal(true); refreshView(); });

  $("steps").addEventListener("input", () => { $("stepsOut").textContent = $("steps").value; store.set("steps:" + cur().id, Number($("steps").value)); });
  $("guidance").addEventListener("input", () => { $("guidanceOut").textContent = Number($("guidance").value).toFixed(1); store.set("guidance:" + cur().id, Number($("guidance").value)); });
  $("strength").addEventListener("input", () => { $("strengthOut").textContent = Number($("strength").value).toFixed(2); store.set("strength:" + cur().id, Number($("strength").value)); });

  // El preview vive dentro de un <label>, así que cada gesto del pincel tiene que frenarse aquí
  // o el navegador abriría el diálogo de archivos en mitad del trazo.
  const mc = $("maskCanvas");
  // Sin pincel (Klein, por ejemplo) arrastrar siempre mueve la imagen.
  const moving = (e) => !state.canPaint || brush.mode === "move" || e.button === 1 || e.shiftKey;
  mc.addEventListener("pointerdown", (e) => {
    if (mc.hidden) return;
    e.preventDefault(); e.stopPropagation();
    try { mc.setPointerCapture(e.pointerId); } catch {}
    if (moving(e)) {
      view.panning = true;
      view.from = [e.clientX - view.x, e.clientY - view.y];
      $("crop").classList.add("grabbing");
      return;
    }
    brush.drawing = true;
    brush.last = null;
    strokeTo(brushPoint(e));
  });
  mc.addEventListener("pointermove", (e) => {
    if (!mc.hidden && state.canPaint && brush.mode !== "move") {
      const crop = $("crop").getBoundingClientRect(), ring = $("brushRing");
      ring.style.left = `${e.clientX - crop.left}px`;
      ring.style.top = `${e.clientY - crop.top}px`;
      ring.hidden = false;
    }
    if (view.panning) {
      e.preventDefault(); e.stopPropagation();
      view.x = e.clientX - view.from[0];
      view.y = e.clientY - view.from[1];
      clampPan();
      applyView();
      return;
    }
    if (!brush.drawing) return;
    e.preventDefault(); e.stopPropagation();
    strokeTo(brushPoint(e));
  });
  for (const ev of ["pointerup", "pointercancel", "pointerleave"]) {
    mc.addEventListener(ev, (e) => {
      if (ev === "pointerleave") $("brushRing").hidden = true;
      if (!brush.drawing && !view.panning) return;
      e.preventDefault(); e.stopPropagation();
      brush.drawing = false;
      brush.last = null;
      view.panning = false;
      $("crop").classList.remove("grabbing");
    });
  }
  mc.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); });
  // La rueda hace zoom dentro de la ventana, así que hay que frenar el desplazamiento de la página.
  $("crop").addEventListener("wheel", (e) => {
    if (mc.hidden) return;
    e.preventDefault(); e.stopPropagation();
    zoomAt(e.deltaY < 0 ? 1.18 : 1 / 1.18, e.clientX, e.clientY);
  }, { passive: false });
  $("brushPaint").addEventListener("click", () => setTool("paint"));
  $("brushErase").addEventListener("click", () => setTool("erase"));
  $("brushMove").addEventListener("click", () => setTool("move"));
  $("brushClear").addEventListener("click", () => { resetMask(); setTool("paint"); });
  $("brushSize").addEventListener("input", () => { brush.size = Number($("brushSize").value); renderBrushSize(); });
  $("zoomIn").addEventListener("click", () => { const r = $("crop").getBoundingClientRect(); zoomAt(1.35, r.left + r.width / 2, r.top + r.height / 2); });
  $("zoomOut").addEventListener("click", () => { const r = $("crop").getBoundingClientRect(); zoomAt(1 / 1.35, r.left + r.width / 2, r.top + r.height / 2); });
  $("zoomReset").addEventListener("click", resetView);
  // El encaje depende del tamaño real de la imagen en pantalla, que solo se sabe cuando termina de cargar.
  $("inputImg").addEventListener("load", () => { if (!$("maskCanvas").hidden) requestAnimationFrame(resetView); });
  $("brushBig").addEventListener("click", openBig);
  $("allOpen").addEventListener("click", openAll);
  $("allClose").addEventListener("click", () => $("allDlg").close());
  $("allGo").addEventListener("click", runAll);
  $("allPause").addEventListener("click", () => dl.ctrl?.abort());
  $("cropExpand").addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); openBig(); });
  mc.addEventListener("dblclick", (e) => { e.preventDefault(); e.stopPropagation(); if (!$("bigDlg").open) openBig(); });
  $("bigClose").addEventListener("click", closeBig);
  $("bigDlg").addEventListener("close", restoreBig);
  // Atajos de pintor mientras la vista ampliada está abierta
  $("bigDlg").addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    const size = (d) => {
      const s = $("brushSize");
      s.value = Math.max(Number(s.min), Math.min(Number(s.max), Number(s.value) + d));
      s.dispatchEvent(new Event("input"));
    };
    if (!state.canPaint && "bem[]".includes(k)) return;
    if (k === "b") setTool("paint");
    else if (k === "e") setTool("erase");
    else if (k === "m") setTool("move");
    else if (k === "[") size(-Math.max(1, Math.round(brush.size * 0.2)));
    else if (k === "]") size(Math.max(1, Math.round(brush.size * 0.2)));
    else if (k === "0") resetView();
    else if (k === "+" || k === "=") $("zoomIn").click();
    else if (k === "-") $("zoomOut").click();
    else return;
    e.preventDefault();
  });
  $("size").addEventListener("change", () => store.set("size", $("size").value));
  $("translate").addEventListener("change", () => {
    store.set("translate", $("translate").checked);
    $("trBox").hidden = !$("translate").checked;
  });
  $("trGet").addEventListener("click", async () => {
    trBusy = true; renderTr(null);
    try { await TR.load(trProgress); } catch (e) { renderTr(String(e?.message || e)); }
    finally { trBusy = false; $("trDlBox").hidden = true; if (TR.isLoaded()) renderTr(null); else renderTr(); }
  });
  $("trRun").addEventListener("click", async () => {
    const t = $("trIn").value.trim() || $("trIn").placeholder;
    const out = $("trOut");
    out.textContent = "Traduciendo…";
    try {
      const norm = TR.normalize(t);
      const en = await TR.translate(t, trProgress);
      out.replaceChildren(
        `Normalizado: ${norm}`,
        document.createElement("br"),
        "Inglés: ",
        Object.assign(document.createElement("b"), { textContent: en || "(sin resultado)" }),
      );
      renderTr(null);
    } catch (e) {
      out.textContent = "Error: " + (e?.message || e);
      renderTr(String(e?.message || e));
    } finally {
      $("trDlBox").hidden = true;
    }
  });
  $("trIn").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); $("trRun").click(); } });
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
  $("improveBtn").addEventListener("click", () => improveItem(state.current));
  $("hq").addEventListener("change", () => { store.set("hq", $("hq").checked); renderHq(); if ($("hq").checked) refreshUpscaler(); });
  $("hqDetail").addEventListener("input", () => { store.set("hqDetail", Number($("hqDetail").value)); renderHq(); });
  for (const b of document.querySelectorAll("#hqOpts [data-scale]"))
    b.addEventListener("click", () => { store.set("hqScale", Number(b.dataset.scale)); renderHq(); });
  $("hqGet").addEventListener("click", getUpscaler);

  $("clearHistory").addEventListener("click", async () => {
    const ok = await confirmDialog("¿Borrar todo el historial?", "Se eliminarán las imágenes guardadas en este navegador. Los modelos no se borran.", "Borrar historial");
    if (!ok) return;
    try { await db.clear(); } catch {}
    state.history = [];
    state.current = null;
    renderHistory();
    refreshView();
    toast("Historial borrado.");
  });

  document.addEventListener("visibilitychange", () => { if (!document.hidden) pollLocal(true); });
  window.addEventListener("beforeunload", (e) => {
    if (state.downloading || state.job) { e.preventDefault(); e.returnValue = ""; }
  });
}

init();
