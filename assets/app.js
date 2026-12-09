/* AI Image Local — interfaz web.
 * La web solo es el mando: envía los trabajos al motor local (server/server.py)
 * que corre en tu GPU, y guarda el historial en este navegador (IndexedDB). */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  // ---------------------------------------------------------------- storage
  const store = {
    get(key, fallback) {
      try { const v = localStorage.getItem("aiimg:" + key); return v === null ? fallback : JSON.parse(v); }
      catch { return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem("aiimg:" + key, JSON.stringify(value)); } catch { /* sin almacenamiento */ }
    },
  };

  const db = {
    _p: null,
    open() {
      if (this._p) return this._p;
      this._p = new Promise((resolve, reject) => {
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
  const FALLBACK_MODELS = [
    { id: "flux-dev", name: "FLUX.1 [dev]", quant: "FP8", modes: ["generate"], image: "none",
      description: "Texto a imagen de alta calidad. Ideal para crear desde cero.", vram: "~16 GB",
      defaults: { steps: 28, guidance: 3.5, width: 1024, height: 1024 }, supports_negative: false, supports_size: true },
    { id: "flux-kontext", name: "FLUX.1 Kontext [dev]", quant: "FP8", modes: ["edit", "generate"], image: "optional",
      description: "Edita una imagen con instrucciones manteniendo personajes y estilo. Sin imagen, genera.", vram: "~16 GB",
      defaults: { steps: 28, guidance: 2.5, width: 1024, height: 1024 }, supports_negative: false, supports_size: true },
    { id: "qwen-edit", name: "Qwen-Image-Edit", quant: "NF4", modes: ["edit"], image: "required",
      description: "Edición semántica y de apariencia, y muy bueno editando texto dentro de la imagen.", vram: "~14 GB",
      defaults: { steps: 40, guidance: 4.0 }, supports_negative: true, supports_size: false },
  ];

  const EXAMPLES = {
    generate: [
      "Retrato de una anciana pescadora, luz de ventana, fotografía de 35 mm",
      "Ciudad flotante entre nubes al amanecer, ilustración detallada",
      "Taza de café humeante sobre una mesa de madera, estilo producto, fondo neutro",
      "Cartel minimalista que dice \"VERANO 2026\", tipografía grande, colores cálidos",
    ],
    edit: [
      "Cambia el fondo por una playa al atardecer",
      "Conviértelo en una acuarela suave",
      "Cambia el texto del cartel por \"ABIERTO\"",
      "Quita a la persona del fondo",
      "Ponle gafas de sol y una chaqueta de cuero",
    ],
  };

  const MODEL_SHORT = { "flux-dev": "FLUX dev", "flux-kontext": "Kontext", "qwen-edit": "Qwen Edit" };

  function defaultServer() {
    const { protocol, hostname, origin } = location;
    if (protocol.startsWith("http") && /^(localhost|127\.0\.0\.1|\[::1\])$/.test(hostname)) return origin;
    return "http://127.0.0.1:7860";
  }

  const state = {
    server: store.get("server", defaultServer()),
    connected: false,
    health: null,
    models: FALLBACK_MODELS,
    modelsLoaded: false,
    modelId: store.get("model", "flux-dev"),
    params: store.get("params", {}),
    input: null,          // { blob, url, name, w, h }
    job: null,            // { id, startedAt, runStart, firstStep }
    current: null,        // elemento del historial mostrado
    history: [],
    thumbUrls: new Map(),
    resultUrl: null,
    beforeUrl: null,
    healthTimer: null,
  };

  const model = () => state.models.find((m) => m.id === state.modelId) || state.models[0];

  // ---------------------------------------------------------------- API
  async function api(path, { method = "GET", body, timeout = 8000 } = {}) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeout);
    try {
      const res = await fetch(state.server.replace(/\/+$/, "") + path, { method, body, signal: ctrl.signal });
      const type = res.headers.get("content-type") || "";
      const data = type.includes("json") ? await res.json() : await res.blob();
      if (!res.ok) throw new Error((data && data.error) || `Error ${res.status}`);
      return data;
    } finally {
      clearTimeout(timer);
    }
  }

  // ---------------------------------------------------------------- conexión
  async function checkHealth() {
    clearTimeout(state.healthTimer);
    try {
      const h = await api("/api/health", { timeout: 3500 });
      state.health = h;
      if (!state.connected) {
        state.connected = true;
        if (!state.modelsLoaded) {
          try {
            const list = await api("/api/models");
            if (Array.isArray(list) && list.length) { state.models = list; state.modelsLoaded = true; }
          } catch { /* usamos la lista local */ }
          renderModels();
          applyModel(false);
        }
        refreshView();
      }
    } catch {
      const was = state.connected;
      state.connected = false;
      state.health = null;
      if (was || !state.job) refreshView();
    }
    renderConn();
    state.healthTimer = setTimeout(checkHealth, state.connected ? 10000 : 4000);
  }

  function fmtGB(bytes) { return bytes ? (bytes / 1024 ** 3).toFixed(1) + " GB" : "?"; }

  function renderConn() {
    const dot = $("connDot"), text = $("connText");
    dot.className = "dot";
    const h = state.health;
    if (state.connected && h) {
      const busy = h.busy || state.job;
      dot.classList.add(busy ? "busy" : "ok");
      const gpu = h.mock ? "Modo prueba" : (h.gpu || (h.device === "cpu" ? "CPU (sin GPU)" : h.device));
      text.textContent = `${busy ? "Trabajando" : "Conectado"} · ${gpu}`;
    } else {
      dot.classList.add("bad");
      text.textContent = "Motor desconectado";
    }
    const box = $("statusBox");
    if (state.connected && h) {
      box.innerHTML =
        `<b>Conectado</b> a ${escapeHtml(state.server)} · v${escapeHtml(h.version)}<br>` +
        `GPU: <b>${escapeHtml(h.gpu || h.device)}</b>` +
        (h.vram_total ? ` · VRAM libre ${fmtGB(h.vram_free)} de ${fmtGB(h.vram_total)}` : "") + "<br>" +
        `Modelo cargado: <b>${escapeHtml(nameOf(h.loaded_model) || "ninguno")}</b> · Memoria: ${escapeHtml(h.offload)}`;
    } else {
      box.innerHTML = `<b>Sin conexión</b> con ${escapeHtml(state.server)}. Comprueba que el motor está arrancado.`;
    }
    $("unloadBtn").disabled = !state.connected;
  }

  const nameOf = (id) => (state.models.find((m) => m.id === id) || {}).name;

  // ---------------------------------------------------------------- modelos
  function renderModels() {
    const wrap = $("models");
    wrap.innerHTML = "";
    for (const m of state.models) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "model";
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", String(m.id === state.modelId));
      b.dataset.id = m.id;
      const tags = [];
      if (m.modes.includes("generate")) tags.push("Generar");
      if (m.modes.includes("edit")) tags.push("Editar");
      b.innerHTML =
        `<span class="model-name">${escapeHtml(m.name)}</span>` +
        `<span class="model-quant">${escapeHtml(m.quant)}</span>` +
        `<span class="model-desc">${escapeHtml(m.description)}</span>` +
        `<span class="model-tags">${tags.map((t) => `<span class="pill">${t}</span>`).join("")}` +
        (m.vram ? `<span class="pill">VRAM ${escapeHtml(m.vram.split(" (")[0])}</span>` : "") + `</span>`;
      b.addEventListener("click", () => selectModel(m.id));
      wrap.appendChild(b);
    }
  }

  function selectModel(id) {
    if (id === state.modelId) return;
    state.modelId = id;
    store.set("model", id);
    renderModels();
    applyModel(true);
  }

  function modelParams(m) {
    const saved = state.params[m.id] || {};
    const d = m.defaults || {};
    return {
      steps: saved.steps ?? d.steps ?? 28,
      guidance: saved.guidance ?? d.guidance ?? 3.5,
      size: saved.size ?? `${d.width || 1024}x${d.height || 1024}`,
    };
  }

  function applyModel(announce) {
    const m = model();
    const p = modelParams(m);
    $("steps").value = p.steps;
    $("guidance").value = p.guidance;
    $("size").value = p.size;
    if (!$("size").value) $("size").value = "1024x1024";
    $("guidance").max = m.id === "qwen-edit" ? 8 : 10;
    $("guidanceLabel").textContent = m.id === "qwen-edit" ? "True CFG" : "Guía";
    syncOutputs();
    updateModeUI();
    if (announce && m.image === "none" && state.input) toast(`${m.name} no usa imagen de entrada: se ignorará.`);
  }

  function isEditing() {
    const m = model();
    return m.image === "required" || (m.image === "optional" && !!state.input);
  }

  function updateModeUI() {
    const m = model();
    const editing = isEditing();
    $("inputBlock").hidden = m.image === "none";
    $("inputLabel").textContent = m.image === "optional" ? "Imagen para editar (opcional)" : "Imagen para editar";
    $("promptLabel").textContent = editing ? "¿Qué quieres cambiar?" : "Describe la imagen";
    $("prompt").placeholder = editing
      ? "Cambia el cielo por una tormenta eléctrica, conserva a la persona igual"
      : "Un faro en un acantilado al atardecer, fotografía analógica, grano fino";
    $("negField").hidden = !m.supports_negative;
    $("sizeField").hidden = !m.supports_size || editing;
    $("runBtn").textContent = editing ? "Editar imagen" : "Generar imagen";
    $("emptyTitle").textContent = editing ? "Sube una imagen y di qué cambiar" : "Tu primera imagen aparecerá aquí";
    $("emptyText").textContent = editing
      ? "Arrástrala al panel, pégala con Ctrl+V o usa una del historial con «Editar esta imagen»."
      : "Elige un modelo, escribe lo que quieres y pulsa Generar.";
    renderChips(editing ? "edit" : "generate");
    updateRunState();
  }

  function renderChips(kind) {
    const wrap = $("chips");
    wrap.innerHTML = "";
    for (const text of EXAMPLES[kind].slice(0, 4)) {
      const c = document.createElement("button");
      c.type = "button";
      c.className = "chip";
      c.textContent = text.length > 34 ? text.slice(0, 32) + "…" : text;
      c.title = text;
      c.addEventListener("click", () => { $("prompt").value = text; $("prompt").focus(); updateRunState(); });
      wrap.appendChild(c);
    }
  }

  function syncOutputs() {
    $("stepsOut").textContent = $("steps").value;
    $("guidanceOut").textContent = Number($("guidance").value).toFixed(1);
  }

  function saveParams() {
    const m = model();
    state.params[m.id] = { steps: Number($("steps").value), guidance: Number($("guidance").value), size: $("size").value };
    store.set("params", state.params);
  }

  function updateRunState() {
    const m = model();
    const busy = !!state.job;
    let reason = "Ctrl + Enter para lanzar";
    if (!state.connected) reason = "Conecta el motor local para empezar";
    else if (m.image === "required" && !state.input) reason = `${m.name} necesita una imagen`;
    else if (!$("prompt").value.trim()) reason = "Escribe una descripción";
    $("formHint").textContent = busy ? "Trabajando… puedes seguir preparando el siguiente" : reason;
    $("runBtn").disabled = busy;
    $("cancelBtn").hidden = !busy;
  }

  // ---------------------------------------------------------------- imagen de entrada
  async function setInput(blob, name = "imagen") {
    if (!blob || !blob.type.startsWith("image/")) { toast("Ese archivo no es una imagen."); return; }
    if (blob.size > 25 * 1024 * 1024) { toast("La imagen supera 25 MB."); return; }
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
    $("dropEmpty").hidden = true;
    $("dropPreview").hidden = false;
    if (model().image === "none") {
      selectModel("flux-kontext");
      toast("Cambiado a FLUX.1 Kontext para editar la imagen.");
    }
    updateModeUI();
  }

  function clearInput(silent) {
    if (state.input) URL.revokeObjectURL(state.input.url);
    state.input = null;
    $("file").value = "";
    $("inputImg").removeAttribute("src");
    $("dropEmpty").hidden = false;
    $("dropPreview").hidden = true;
    if (!silent) updateModeUI();
  }

  // ---------------------------------------------------------------- vistas
  function showView(name) {
    for (const v of ["setup", "empty", "progress", "result"]) $(v).hidden = v !== name;
    $("setupNote").hidden = !(name === "setup" && location.protocol === "https:");
  }

  function refreshView() {
    updateRunState();
    if (state.job) return showView("progress");
    if (state.current) return showView("result");
    if (!state.connected) return showView("setup");
    showView("empty");
  }

  function showError(msg) {
    const el = $("error");
    el.textContent = msg;
    el.hidden = !msg;
  }

  // ---------------------------------------------------------------- ejecución
  async function run() {
    if (state.job) return;
    showError("");
    const m = model();
    const prompt = $("prompt").value.trim();
    if (!state.connected) { openSettings(); return; }
    if (m.image === "required" && !state.input) { toast(`${m.name} necesita una imagen para editar.`); $("drop").focus(); return; }
    if (!prompt) { toast("Escribe una descripción."); $("prompt").focus(); return; }

    const [w, h] = $("size").value.split("x").map(Number);
    const seedVal = $("seed").value.trim();
    const fd = new FormData();
    fd.append("model", m.id);
    fd.append("prompt", prompt);
    if (m.supports_negative) fd.append("negative_prompt", $("negative").value.trim());
    fd.append("steps", $("steps").value);
    fd.append("guidance", $("guidance").value);
    fd.append("width", String(w));
    fd.append("height", String(h));
    fd.append("seed", seedVal === "" ? "-1" : String(Math.max(0, parseInt(seedVal, 10) || 0)));
    const input = m.image !== "none" && state.input ? state.input : null;
    if (input) fd.append("image", input.blob, input.name || "input.png");

    const meta = {
      model: m.id, prompt, negative: m.supports_negative ? $("negative").value.trim() : "",
      steps: Number($("steps").value), guidance: Number($("guidance").value),
      size: $("size").value, inputBlob: input ? input.blob : null,
    };

    state.job = { id: null, startedAt: performance.now(), runStart: null, firstStep: 0, meta };
    setProgress({ status: "queued", message: "Enviando…", step: 0, total: meta.steps });
    refreshView();
    renderConn();

    try {
      const job = await api("/api/jobs", { method: "POST", body: fd, timeout: 60000 });
      state.job.id = job.id;
      poll();
    } catch (err) {
      finishJob();
      showError(err.message === "The user aborted a request." ? "El motor no respondió." : err.message);
    }
  }

  async function poll() {
    const job = state.job;
    if (!job || !job.id) return;
    let data;
    try {
      data = await api(`/api/jobs/${job.id}`, { timeout: 6000 });
    } catch (err) {
      if (!state.job) return;
      setProgress({ status: "running", message: "Esperando al motor…", step: 0, total: 0 });
      setTimeout(poll, 1500);
      return;
    }
    if (state.job !== job) return;

    if (data.status === "done") {
      try {
        const blob = await api(data.image_url, { timeout: 60000 });
        const item = {
          id: job.id + "-" + Date.now().toString(36),
          created: Date.now(),
          ...job.meta,
          seed: data.seed, width: data.width, height: data.height, elapsed: data.elapsed,
          blob,
        };
        state.history.unshift(item);
        db.put(item).catch(() => toast("No se pudo guardar en el historial de este navegador."));
        finishJob();
        showItem(item);
        renderHistory();
        $("seed").placeholder = `Aleatoria (última: ${data.seed})`;
      } catch (err) {
        finishJob();
        showError("No se pudo descargar el resultado: " + err.message);
      }
      return;
    }
    if (data.status === "error") { finishJob(); showError(data.error || "Algo falló en el motor."); return; }
    if (data.status === "cancelled") { finishJob(); toast("Cancelado."); return; }

    setProgress(data);
    setTimeout(poll, data.status === "running" ? 500 : 1000);
  }

  function setProgress(d) {
    const job = state.job;
    const ring = $("progressPct").parentElement;
    const determinate = d.status === "running" && d.total > 0;
    ring.classList.toggle("indeterminate", !determinate);
    const pct = determinate ? Math.round((d.step / d.total) * 100) : 0;
    ring.style.setProperty("--p", pct);
    $("progressPct").textContent = determinate ? pct + "%" : "";
    $("progressBar").style.width = pct + "%";
    let msg = d.message || "";
    if (d.status === "queued" && d.queue_position > 1) msg = `En cola (posición ${d.queue_position})`;
    $("progressMsg").textContent = msg;

    let eta = "";
    if (job && determinate && d.step > 0) {
      if (job.runStart === null) { job.runStart = performance.now(); job.firstStep = d.step; }
      const done = d.step - job.firstStep;
      if (done > 0) {
        const per = (performance.now() - job.runStart) / done;
        const left = Math.max(0, Math.round((per * (d.total - d.step)) / 1000));
        eta = `Quedan ~${left < 60 ? left + " s" : Math.round(left / 60) + " min"} · ${(per / 1000).toFixed(1)} s/paso`;
      }
    } else if (d.status === "loading") {
      eta = "La primera carga de cada modelo es la más lenta.";
    }
    $("progressEta").textContent = eta;
  }

  function finishJob() {
    state.job = null;
    refreshView();
    renderConn();
  }

  async function cancel() {
    const job = state.job;
    if (!job) return;
    if (!job.id) { finishJob(); return; }
    $("progressMsg").textContent = "Cancelando…";
    try { await api(`/api/jobs/${job.id}/cancel`, { method: "POST" }); } catch { finishJob(); }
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
    $("beforeWrap").hidden = !hasBefore;
    $("compareRange").hidden = !hasBefore;
    $("splitLine").hidden = !hasBefore;
    $("tagBefore").hidden = !hasBefore;
    $("tagAfter").hidden = !hasBefore;
    if (hasBefore) {
      $("beforeImg").src = state.beforeUrl;
      $("compareRange").value = 50;
      $("frame").style.setProperty("--split", "50%");
    }

    const name = nameOf(item.model) || item.model;
    const secs = item.elapsed ? ` · ${item.elapsed} s` : "";
    $("resultInfo").innerHTML =
      `<strong>${escapeHtml(name)}</strong> · ${item.width}×${item.height} · semilla ${item.seed}${secs}<br>` +
      `<span title="${escapeHtml(item.prompt)}">${escapeHtml(truncate(item.prompt, 120))}</span>`;
    const a = $("downloadBtn");
    a.href = state.resultUrl;
    a.download = `ai-image_${item.model}_${item.seed}.png`;
    showError("");
    showView("result");
    renderHistory();
  }

  function reuse(item) {
    if (!item) return;
    if (state.models.some((m) => m.id === item.model)) selectModel(item.model);
    $("prompt").value = item.prompt;
    if (item.negative !== undefined) $("negative").value = item.negative;
    $("steps").value = item.steps;
    $("guidance").value = item.guidance;
    if (item.size) $("size").value = item.size;
    $("seed").value = item.seed;
    syncOutputs();
    saveParams();
    if (item.inputBlob) setInput(item.inputBlob, "original.png");
    else clearInput();
    updateRunState();
    toast("Ajustes cargados (semilla incluida).");
  }

  function useAsInput(item) {
    if (!item) return;
    const file = new File([item.blob], `resultado_${item.seed}.png`, { type: "image/png" });
    if (model().image === "none") selectModel(item.model === "qwen-edit" ? "qwen-edit" : "flux-kontext");
    setInput(file, file.name);
    $("prompt").value = "";
    $("seed").value = "";
    $("prompt").focus();
    toast("Imagen lista para editar. Escribe qué quieres cambiar.");
  }

  // ---------------------------------------------------------------- historial
  async function loadHistory() {
    try {
      const items = await db.all();
      state.history = (items || []).sort((a, b) => b.created - a.created);
    } catch {
      state.history = [];
    }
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
      el.className = "thumb" + (state.current && state.current.id === item.id ? " active" : "");
      el.tabIndex = 0;
      el.setAttribute("role", "button");
      el.setAttribute("aria-label", "Ver: " + item.prompt);
      el.title = item.prompt;
      el.innerHTML =
        `<img src="${url}" alt="" loading="lazy">` +
        `<span class="tmodel">${escapeHtml(MODEL_SHORT[item.model] || item.model)}</span>` +
        `<button type="button" class="tdel" aria-label="Eliminar del historial" title="Eliminar">×</button>`;
      el.addEventListener("click", (e) => {
        if (e.target.closest(".tdel")) return;
        if (state.job) { toast("Hay un trabajo en marcha; se mostrará al terminar."); }
        showItem(item);
      });
      el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); showItem(item); } });
      el.querySelector(".tdel").addEventListener("click", async () => {
        state.history = state.history.filter((i) => i.id !== item.id);
        try { await db.del(item.id); } catch { /* ignore */ }
        if (state.current && state.current.id === item.id) { state.current = null; refreshView(); }
        renderHistory();
      });
      wrap.appendChild(el);
    }
  }

  // ---------------------------------------------------------------- ajustes
  function openSettings() {
    $("serverUrl").value = state.server;
    renderConn();
    $("settings").showModal();
  }

  function saveServer() {
    let url = $("serverUrl").value.trim() || defaultServer();
    if (!/^https?:\/\//i.test(url)) url = "http://" + url;
    state.server = url.replace(/\/+$/, "");
    store.set("server", state.server);
    state.connected = false;
    state.modelsLoaded = false;
    $("statusBox").innerHTML = "Conectando…";
    checkHealth().then(() => { if (state.connected) { $("settings").close(); toast("Motor conectado."); } });
  }

  // ---------------------------------------------------------------- utilidades
  function escapeHtml(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  const truncate = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

  let toastTimer;
  function toast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 2800);
  }

  // ---------------------------------------------------------------- eventos
  function bind() {
    $("form").addEventListener("submit", (e) => { e.preventDefault(); run(); });
    $("cancelBtn").addEventListener("click", cancel);
    $("prompt").addEventListener("input", updateRunState);
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); run(); }
    });

    for (const id of ["steps", "guidance"]) $(id).addEventListener("input", () => { syncOutputs(); saveParams(); });
    $("size").addEventListener("change", saveParams);
    $("seedRandom").addEventListener("click", () => { $("seed").value = ""; toast("Semilla aleatoria."); });
    $("resetParams").addEventListener("click", () => {
      delete state.params[model().id];
      store.set("params", state.params);
      $("negative").value = "";
      $("seed").value = "";
      applyModel(false);
      toast("Valores del modelo restablecidos.");
    });

    // Imagen de entrada
    const drop = $("drop");
    $("file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) setInput(f, f.name); });
    $("clearInput").addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); clearInput(); });
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
    ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) setInput(f, f.name); });
    // Soltar una imagen en cualquier parte de la página
    document.addEventListener("dragover", (e) => e.preventDefault());
    document.addEventListener("drop", (e) => {
      if (drop.contains(e.target)) return;
      e.preventDefault();
      const f = e.dataTransfer && e.dataTransfer.files[0];
      if (f && f.type.startsWith("image/")) setInput(f, f.name);
    });
    document.addEventListener("paste", (e) => {
      const items = (e.clipboardData && e.clipboardData.items) || [];
      for (const it of items) {
        if (it.type.startsWith("image/")) {
          const f = it.getAsFile();
          if (f) { e.preventDefault(); setInput(f, "pegada.png"); toast("Imagen pegada."); }
          return;
        }
      }
    });

    // Resultado
    $("compareRange").addEventListener("input", (e) => $("frame").style.setProperty("--split", e.target.value + "%"));
    $("useAsInput").addEventListener("click", () => useAsInput(state.current));
    $("reuseBtn").addEventListener("click", () => reuse(state.current));

    // Historial
    $("clearHistory").addEventListener("click", () => $("confirm").showModal());
    $("confirm").addEventListener("close", async () => {
      if ($("confirm").returnValue !== "ok") return;
      try { await db.clear(); } catch { /* ignore */ }
      state.history = [];
      state.current = null;
      renderHistory();
      refreshView();
      toast("Historial borrado.");
    });

    // Conexión
    $("connBtn").addEventListener("click", openSettings);
    $("retryBtn").addEventListener("click", () => { $("retryBtn").textContent = "Buscando…"; checkHealth().then(() => { $("retryBtn").textContent = "Reintentar conexión"; }); });
    $("saveServer").addEventListener("click", saveServer);
    $("serverUrl").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); saveServer(); } });
    $("unloadBtn").addEventListener("click", async () => {
      try { await api("/api/unload", { method: "POST", timeout: 30000 }); toast("VRAM liberada."); checkHealth(); }
      catch (err) { toast(err.message); }
    });
  }

  // ---------------------------------------------------------------- inicio
  if (!FALLBACK_MODELS.some((m) => m.id === state.modelId)) state.modelId = "flux-dev";
  bind();
  renderModels();
  applyModel(false);
  loadHistory();
  checkHealth();
})();
