// Traductor local español → inglés. Descarga una vez el modelo (Marian / OPUS-MT, ~80 MB) y lo
// deja en la caché del navegador, así que a partir de ahí funciona sin conexión y sin depender de
// que Chrome traiga su propio traductor. Antes de traducir se normaliza la escritura de chat,
// porque un modelo de traducción no sabe qué es «q» ni «xq» y los deja tal cual o los inventa.

export const MODEL_ID = "Xenova/opus-mt-es-en";
const LIB = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";

/* ---------- Normalización de escritura de chat ---------- */

// Solo abreviaturas inequívocas: cada una se sustituye como palabra entera, nunca dentro de otra,
// para no romper nada («x» pasa a «por», pero la x de «taxi» se queda donde está).
const SHORT = {
  q: "que", k: "que", ke: "que", qe: "que",
  xq: "porque", pq: "porque", xk: "porque", pk: "porque", porq: "porque", xque: "porque",
  tb: "también", tmb: "también", tbn: "también", tmbn: "también", tambn: "también",
  x: "por", d: "de", dl: "del", dsd: "desde", dnd: "donde", dnde: "donde",
  toy: "estoy", stoy: "estoy", ta: "está", sta: "está", tas: "estás", stas: "estás", tamos: "estamos",
  pa: "para", na: "nada", tdo: "todo", tds: "todos",
  xfa: "por favor", porfa: "por favor", porfis: "por favor", plis: "por favor",
  grax: "gracias", gracs: "gracias", wenas: "buenas", weno: "bueno", wena: "buena",
  aki: "aquí", aqi: "aquí",
  bn: "bien", tngo: "tengo", tng: "tengo",
  kiero: "quiero", qiero: "quiero", qero: "quiero", kero: "quiero",
  mjor: "mejor", mjr: "mejor", tmpoco: "tampoco",
  msj: "mensaje", salu2: "saludos", nose: "no sé", nse: "no sé",
  finde: "fin de semana", peli: "película", pelis: "películas", compu: "ordenador",
  "+": "más", mui: "muy", mu: "muy",
  cn: "con", cm: "como", komo: "como", kon: "con", kuando: "cuando", cuand: "cuando",
  vz: "vez", img: "imagen", imgs: "imágenes", fnd: "fondo",
};

const ACCENT_FIX = {
  facil: "fácil", dificil: "difícil", rapido: "rápido", ultimo: "último", musica: "música",
  arbol: "árbol", camara: "cámara", fotografia: "fotografía", dia: "día", ano: "año",
  tambien: "también", aqui: "aquí", ahi: "ahí", alli: "allí", detras: "detrás",
  despues: "después", ademas: "además", mas: "más", asi: "así",
  marron: "marrón", jardin: "jardín", salon: "salón", rincon: "rincón",
  corazon: "corazón", leon: "león", avion: "avión", cancion: "canción",
};

/** Letras repetidas de adorno: «holaaaa» → «hola», «perrrro» → «perro». */
function squash(word) {
  return word
    .replace(/([aeiouáéíóú])\1{2,}/gi, "$1")
    .replace(/([^aeiouáéíóú\s])\1{2,}/gi, "$1$1");
}

/** Deja el texto en español legible para el traductor, sin tocar lo que ya está bien escrito. */
export function normalize(text) {
  const out = String(text || "").replace(/[^\s]+/g, (tok) => {
    // se aparta la puntuación de los bordes para poder comparar la palabra limpia
    const m = tok.match(/^([¡¿"'(\[{]*)(.*?)([.,;:!?"'\])}]*)$/s);
    const [, pre, core, post] = m;
    if (!core) return tok;
    const squashed = squash(core);
    const key = squashed.toLowerCase();
    const rep = SHORT[key] ?? ACCENT_FIX[key];
    if (!rep) return pre + squashed + post;
    // se respeta la mayúscula inicial de quien escribió
    const fixed = /^[A-ZÁÉÍÓÚÑ]/.test(squashed) ? rep[0].toUpperCase() + rep.slice(1) : rep;
    return pre + fixed + post;
  });
  return out.replace(/\s{2,}/g, " ").trim();
}

/* ---------- Modelo ---------- */

let pipePromise = null;
let loaded = false;

export const isLoaded = () => loaded;

/** ¿Está ya en la caché del navegador? Se mira sin descargar nada. transformers.js guarda los
 *  archivos en Cache Storage; lo que faltaba era comprobarlo al abrir la web, no volver a bajarlo. */
export async function isCached() {
  if (!("caches" in self)) return false;
  try {
    for (const name of await caches.keys()) {
      const urls = (await (await caches.open(name)).keys()).map((r) => r.url).filter((u) => u.includes(MODEL_ID));
      if (urls.some((u) => /encoder_model[^/]*\.onnx/.test(u)) && urls.some((u) => /decoder_model[^/]*\.onnx/.test(u))) return true;
    }
  } catch {}
  return false;
}

/** Pide al navegador que no borre lo descargado cuando ande justo de espacio. */
export async function keep() {
  try { return await navigator.storage?.persist?.(); } catch { return false; }
}

/** Carga (y descarga la primera vez) el modelo. onProgress recibe 0..1. */
export function load(onProgress) {
  pipePromise ??= (async () => {
    const T = await import(LIB);
    T.env.allowLocalModels = false;
    const seen = new Map();
    return await T.pipeline("translation", MODEL_ID, {
      dtype: "q8",
      progress_callback: (p) => {
        if (!onProgress) return;
        if (p.status === "progress" && p.total) seen.set(p.file, { loaded: p.loaded, total: p.total });
        else if (p.status === "done" && seen.has(p.file)) seen.set(p.file, { loaded: seen.get(p.file).total, total: seen.get(p.file).total });
        let a = 0, b = 0;
        for (const v of seen.values()) { a += v.loaded; b += v.total; }
        if (b) onProgress(Math.min(1, a / b));
      },
    });
  })().then((p) => { loaded = true; keep(); return p; })
     .catch((e) => { pipePromise = null; throw e; });
  return pipePromise;
}

/** Marian admite frases, no parrafadas: se parte por comas y puntos si el prompt es largo. */
function chunk(text, max = 380) {
  if (text.length <= max) return [text];
  const parts = [];
  let buf = "";
  for (const piece of text.split(/(?<=[.,;!?])\s+/)) {
    if ((buf + " " + piece).trim().length > max && buf) { parts.push(buf.trim()); buf = piece; }
    else buf = (buf ? buf + " " : "") + piece;
  }
  if (buf.trim()) parts.push(buf.trim());
  return parts;
}

/** Traduce al inglés. Devuelve null si no hay nada que traducir. */
export async function translate(text, onProgress) {
  const clean = normalize(text);
  if (!clean) return null;
  const pipe = await load(onProgress);
  const outs = [];
  for (const part of chunk(clean)) {
    const [r] = await pipe(part, { num_beams: 1, do_sample: false });
    outs.push((r?.translation_text || "").trim());
  }
  const joined = outs.filter(Boolean).join(" ").trim();
  return joined || null;
}

/** Heurística barata para no traducir lo que ya viene en inglés. */
export function looksEnglish(text) {
  const t = " " + String(text).toLowerCase().replace(/[^a-záéíóúñü\s]/g, " ") + " ";
  if (/[áéíóúñ¿¡]/.test(text)) return false;
  const en = [" the ", " with ", " and ", " of ", " in the ", " on ", " at ", " wearing ", " background ", " style ", " a ", " an "];
  const es = [" el ", " la ", " los ", " las ", " con ", " de ", " en ", " una ", " un ", " y ", " que ", " por ", " para ", " del "];
  const score = (ws) => ws.reduce((n, w) => n + (t.includes(w) ? 1 : 0), 0);
  return score(en) > score(es);
}
