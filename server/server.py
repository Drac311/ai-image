"""
AI Image Local — motor local.

Expone una API HTTP en tu PC (por defecto http://127.0.0.1:7860) que usa tu GPU para
ejecutar los modelos. La web (GitHub Pages o la que sirve este mismo servidor en "/")
se conecta a esta API. Nada sale de tu ordenador.
"""
from __future__ import annotations

import io
import os
import queue
import random
import re
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from models import MODELS, MOCK, OFFLOAD, Interrupted, ModelManager, gpu_info

VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(os.environ.get("AI_IMAGE_OUTPUT", ROOT / "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD = 25 * 1024 * 1024
MAX_SIDE = 2048

# Orígenes web que pueden usar el motor. Por defecto: tu GitHub Pages y localhost.
EXTRA_ORIGINS = [o.strip() for o in os.environ.get("AI_IMAGE_ORIGINS", "").split(",") if o.strip()]
ALLOWED_ORIGINS = ["https://drac311.github.io", *EXTRA_ORIGINS]
LOCAL_ORIGIN_RE = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"


# ---------------------------------------------------------------------------
# Trabajos
# ---------------------------------------------------------------------------

@dataclass
class Job:
    id: str
    model: str
    params: dict[str, Any]
    image: Image.Image | None
    status: str = "queued"          # queued | loading | running | done | error | cancelled
    step: int = 0
    total: int = 0
    message: str = "En cola"
    error: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    result_png: bytes | None = None
    result_size: tuple[int, int] | None = None
    cancel: threading.Event = field(default_factory=threading.Event)

    def public(self, position: int | None = None) -> dict[str, Any]:
        now = time.time()
        data: dict[str, Any] = {
            "id": self.id,
            "model": self.model,
            "status": self.status,
            "step": self.step,
            "total": self.total,
            "message": self.message,
            "error": self.error,
            "seed": self.params.get("seed"),
            "elapsed": round((self.finished or now) - (self.started or now), 1) if self.started else 0,
            "queue_position": position,
        }
        if self.result_size:
            data["width"], data["height"] = self.result_size
            data["image_url"] = f"/api/jobs/{self.id}/image"
        return data


jobs: dict[str, Job] = {}
job_queue: "queue.Queue[str]" = queue.Queue()
manager = ModelManager()
lock = threading.Lock()


def queue_position(job: Job) -> int | None:
    if job.status != "queued":
        return None
    waiting = [j for j in jobs.values() if j.status == "queued"]
    waiting.sort(key=lambda j: j.created)
    return waiting.index(job) + 1


def worker() -> None:
    while True:
        job_id = job_queue.get()
        job = jobs.get(job_id)
        if job is None or job.cancel.is_set():
            if job:
                job.status, job.message = "cancelled", "Cancelado"
            continue

        job.started = time.time()
        try:
            if manager.current_id != job.model:
                job.status = "loading"
                job.message = (
                    f"Cargando {MODELS[job.model].name}… La primera vez se descarga el modelo "
                    "(puede tardar bastante; mira la consola del motor)."
                )
            job.total = int(job.params["steps"])

            def on_step(i: int, n: int) -> None:
                job.status = "running"
                job.step, job.total = i, n
                job.message = f"Paso {i} de {n}"

            with lock:
                img = manager.run(job.model, job.params, job.image, on_step, job.cancel.is_set)

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            job.result_png = buf.getvalue()
            job.result_size = img.size
            stamp = time.strftime("%Y%m%d-%H%M%S")
            (OUTPUT_DIR / f"{stamp}_{job.model}_{job.params['seed']}.png").write_bytes(job.result_png)
            job.status, job.message = "done", "Listo"
        except Interrupted:
            job.status, job.message = "cancelled", "Cancelado"
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            job.status = "error"
            job.error = friendly_error(exc)
            job.message = "Error"
        finally:
            job.finished = time.time()
            job.image = None
            prune_jobs()


def friendly_error(exc: Exception) -> str:
    text = str(exc)
    if "out of memory" in text.lower():
        return ("La GPU se quedó sin memoria (VRAM). Prueba un tamaño menor o arranca el motor "
                "con AI_IMAGE_OFFLOAD=sequential.")
    if "gated" in text.lower() or "401" in text or "403" in text:
        return ("No hay acceso al modelo en Hugging Face. Acepta la licencia en la página del modelo "
                "e inicia sesión con 'hf auth login' antes de arrancar el motor.")
    return text[:500] or exc.__class__.__name__


def prune_jobs(keep: int = 30) -> None:
    finished = [j for j in jobs.values() if j.status in ("done", "error", "cancelled")]
    finished.sort(key=lambda j: j.created)
    for j in finished[:-keep]:
        jobs.pop(j.id, None)


threading.Thread(target=worker, daemon=True).start()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="AI Image Local", version=VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=LOCAL_ORIGIN_RE,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def private_network_access(request: Request, call_next):
    """Chrome pide permiso explícito para que una web pública hable con localhost."""
    response = await call_next(request)
    if request.headers.get("access-control-request-private-network") == "true":
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


@app.get("/api/health")
def health() -> dict[str, Any]:
    busy = any(j.status in ("loading", "running") for j in jobs.values())
    return {
        "ok": True,
        "version": VERSION,
        "mock": MOCK,
        "offload": OFFLOAD,
        "loaded_model": manager.current_id,
        "busy": busy,
        "queued": sum(1 for j in jobs.values() if j.status == "queued"),
        **gpu_info(),
    }


@app.get("/api/models")
def list_models() -> list[dict[str, Any]]:
    return [m.public() for m in MODELS.values()]


def _clamp_int(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(value)))


@app.post("/api/jobs")
async def create_job(
    model: str = Form(...),
    prompt: str = Form(...),
    negative_prompt: str = Form(""),
    steps: int = Form(0),
    guidance: float = Form(-1),
    width: int = Form(0),
    height: int = Form(0),
    seed: int = Form(-1),
    image: UploadFile | None = File(None),
) -> dict[str, Any]:
    spec = MODELS.get(model)
    if spec is None:
        raise HTTPException(400, f"Modelo desconocido: {model}")
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(400, "Escribe una descripción (prompt).")

    pil: Image.Image | None = None
    if image is not None and image.filename:
        if spec.image == "none":
            raise HTTPException(400, f"{spec.name} no edita imágenes; usa Kontext o Qwen-Image-Edit.")
        raw = await image.read()
        if len(raw) > MAX_UPLOAD:
            raise HTTPException(413, "La imagen supera 25 MB.")
        try:
            pil = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        except Exception:  # noqa: BLE001
            raise HTTPException(400, "No se pudo leer la imagen. Usa PNG, JPG o WebP.")
        if max(pil.size) > MAX_SIDE:
            pil.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    if spec.image == "required" and pil is None:
        raise HTTPException(400, f"{spec.name} necesita que subas una imagen para editarla.")

    d = spec.defaults
    params = {
        "prompt": prompt,
        "negative_prompt": negative_prompt.strip(),
        "steps": _clamp_int(steps or d.get("steps", 28), 1, 100),
        "guidance": guidance if guidance >= 0 else d.get("guidance", 3.5),
        "width": _clamp_int(width or d.get("width", 1024), 256, MAX_SIDE) // 16 * 16,
        "height": _clamp_int(height or d.get("height", 1024), 256, MAX_SIDE) // 16 * 16,
        "seed": seed if seed >= 0 else random.randint(0, 2**31 - 1),
    }
    job = Job(id=uuid.uuid4().hex[:12], model=model, params=params, image=pil)
    jobs[job.id] = job
    job_queue.put(job.id)
    return job.public(queue_position(job))


def _get_job(job_id: str) -> Job:
    if not re.fullmatch(r"[0-9a-f]{12}", job_id) or job_id not in jobs:
        raise HTTPException(404, "Trabajo no encontrado")
    return jobs[job_id]


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    job = _get_job(job_id)
    return job.public(queue_position(job))


@app.get("/api/jobs/{job_id}/image")
def job_image(job_id: str) -> Response:
    job = _get_job(job_id)
    if not job.result_png:
        raise HTTPException(409, "La imagen todavía no está lista")
    return Response(job.result_png, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/api/jobs/{job_id}/cancel")
def job_cancel(job_id: str) -> dict[str, Any]:
    job = _get_job(job_id)
    job.cancel.set()
    if job.status == "queued":
        job.status, job.message = "cancelled", "Cancelado"
    return job.public()


@app.post("/api/unload")
def unload() -> dict[str, Any]:
    with lock:
        manager.unload()
    return {"ok": True}


@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


# La misma web que hay en GitHub Pages, servida en local por si prefieres no usar internet.
app.mount("/assets", StaticFiles(directory=ROOT / "assets"), name="assets")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "index.html")


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("AI_IMAGE_HOST", "127.0.0.1")
    port = int(os.environ.get("AI_IMAGE_PORT", "7860"))
    print(f"\n  AI Image Local {VERSION} — motor en http://{host}:{port}")
    print(f"  Web local:   http://{host}:{port}/")
    print(f"  Web online:  https://drac311.github.io/ai-image/  (conéctala a http://{host}:{port})")
    print(f"  Memoria: {OFFLOAD}{'  ·  MODO PRUEBA' if MOCK else ''}\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")
