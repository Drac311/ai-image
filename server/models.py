"""
Definición y carga de los modelos de imagen.

  - flux-dev      FLUX.1 [dev]        -> pesos en FP8 (float8_e4m3fn), cálculo en bf16
  - flux-kontext  FLUX.1 Kontext [dev]-> pesos en FP8 (float8_e4m3fn), cálculo en bf16
  - qwen-edit     Qwen-Image-Edit     -> cuantizado NF4 (bitsandbytes 4-bit)

Los repos se pueden cambiar con variables de entorno (ver README).
"""
from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable

from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# Catálogo
# ---------------------------------------------------------------------------

@dataclass
class ModelSpec:
    id: str
    name: str
    quant: str
    repo: str
    modes: list[str]            # "generate" y/o "edit"
    image: str                  # "none" | "optional" | "required"
    description: str
    vram: str
    gated: bool
    defaults: dict[str, Any] = field(default_factory=dict)
    supports_negative: bool = False
    supports_size: bool = True

    def public(self) -> dict[str, Any]:
        return asdict(self)


MODELS: dict[str, ModelSpec] = {
    "flux-dev": ModelSpec(
        id="flux-dev",
        name="FLUX.1 [dev]",
        quant="FP8",
        repo=os.environ.get("FLUX_DEV_REPO", "black-forest-labs/FLUX.1-dev"),
        modes=["generate"],
        image="none",
        description="Texto a imagen de alta calidad. Ideal para crear desde cero.",
        vram="~16 GB (12 GB con offload)",
        gated=True,
        defaults={"steps": 28, "guidance": 3.5, "width": 1024, "height": 1024},
    ),
    "flux-kontext": ModelSpec(
        id="flux-kontext",
        name="FLUX.1 Kontext [dev]",
        quant="FP8",
        repo=os.environ.get("FLUX_KONTEXT_REPO", "black-forest-labs/FLUX.1-Kontext-dev"),
        modes=["edit", "generate"],
        image="optional",
        description="Edita una imagen con instrucciones manteniendo personajes y estilo. Sin imagen, genera.",
        vram="~16 GB (12 GB con offload)",
        gated=True,
        defaults={"steps": 28, "guidance": 2.5, "width": 1024, "height": 1024},
    ),
    "qwen-edit": ModelSpec(
        id="qwen-edit",
        name="Qwen-Image-Edit",
        quant="NF4",
        repo=os.environ.get("QWEN_EDIT_REPO", "Qwen/Qwen-Image-Edit"),
        modes=["edit"],
        image="required",
        description="Edición semántica y de apariencia, y muy bueno editando texto dentro de la imagen.",
        vram="~14 GB (10 GB con offload)",
        gated=False,
        defaults={"steps": 40, "guidance": 4.0},
        supports_negative=True,
        supports_size=False,
    ),
}


# ---------------------------------------------------------------------------
# Carga de pipelines
# ---------------------------------------------------------------------------

OFFLOAD = os.environ.get("AI_IMAGE_OFFLOAD", "model").lower()  # model | sequential | none
MOCK = os.environ.get("AI_IMAGE_MOCK", "0") == "1"


def _torch():
    import torch
    return torch


def _device() -> str:
    torch = _torch()
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _place(pipe):
    """Coloca el pipeline en la GPU según la estrategia de memoria elegida."""
    dev = _device()
    if dev == "cpu":
        return pipe
    if OFFLOAD == "none":
        return pipe.to(dev)
    if OFFLOAD == "sequential":
        pipe.enable_sequential_cpu_offload()
        return pipe
    pipe.enable_model_cpu_offload()
    return pipe


def _load_flux_fp8(spec: ModelSpec):
    torch = _torch()
    from diffusers import FluxPipeline, FluxKontextPipeline, FluxTransformer2DModel
    from diffusers.hooks import apply_layerwise_casting
    from diffusers.hooks.layerwise_casting import DEFAULT_SKIP_MODULES_PATTERN
    from transformers import T5EncoderModel

    pipeline_cls = FluxKontextPipeline if spec.id == "flux-kontext" else FluxPipeline
    bf16 = torch.bfloat16
    fp8 = torch.float8_e4m3fn

    transformer = FluxTransformer2DModel.from_pretrained(
        spec.repo, subfolder="transformer", torch_dtype=bf16
    )
    # FP8: los pesos se guardan en float8_e4m3fn y se suben a bf16 capa a capa al calcular.
    transformer.enable_layerwise_casting(storage_dtype=fp8, compute_dtype=bf16)

    text_encoder_2 = T5EncoderModel.from_pretrained(
        spec.repo, subfolder="text_encoder_2", torch_dtype=bf16
    )
    apply_layerwise_casting(
        text_encoder_2, storage_dtype=fp8, compute_dtype=bf16,
        skip_modules_pattern=DEFAULT_SKIP_MODULES_PATTERN,
    )

    pipe = pipeline_cls.from_pretrained(
        spec.repo, transformer=transformer, text_encoder_2=text_encoder_2, torch_dtype=bf16
    )
    return _place(pipe)


def _load_qwen_nf4(spec: ModelSpec):
    torch = _torch()
    from diffusers import BitsAndBytesConfig as DiffusersBnb
    from diffusers import QwenImageEditPipeline, QwenImageTransformer2DModel
    from transformers import BitsAndBytesConfig as TransformersBnb
    from transformers import Qwen2_5_VLForConditionalGeneration

    bf16 = torch.bfloat16
    nf4 = dict(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=bf16,
        bnb_4bit_use_double_quant=True,
    )

    transformer = QwenImageTransformer2DModel.from_pretrained(
        spec.repo, subfolder="transformer",
        quantization_config=DiffusersBnb(**nf4), torch_dtype=bf16,
    )
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        spec.repo, subfolder="text_encoder",
        quantization_config=TransformersBnb(**nf4), torch_dtype=bf16,
    )

    pipeline_cls = QwenImageEditPipeline
    if any(tag in spec.repo for tag in ("2509", "2511")):
        from diffusers import QwenImageEditPlusPipeline
        pipeline_cls = QwenImageEditPlusPipeline

    pipe = pipeline_cls.from_pretrained(
        spec.repo, transformer=transformer, text_encoder=text_encoder, torch_dtype=bf16
    )
    # bitsandbytes ya coloca los pesos 4-bit en la GPU; el offload por modelos sigue
    # siendo útil para el VAE y para liberar memoria entre fases.
    if _device() == "cuda" and OFFLOAD != "none":
        pipe.enable_model_cpu_offload()
    elif _device() == "cuda":
        pipe.to("cuda")
    return pipe


LOADERS: dict[str, Callable[[ModelSpec], Any]] = {
    "flux-dev": _load_flux_fp8,
    "flux-kontext": _load_flux_fp8,
    "qwen-edit": _load_qwen_nf4,
}


# ---------------------------------------------------------------------------
# Gestor: un modelo cargado a la vez para no agotar la VRAM
# ---------------------------------------------------------------------------

class Interrupted(Exception):
    pass


class ModelManager:
    def __init__(self) -> None:
        self.current_id: str | None = None
        self.pipe: Any = None

    def unload(self) -> None:
        if self.pipe is None:
            return
        self.pipe = None
        self.current_id = None
        gc.collect()
        if not MOCK:
            torch = _torch()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def get(self, model_id: str):
        if self.current_id == model_id and self.pipe is not None:
            return self.pipe
        self.unload()
        spec = MODELS[model_id]
        self.pipe = "mock" if MOCK else LOADERS[model_id](spec)
        self.current_id = model_id
        return self.pipe

    # -- Inferencia ---------------------------------------------------------

    def run(
        self,
        model_id: str,
        params: dict[str, Any],
        image: Image.Image | None,
        on_step: Callable[[int, int], None],
        should_stop: Callable[[], bool],
    ) -> Image.Image:
        spec = MODELS[model_id]
        pipe = self.get(model_id)
        steps = int(params["steps"])

        if MOCK:
            return _mock_image(spec, params, image, steps, on_step, should_stop)

        torch = _torch()
        generator = torch.Generator("cpu").manual_seed(int(params["seed"]))

        def callback(p, i, t, kwargs):
            on_step(i + 1, steps)
            if should_stop():
                p._interrupt = True
            return kwargs

        common = dict(
            prompt=params["prompt"],
            num_inference_steps=steps,
            generator=generator,
            callback_on_step_end=callback,
        )

        if model_id == "flux-dev":
            out = pipe(
                **common,
                guidance_scale=float(params["guidance"]),
                width=int(params["width"]),
                height=int(params["height"]),
                max_sequence_length=512,
            )
        elif model_id == "flux-kontext":
            extra: dict[str, Any] = {}
            if image is not None:
                extra["image"] = image
            else:
                extra["width"] = int(params["width"])
                extra["height"] = int(params["height"])
            out = pipe(**common, guidance_scale=float(params["guidance"]), **extra)
        elif model_id == "qwen-edit":
            if image is None:
                raise ValueError("Qwen-Image-Edit necesita una imagen de entrada.")
            out = pipe(
                **common,
                image=image,
                negative_prompt=params.get("negative_prompt") or " ",
                true_cfg_scale=float(params["guidance"]),
            )
        else:
            raise ValueError(f"Modelo desconocido: {model_id}")

        if should_stop():
            raise Interrupted()
        return out.images[0]


def _mock_image(spec, params, image, steps, on_step, should_stop) -> Image.Image:
    """Modo de prueba sin GPU: simula los pasos y devuelve una imagen de ejemplo."""
    for i in range(steps):
        if should_stop():
            raise Interrupted()
        time.sleep(0.05)
        on_step(i + 1, steps)
    if image is not None:
        img = image.copy().convert("RGB")
        overlay = Image.new("RGB", img.size, (40, 90, 200))
        img = Image.blend(img, overlay, 0.35)
    else:
        w, h = int(params.get("width", 1024)), int(params.get("height", 1024))
        seed = int(params.get("seed", 0))
        corners = Image.new("RGB", (2, 2))
        corners.putdata([((seed * 37 + k * 90) % 256, (seed * 11 + k * 60) % 256, 170) for k in range(4)])
        img = corners.resize((w, h), Image.BILINEAR)
    d = ImageDraw.Draw(img)
    d.rectangle([16, 16, min(img.width - 16, 620), 84], fill=(0, 0, 0))
    d.text((28, 26), f"[MOCK] {spec.name} {spec.quant}", fill=(255, 255, 255))
    d.text((28, 52), params["prompt"][:80], fill=(200, 200, 200))
    return img


def gpu_info() -> dict[str, Any]:
    if MOCK:
        return {"device": "mock", "gpu": "Modo de prueba (sin GPU)", "vram_total": None, "vram_free": None}
    torch = _torch()
    info: dict[str, Any] = {"device": _device(), "gpu": None, "vram_total": None, "vram_free": None}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        info.update(gpu=torch.cuda.get_device_name(0), vram_total=total, vram_free=free)
    return info
