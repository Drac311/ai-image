# AI Image Local

Genera y edita imágenes con **FLUX.1 [dev]**, **FLUX.1 Kontext [dev]** y **Qwen-Image-Edit**, ejecutándose **en tu propia GPU**. La web está en GitHub Pages y tus imágenes nunca salen de tu ordenador.

**Web:** https://drac311.github.io/ai-image/

| Modelo | Cuantización | Para qué | Imagen de entrada |
|---|---|---|---|
| FLUX.1 [dev] | FP8 (float8_e4m3fn) | Crear imágenes desde texto | No |
| FLUX.1 Kontext [dev] | FP8 (float8_e4m3fn) | Editar con instrucciones conservando personajes y estilo. Sin imagen, genera | Opcional |
| Qwen-Image-Edit | NF4 (bitsandbytes 4 bits) | Edición semántica y de apariencia; muy bueno cambiando texto dentro de la imagen | Obligatoria |

---

## Cómo funciona (y por qué no corre 100 % dentro del navegador)

La idea es la de WebLLM: abres una web y la IA corre en tu máquina. La diferencia es el tamaño. Estos modelos pesan entre 12 y 20 GB **ya cuantizados**, y los formatos FP8 y NF4 dependen de CUDA y PyTorch. A día de hoy ningún navegador puede cargarlos con WebGPU: los límites de memoria por pestaña y por buffer son mucho menores, y no existe un motor web para estos modelos.

Por eso el proyecto se divide en dos partes:

```
┌────────────────────────────┐        HTTP local        ┌──────────────────────────────┐
│  Web (GitHub Pages)        │  ───────────────────────▶ │  Motor local (tu PC)         │
│  index.html + assets/      │   http://127.0.0.1:7860   │  server/ · PyTorch + diffusers│
│  Interfaz, historial       │ ◀───────────────────────  │  Usa tu GPU NVIDIA           │
└────────────────────────────┘        imágenes PNG       └──────────────────────────────┘
```

- **La web** es solo el mando. Puedes usarla desde GitHub Pages o desde el propio motor en `http://127.0.0.1:7860`, sin internet.
- **El motor** carga los modelos en tu GPU, procesa los trabajos en cola e informa del progreso paso a paso. Solo acepta conexiones desde tu propio equipo.

## Requisitos

- **GPU NVIDIA** con 12 GB de VRAM como mínimo; se recomiendan entre 16 y 24 GB. Funciona con RTX 30, 40 y 50.
- **32 GB de RAM** recomendados: la primera carga de cada modelo pasa por la RAM.
- **Python 3.10 – 3.12** y drivers NVIDIA recientes.
- **Disco:** unos 35 GB por cada modelo FLUX y unos 58 GB para Qwen-Image-Edit, que es lo que ocupan en la caché de Hugging Face (`~/.cache/huggingface`). Solo se descarga el modelo que uses.

## Instalación

1. **Descarga el proyecto**
   ```bash
   git clone https://github.com/Drac311/ai-image
   cd ai-image
   ```

2. **Acepta las licencias de FLUX en Hugging Face**, que son repos con acceso restringido:
   - https://huggingface.co/black-forest-labs/FLUX.1-dev
   - https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev

   Después crea un token de lectura en https://huggingface.co/settings/tokens e inicia sesión. Qwen-Image-Edit no necesita este paso.
   ```bash
   pip install -U huggingface_hub
   hf auth login
   ```

3. **Arranca el motor**
   - Windows: doble clic en `start-windows.bat`
   - Linux / WSL: `chmod +x start-linux.sh && ./start-linux.sh`

   La primera vez crea un entorno virtual e instala PyTorch con CUDA y las dependencias, lo que tarda unos minutos. Al terminar se abre `http://127.0.0.1:7860`.

4. **Úsalo.** Abre la web local o https://drac311.github.io/ai-image/. Si el navegador pregunta por acceso a la **red local**, permítelo.

> La **primera** generación con cada modelo descarga sus pesos. Son varias decenas de GB, así que puede tardar bastante. El progreso de la descarga aparece en la consola del motor.

## Uso

- **Generar:** elige *FLUX.1 [dev]* (o *Kontext* sin imagen), describe la imagen y pulsa **Generar imagen**.
- **Editar:** elige *Kontext* o *Qwen-Image-Edit*, sube una imagen (arrastrándola, haciendo clic o pegándola con **Ctrl+V**), escribe qué quieres cambiar y pulsa **Editar imagen**. El resultado muestra un comparador antes/después.
- **Encadenar ediciones:** en cualquier resultado, pulsa **Editar esta imagen**.
- **Repetir un resultado:** **Reusar ajustes** carga el prompt, los parámetros y la semilla.
- **Historial:** se guarda en tu navegador (IndexedDB). Además, el motor guarda cada imagen en la carpeta `outputs/`.
- **Ctrl+Enter** lanza el trabajo.

### Consejos de prompts para edición

- Kontext: sé explícito con lo que **no** debe cambiar. Por ejemplo: *"Cambia el fondo a una playa, mantén a la persona con la misma pose y ropa"*.
- Qwen-Image-Edit: para cambiar texto, pon el texto nuevo entre comillas: *"Cambia el texto del cartel por \"ABIERTO\""*.

## Configuración

Variables de entorno que puedes definir antes de arrancar el motor:

| Variable | Valor por defecto | Descripción |
|---|---|---|
| `AI_IMAGE_OFFLOAD` | `model` | `model`: mueve cada parte del modelo a la GPU solo cuando la usa (12–16 GB). `none`: todo en la GPU, más rápido (24 GB o más). `sequential`: mínima VRAM (8–10 GB), muy lento. |
| `AI_IMAGE_PORT` | `7860` | Puerto del motor. |
| `AI_IMAGE_HOST` | `127.0.0.1` | Usa `0.0.0.0` solo si quieres acceder desde otro equipo de tu red. |
| `AI_IMAGE_ORIGINS` | — | Orígenes web extra permitidos, separados por comas (por ejemplo, si haces un fork con otra URL de Pages). |
| `AI_IMAGE_OUTPUT` | `./outputs` | Carpeta donde se guardan las imágenes. |
| `AI_IMAGE_MOCK` | `0` | `1` = modo de prueba sin GPU: devuelve imágenes de ejemplo. Sirve para probar la interfaz. |
| `FLUX_DEV_REPO` | `black-forest-labs/FLUX.1-dev` | Repo de Hugging Face del modelo. |
| `FLUX_KONTEXT_REPO` | `black-forest-labs/FLUX.1-Kontext-dev` | Repo de Hugging Face del modelo. |
| `QWEN_EDIT_REPO` | `Qwen/Qwen-Image-Edit` | También admite `Qwen/Qwen-Image-Edit-2509` o `-2511` (versiones más nuevas). |

Ejemplos:
```bat
:: Windows (cmd)
set AI_IMAGE_OFFLOAD=none
start-windows.bat
```
```bash
# Linux
AI_IMAGE_OFFLOAD=sequential ./start-linux.sh
```

## Detalles técnicos de la cuantización

- **FP8 (FLUX dev y Kontext):** el transformer y el codificador T5 se guardan en VRAM en `float8_e4m3fn`. Cada capa se convierte a `bfloat16` justo en el momento de calcular (*layerwise casting* de diffusers). Así la memoria se reduce a la mitad con una pérdida de calidad mínima, y funciona en cualquier GPU NVIDIA, sin necesitar una Ada o una Hopper.
- **NF4 (Qwen-Image-Edit):** el transformer de 20B y el codificador Qwen2.5-VL se cuantizan a 4 bits NF4 con doble cuantización (bitsandbytes) al cargar. El cálculo se hace en `bfloat16`.
- Solo hay **un modelo en memoria a la vez**. Al cambiar de modelo, el anterior se descarga. También puedes liberar la VRAM a mano desde el botón de conexión → **Liberar VRAM**.

## API del motor

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/api/health` | Estado, GPU, VRAM y modelo cargado |
| GET | `/api/models` | Modelos disponibles y valores por defecto |
| POST | `/api/jobs` | Crea un trabajo (multipart: `model`, `prompt`, `negative_prompt`, `steps`, `guidance`, `width`, `height`, `seed`, `image`) |
| GET | `/api/jobs/{id}` | Progreso: `queued`, `loading`, `running`, `done`, `error` o `cancelled` |
| GET | `/api/jobs/{id}/image` | Resultado en PNG |
| POST | `/api/jobs/{id}/cancel` | Cancela el trabajo |
| POST | `/api/unload` | Libera la VRAM |

## Problemas frecuentes

- **"Motor desconectado" en la web de GitHub Pages:** comprueba que el motor está en marcha y acepta el permiso de *red local* del navegador. Safari bloquea las conexiones de una web HTTPS a `localhost`: usa Chrome, Edge o Firefox, o abre directamente `http://127.0.0.1:7860`.
- **Sin acceso al modelo (401/403):** no has aceptado la licencia de FLUX en Hugging Face o no has iniciado sesión con `hf auth login`.
- **La GPU se queda sin memoria (out of memory):** usa un formato más pequeño o arranca con `AI_IMAGE_OFFLOAD=sequential`.
- **La RAM se llena durante la primera carga:** cierra otros programas. El modelo pasa por la RAM antes de llegar a la GPU.
- **Reinstalar:** borra la carpeta `.venv` y vuelve a ejecutar el script de arranque.

## Licencias

- Código de este proyecto: MIT.
- FLUX.1 [dev] y FLUX.1 Kontext [dev]: [FLUX.1 [dev] Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md). Uso no comercial.
- Qwen-Image-Edit: Apache 2.0.
