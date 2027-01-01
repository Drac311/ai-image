# AI Image Local

Genera y edita imágenes con IA desde una sola web, sin cuentas y sin enviar tus imágenes a ningún servidor. Funciona como [chat-ai](https://github.com/Drac311/chat-ai): unos modelos se ejecutan dentro del navegador y los grandes en tu propio equipo, y todo se maneja desde la web.

**Web:** https://drac311.github.io/ai-image/

| Modelo | Dónde se ejecuta | Para qué | Tamaño |
|---|---|---|---|
| FLUX.2 Klein 4B | En el navegador (WebGPU) | Generar y editar, rápido y sin instalar nada | 5,7 GB |
| FLUX.1 [dev] · Q8 (8 bits) | En tu equipo (stable-diffusion.cpp) | Máxima calidad creando desde texto | 18 GB |
| FLUX.1 Kontext [dev] · Q8 (8 bits) | En tu equipo | Editar con instrucciones conservando personajes y estilo | 18 GB (comparte 5,5 GB con FLUX.1 dev) |
| Qwen-Image-Edit · Q4 (4 bits) | En tu equipo | Edición precisa; muy bueno con texto dentro de la imagen | 19 GB |
| Chroma1-HD · Q8 (8 bits) | En tu equipo | Crear y repintar sin censura, con CFG real y prompt negativo | 15 GB (comparte 5,2 GB con FLUX.1 dev) |
| Qwen-Image 2.1 sin censura · Q8 (8 bits) | En tu equipo | Crear y editar siguiendo el prompt al pie de la letra, con pincel | 16 GB |
| Qwen-Image-Edit sin censura · Q4 (4 bits) | En tu equipo | Editar por instrucciones sin que el codificador las suavice | 19 GB (comparte 14,7 GB con Qwen-Image-Edit) |

## Por qué hay dos motores

FLUX.1 dev, FLUX.1 Kontext y Qwen-Image-Edit tienen entre 12.000 y 20.000 millones de parámetros. Hoy no existe ningún motor que los ejecute dentro de una pestaña del navegador. Para los textos, chat-ai usa WebLLM, pero no hay nada equivalente para imágenes. Así que la web hace lo mismo que chat-ai con Ollama o LM Studio: detecta un programa de tu equipo y le manda el trabajo. Ese programa es [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), gratuito y de código abierto. Es el "llama.cpp" de las imágenes.

## Empezar

### En el navegador (FLUX.2 Klein 4B)

1. Abre la web en Chrome o Edge y elige **FLUX.2 Klein 4B**.
2. La web detecta si el modelo ya está guardado en el navegador. Si no lo está, lo descarga una vez (se puede pausar y reanudar).
3. Genera o edita.

### En tu equipo (FLUX.1 dev, Kontext, Qwen-Image-Edit, Chroma)

La web lo instala todo. Elige uno de los modelos grandes y pulsa **Instalarlo todo**:

1. **Elige una carpeta** de tu PC, por ejemplo una nueva llamada `AI Image`. En ella la web:
   - instala stable-diffusion.cpp: la versión oficial con Vulkan (vale para NVIDIA, AMD e Intel), servida desde este repositorio. En Windows, Chrome no deja que una web cree archivos `.exe` ni `.dll`, así que la web guarda el zip oficial (`sd-cpp.zip`) y el lanzador lo descomprime la primera vez que lo abres;
   - lo deja configurado para aceptar esta web;
   - crea el lanzador `Iniciar AI Image.bat` (Windows) o `iniciar-ai-image.sh` (Linux).
2. **La web descarga el modelo** en `models/` de esa carpeta, con pausa y reanudación.
3. **Haz doble clic en `Iniciar AI Image.bat`** y deja la ventana abierta. La web lo detecta sola. En Linux, ejecuta `sh iniciar-ai-image.sh`.

El paso 3 es lo único que no puede hacer la web: ningún navegador puede abrir un programa en tu PC, por seguridad. Un archivo HTML guardado en tu equipo tampoco, porque se abre en el mismo navegador con las mismas reglas.

Si Chrome pregunta si la web puede acceder a dispositivos de tu **red local**, acepta: es como habla con stable-diffusion.cpp en tu PC. Si Windows avisa de que el lanzador es de un editor desconocido, pulsa *Más información → Ejecutar de todas formas*.

En Mac no hay instalación automática. Descarga stable-diffusion.cpp desde [GitHub](https://github.com/leejet/stable-diffusion.cpp/releases/latest), descomprímelo en la carpeta y usa `sh iniciar-ai-image.sh`. Con NVIDIA, la versión CUDA de GitHub es más rápida: descomprímela en la misma carpeta y la web la usará igual.

Para conectar la carpeta hace falta Chrome o Edge. En otros navegadores, arranca el motor a mano con:

```
start-server.bat --cors-origins https://drac311.github.io --offload-to-cpu --diffusion-fa
```

### Requisitos para los modelos grandes

- **GPU:** 8 GB de VRAM o más (mejor 12–16 GB). Con `--offload-to-cpu`, lo que no cabe en la GPU va a la RAM.
- **RAM:** unos 32 GB.
- **Disco:** unos 18–19 GB por modelo.

## Qué descarga la web

| Modelo | Archivos (en `models/`) | Origen |
|---|---|---|
| FLUX.1 [dev] | `diffusion_models/flux1-dev-q8_0.gguf` | [leejet/FLUX.1-dev-gguf](https://huggingface.co/leejet/FLUX.1-dev-gguf) |
| FLUX.1 Kontext [dev] | `diffusion_models/flux1-kontext-dev-Q8_0.gguf` | [QuantStack/FLUX.1-Kontext-dev-GGUF](https://huggingface.co/QuantStack/FLUX.1-Kontext-dev-GGUF) |
| Los dos FLUX | `text_encoders/clip_l.safetensors`, `text_encoders/t5xxl_fp8_e4m3fn.safetensors` | [comfyanonymous/flux_text_encoders](https://huggingface.co/comfyanonymous/flux_text_encoders) |
| Los dos FLUX | `vae/ae.safetensors` | [Comfy-Org/Lumina_Image_2.0_Repackaged](https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged) (el VAE de FLUX.1) |
| Qwen-Image-Edit | `diffusion_models/Qwen_Image_Edit-Q4_K_M.gguf` | [QuantStack/Qwen-Image-Edit-GGUF](https://huggingface.co/QuantStack/Qwen-Image-Edit-GGUF) |
| Qwen-Image-Edit | `text_encoders/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf`, `text_encoders/Qwen2.5-VL-7B-Instruct.mmproj-f16.gguf` | [mradermacher/Qwen2.5-VL-7B-Instruct-GGUF](https://huggingface.co/mradermacher/Qwen2.5-VL-7B-Instruct-GGUF) |
| Qwen-Image-Edit | `vae/qwen_image_vae.safetensors` | [Comfy-Org/Qwen-Image_ComfyUI](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI) |
| Chroma1-HD | `diffusion_models/Chroma1-HD-Q8_0.gguf` | [silveroxides/Chroma1-HD-GGUF](https://huggingface.co/silveroxides/Chroma1-HD-GGUF) |
| Qwen-Image 2.1 sin censura | `diffusion_models/qwen-image-2.1-omni-v0.2-Q8_0.gguf` | [chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized) |
| Qwen-Image 2.1 sin censura | `text_encoders/Qwen3-VL-8B-Instruct-abliterated-v2.0.Q6_K.gguf` y su `mmproj-f16` | [mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2.0-GGUF](https://huggingface.co/mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2.0-GGUF) |
| Qwen-Image 2.1 sin censura | `vae/qwen_image_2.1_vae_bf16.safetensors` | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) |
| Qwen-Image-Edit sin censura | `text_encoders/Qwen2.5-VL-7B-Instruct-abliterated.Q4_K_M.gguf` | [mradermacher/Qwen2.5-VL-7B-Instruct-abliterated-GGUF](https://huggingface.co/mradermacher/Qwen2.5-VL-7B-Instruct-abliterated-GGUF) |

Las cuantizaciones elegidas son las equivalentes en GGUF a lo que pedías. Q8_0 son 8 bits, como FP8, y es lo que mejor funciona en stable-diffusion.cpp. Q4_K_M son 4 bits, como NF4.

Chroma1-HD reutiliza el T5 y el VAE de FLUX, así que si ya tienes FLUX.1 dev instalado solo baja su propio archivo (9,7 GB).

## Chroma1-HD: lo que cambia respecto a FLUX.1 dev

Chroma es una reconstrucción de FLUX.1-schnell hecha por [lodestones](https://huggingface.co/lodestones/Chroma1-HD): 8.900 millones de parámetros, licencia Apache 2.0, y reentrenada sobre un conjunto de datos sin filtrar para recuperar los conceptos (sobre todo de anatomía y de estilo artístico) que FLUX dev nunca vio durante su entrenamiento.

Dos diferencias prácticas en la web:

- **Prompt negativo.** FLUX dev usa guía destilada, donde el prompt negativo no hace nada. Chroma lleva CFG de verdad, así que el campo «Prompt negativo» de los ajustes avanzados sí tiene efecto. Es la forma habitual de quitar manos deformes, marcas de agua o texto basura.
- **Más pasos, menos guía.** Lo recomendado son 26 pasos y guía 3, en lugar de los 20 pasos y guía 3,5 de FLUX dev.

Si notas artefactos en los bordes, puedes añadir `--model-args chroma_use_dit_mask=false` a `COMMANDLINE_ARGS` en `start-server.local.bat`. Por defecto la web no lo pone, porque la receta oficial de stable-diffusion.cpp para Chroma1-HD no lo necesita.

## Qwen-Image 2.1 sin censura: el más fiel al prompt

Es la afinación **Omni v0.2** de ChatR Labs sobre Qwen-Image 2.1, un modelo base bastante más reciente que Chroma. La v0.2 está hecha para que la anatomía salga más natural y para ceñirse a cada palabra del prompt, y quien lee el prompt es Qwen3-VL-8B, un modelo de lenguaje de verdad, que aquí va **abliterado** para que no suavice lo que pides. Genera y edita, con pincel incluido.

Es más lento que Chroma: 35 pasos con CFG 5 es lo recomendado. Con 16 GB de VRAM cabe el Q8 del modelo y el codificador va y viene de la RAM gracias a `--offload-to-cpu`. Las imágenes salen en múltiplos de 32, que es lo que exige el modelo.

Dos avisos honestos que da su propia ficha: el «sin censura» quita los filtros pero no garantiza que sepa dibujar cualquier concepto, y sus pruebas (hechas con la versión anterior) muestran una mejora clara en seguir el prompt y no tanto en anatomía respecto al modelo base. Si algo concreto no lo sabe dibujar, Chroma sigue ahí. La licencia es la Qwen Research License: uso personal y de investigación, no comercial.

Técnicamente, su GGUF tiene la misma estructura que el oficial de leejet que recomienda stable-diffusion.cpp (los mismos tamaños salvo 27 KB de metadatos).

## Mejorar calidad

Con los modelos de tu equipo hay una **segunda pasada** opcional (lo que en otros programas se llama «hires fix»): la imagen se amplía con un escalador y el mismo modelo la repasa a más resolución. Es donde aparecen el detalle fino de piel, pelo, ojos o texto que a 1 megapíxel no cabe. Se usa de dos formas:

- **Al generar:** marca «Mejorar calidad» debajo del prompt. Eliges cuánto ampliar (×1,5 o ×2) y cuánto «detalle nuevo» puede añadir: bajo (0,2–0,3) afina sin cambiar nada; alto (0,5–0,6) inventa más detalle y puede mover cosas pequeñas. Por defecto 0,35.
- **Después:** en cualquier resultado, el botón **«Mejorar calidad»**. La imagen entra como punto de partida casi intacta y todo el trabajo lo hace la segunda pasada, así que sirve para cualquier imagen del historial, también las de Klein. Usa el modelo de la imagen si es de tu equipo y genera; si no, el que tengas elegido, o el primero disponible entre Qwen-Image 2.1, Chroma y FLUX dev.

La segunda pasada usa la mitad de pasos que la primera, pero a ×2 son cuatro veces más píxeles: cuenta con que tarde bastante más. El tamaño final se limita a 2560 px de lado para no ahogar el motor.

El escalador es **4x-UltraSharp** ([Kim2091/UltraSharp](https://huggingface.co/Kim2091/UltraSharp), ESRGAN, 67 MB, licencia CC BY-NC-SA 4.0). Se descarga desde el propio bloque o desde «Descargar todo», a `models/upscale_models/`. Para que el motor lo encuentre tiene que arrancar con `--hires-upscalers-dir models/upscale_models`: la web añade esa opción a tu `start-server.local.bat` sin tocar lo demás, y después hay que **cerrar la ventana del motor y volver a abrir «Iniciar AI Image.bat»** una vez. Mientras el motor no lo vea, la web amplía con Lanczos, que funciona pero da peor resultado, y te lo dice.

## Descargar todo

El botón **«Descargar todo»** de arriba abre una lista con todo lo que la web puede bajar (traductor, Klein, el motor y cada modelo) y lo que ya tienes. Marcas lo que quieras y se descarga seguido, con una sola barra, velocidad, tiempo restante y el archivo que está bajando. Los archivos que comparten varios modelos se cuentan una sola vez. Puedes cerrar la ventana y la descarga sigue (el botón de arriba enseña el porcentaje y lo que queda); con «Pausar» se para, y al volver a pulsar continúa donde se quedó.

**Cortes y límites de Hugging Face.** Sin cuenta, Hugging Face limita cuántas descargas seguidas deja hacer y responde «429, espera». Además, en archivos de 13 GB es normal que la conexión se corte alguna vez. En los dos casos la web espera sola (5 s, 15 s, 30 s… hasta 5 min, o lo que pida Hugging Face) y sigue desde el byte en el que iba; la cuenta se reinicia cada vez que avanza, así que solo se rinde si pasa un buen rato sin bajar nada. Si algo falla de verdad, el motivo exacto se queda escrito en la lista.

## Las dos formas de editar

No son lo mismo y conviene saber cuál usar.

**Por instrucciones** (FLUX.1 Kontext, Qwen-Image-Edit): le dices *qué cambiar* («ponle gafas de sol») y el modelo deja el resto igual. La imagen entra como referencia.

**Repintando** (Chroma, pestaña «Editar»): no entiende órdenes. Describes *la imagen completa que quieres* y el modelo repinta la tuya guiándose por esa descripción. El control está en «Fuerza del cambio»: por debajo de 0,4 casi no cambia nada, 0,6 es el equilibrio, y por encima de 0,8 ya se parece poco al original. Es la única forma de editar sin censura a nivel de pesos, porque Chroma sí conoce lo que los otros no aprendieron.

### El pincel

**El pincel necesita uno de los modelos que se ejecutan en tu equipo** (Kontext, Qwen Edit, Qwen sin censura o Chroma), que son los que llevan la etiqueta «Pincel» en la lista. Klein se ejecuta dentro del navegador y no sabe pintar zonas: reescribe la imagen entera. Como Klein es el modelo que viene puesto de serie, al subir una imagen con él la web te lo dice y te ofrece el cambio en un clic.

En cualquiera de esos cuatro: pintas encima la zona a cambiar y el resto de la foto se queda intacto, píxel por píxel. Con pincel y borrador, grosor regulable y «Limpiar» para empezar de nuevo. Si no pintas nada no se manda máscara, así que el comportamiento de siempre no cambia.

Lo que hace la máscara depende del modelo, y no es lo mismo:

- **En Chroma** acota el repintado. Sin máscara se rehace la imagen entera; con ella solo la zona pintada, y «Fuerza del cambio» sigue decidiendo cuánto. Es lo que convierte a Chroma en un editor preciso en vez de un transformador de fotos enteras.
- **En Kontext y Qwen** acota la instrucción. La foto sigue entrando como referencia (es lo que lee la orden), pero el cambio no puede salirse de lo pintado. Ahí la fuerza se fija en 1: quien limita el resultado es la máscara, no la fuerza.

Por dentro, la máscara es un PNG en blanco y negro donde el blanco marca lo que se repinta, que es la convención de stable-diffusion.cpp. Viaja siempre junto a `init_image`, porque sd-server rechaza una máscara sin imagen de partida. El pincel no necesita los megapíxeles de la foto: el lienzo se limita a 1536 px de lado y el servidor lo reescala al tamaño de salida.

### Zoom y precisión

**El zoom y la vista ampliada funcionan con cualquier modelo**, también con Klein; pintar sí necesita uno de los modelos locales. La columna de la izquierda es estrecha, así que está el botón **«Ampliar la imagen»** (o «Ampliar para pintar» si el modelo tiene pincel), el icono ⤢ sobre la imagen y el doble clic: abre la imagen casi a pantalla completa con las mismas herramientas debajo. No se duplica nada, se mudan allí el recuadro y la barra del pincel y vuelven a su sitio al cerrar, de modo que lo que ya hubieras pintado sigue intacto. Se cierra con **Esc** o con «Cerrar».

La imagen empieza encajada entera en la ventana, y ese encuadre es el 100 %. Con la **rueda del ratón** haces zoom sobre el punto que señalas, con los botones **−/+** desde el centro, **Ajustar** vuelve al encuadre completo, y con la herramienta **Mover** (o arrastrando con Shift, o con el botón central) desplazas la imagen.

El grosor del pincel se mide en píxeles de pantalla, así que **cuanto más te acercas, menos píxeles reales cubre el mismo pincel**. El indicador junto al deslizador enseña las dos cifras: `6 · 4 px` significa un pincel de 6 px en pantalla que está pintando 4 píxeles reales de la imagen. Con el zoom al máximo y el grosor al mínimo se pinta casi píxel a píxel. El anillo que sigue al cursor marca exactamente lo que se va a pintar.

Esto sale prácticamente gratis porque el trazo se calcula contra el rectángulo real del lienzo en pantalla, no contra medidas guardadas: la transformación del zoom ya está incluida. Medido con el zoom al 376 %, el punto pintado cae a 0,2 px del esperado.

## El traductor local

Los modelos de imagen entienden mucho mejor el inglés, así que el prompt se traduce antes de enviarlo. La web trae **su propio traductor**: descarga una vez [Xenova/opus-mt-es-en](https://huggingface.co/Xenova/opus-mt-es-en) (OPUS-MT / Marian, unos 80 MB) con transformers.js, lo guarda en la caché del navegador y a partir de ahí traduce sin conexión y en cualquier navegador, no solo en Chrome. El traductor que trae Chrome queda como respaldo por si la descarga falla, y si tampoco está, el prompt se manda tal cual.

Antes de traducir se **normaliza la escritura de chat**, porque un modelo de traducción no sabe qué es «q» ni «xq»: los deja igual o se los inventa. La normalización sustituye abreviaturas como palabras enteras, nunca dentro de otra (la «x» suelta pasa a «por», pero la de «taxi» se queda donde está), corrige unos cuantos acentos que cambian el significado («el ano pasado» → «el año pasado») y aplana las letras de adorno:

```
q le pongan un sombrero rojo xq hace mucho sol
  → que le pongan un sombrero rojo porque hace mucho sol
tb kiero q salga un perro d fondo
  → también quiero que salga un perro de fondo
holaaaa ponle gafas d sol pa q no le de el sol
  → hola ponle gafas de sol para que no le de el sol
```

****El traductor se queda guardado**: al volver a abrir la web se carga desde la caché del navegador sin descargarlo otra vez (comprobado recargando sin acceso a Hugging Face), y se pide al navegador que no lo borre cuando ande justo de espacio.

**Si se pide traducir y no se puede, la web no genera a ciegas.**** Antes el prompt salía en español sin avisar y el modelo hacía poco caso, que es el síntoma típico de «no hace lo que le pido». Ahora se para y se pregunta, y el resultado enseña siempre el texto exacto que recibió el modelo, marcado en naranja si fue sin traducir.

Si el prompt ya viene en inglés no se toca. En «Probar la traducción» puedes ver el texto normalizado y el inglés resultante sin gastar una generación, y el resultado de cada imagen enseña el prompt que se envió de verdad.

### Por qué hay un Qwen-Image-Edit «sin censura»

En Qwen-Image-Edit la instrucción no la lee el modelo de difusión: la interpreta Qwen2.5-VL, que es un LLM de verdad y por tanto sí puede negarse o reescribir lo que le pides en algo más suave. Esa variante usa el mismo modelo de difusión, el mismo VAE y el mismo mmproj, y solo cambia ese codificador por la versión abliterada de [huihui-ai](https://huggingface.co/huihui-ai/Qwen2.5-VL-7B-Instruct-abliterated). Como la abliteración solo toca la parte de texto y no la de visión, el mmproj es el mismo archivo: si ya tienes Qwen-Image-Edit, solo baja 4,7 GB.

Ojo con lo que esto sí y no arregla: hace que la instrucción llegue tal cual, pero los pesos de difusión siguen siendo los oficiales, entrenados con datos filtrados. Si le pides algo que ese modelo nunca vio, lo intentará y lo hará mal. Para eso está Chroma.

### ¿Ya tienes modelos descargados?

La web también reconoce otros archivos equivalentes que tenga stable-diffusion.cpp, como otra cuantización de FLUX.1 dev o `t5xxl_fp16`, y los usa sin descargar nada. Si los tienes en la carpeta de **ComfyUI**, puedes decirle a stable-diffusion.cpp que la use. Añade al final de `start-server.local.bat`:

```bat
set "MODEL_DIR=C:\ruta\a\ComfyUI\models"
```

ComfyUI usa los mismos nombres de carpeta (`diffusion_models`, `text_encoders`, `vae`).

## Traducción del prompt

Todos estos modelos entienden mejor el inglés. En Chrome de escritorio, la web traduce tu prompt al inglés en tu propio equipo antes de generar. Debajo de cada resultado verás el texto que se envió al modelo. Puedes desactivarlo debajo del prompt.

## Privacidad

- Los prompts y las imágenes no salen de tu equipo.
- La web solo se conecta a Hugging Face y jsDelivr para descargar modelos y librerías, y a stable-diffusion.cpp en `127.0.0.1`.
- stable-diffusion.cpp solo acepta conexiones de tu propio PC, y de esta web porque así se configura con `--cors-origins`.

## Desarrollo

Es una web estática sin compilación:

```bash
python3 -m http.server 8000   # http://localhost:8000
```

Con `?demo` (`http://localhost:8000/?demo`), el motor del navegador se simula, sin GPU ni descargas. Si pruebas en local, la web configura el motor con tu propio origen (`http://localhost:8000`).

| Archivo | Qué hace |
|---|---|
| `assets/app.js` | Interfaz, historial, progreso, traducción |
| `assets/engine.js` | Motor del navegador: WebGPU, detección y descarga de Klein |
| `assets/local.js` | Motor de tu equipo: detección de stable-diffusion.cpp, carpeta, descargas y trabajos (API `/sdcpp/v1`) |
| `assets/engine-demo.js` | Motor simulado (`?demo`) |
| `vendor/flux-klein.js/` | Copia de [flux-klein.js](https://www.npmjs.com/package/flux-klein.js) 0.7.0 |
| `vendor/sdcpp/` | stable-diffusion.cpp oficial (Windows y Linux, Vulkan), para instalarlo desde la web |
| `vendor/fflate/` | Descompresión de zip en el navegador ([fflate](https://github.com/101arrowz/fflate), MIT) |
| `coi-serviceworker.min.js` | Aislamiento entre orígenes en GitHub Pages, para usar varios hilos (modificado para no interceptar peticiones externas) |

## Licencias y créditos

- Código de este proyecto: MIT.
- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp): MIT.
- [flux-klein.js](https://www.npmjs.com/package/flux-klein.js), [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker) y [fflate](https://github.com/101arrowz/fflate): MIT.
- FLUX.2 Klein 4B, Qwen-Image-Edit y Chroma1-HD: Apache 2.0.
- Traductor OPUS-MT (Universidad de Helsinki), export ONNX de Xenova: CC BY 4.0.
- FLUX.1 [dev] y FLUX.1 Kontext [dev]: [licencia no comercial de FLUX.1 \[dev\]](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md).
