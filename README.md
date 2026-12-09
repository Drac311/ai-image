# AI Image Local

Genera y edita imágenes con **FLUX.2 Klein 4B** directamente en tu navegador. La IA se ejecuta en tu GPU mediante **WebGPU**, igual que WebLLM, así que no hay servidor, ni instalación, ni cuentas. Tus imágenes y tus prompts no salen de tu ordenador.

**Web:** https://drac311.github.io/ai-image/

## Cómo funciona

1. Al abrir la web, comprueba si tu navegador tiene WebGPU y qué GPU tienes.
2. **Detecta si el modelo ya está descargado** en el almacenamiento privado del navegador (OPFS).
3. Si no lo está, **lo descarga una sola vez**: unos 5,7 GB en ordenador o 3,6 GB en móvil. Ves el progreso y la velocidad, puedes pausar, y si se corta continúa donde se quedó.
4. Genera o edita imágenes dentro de la pestaña:
   - **Generar:** describe la imagen que quieres.
   - **Editar:** sube una imagen (arrastrándola, haciendo clic o pegándola con Ctrl+V) y escribe qué quieres cambiar.

En las visitas siguientes el modelo ya está guardado y no se vuelve a descargar.

## Requisitos

- **Navegador con WebGPU:** Chrome o Edge 121+, o Safari 18+. Firefox todavía no lo tiene activado por defecto en todos los sistemas.
- **GPU:** una tarjeta dedicada o un Mac con chip M. El modelo ocupa unos 4 GB de memoria de GPU dentro del navegador.
- **Espacio en disco:** unos 6 GB libres para el modelo.
- En móviles se usa automáticamente una versión INT4 que carga los pesos por partes desde el disco. Es más lenta, pero cabe en un iPhone.

Para comprobar WebGPU en Chrome, abre `chrome://gpu` y busca que "WebGPU" diga *Hardware accelerated*.

## Uso

- **Tamaño:** hasta 1024×1024 o formatos 3:4, 4:3, 9:16 y 16:9. Las imágenes más pequeñas salen más rápido.
- **Pasos:** el valor recomendado es 4. Con 1 o 2 pasos va más rápido; con más, la imagen sale algo más nítida.
- **Editar esta imagen:** encadena ediciones sobre un resultado.
- **Reusar ajustes:** carga el prompt, el tamaño, los pasos y la semilla para repetir o variar un resultado.
- **Historial:** se guarda en tu navegador (IndexedDB).
- **Borrar del navegador**, en la tarjeta del modelo, libera los GB que ocupa.

### Límites de la edición

Para editar, el modelo usa una versión reducida de tu imagen (256×256) y su **recorte cuadrado central**. En la vista previa verás marcada la zona que se usa. Funciona bien para cambiar el fondo, el estilo, la ropa o la iluminación, pero no conserva detalles muy finos de la imagen original.

### ¿Por qué FLUX.2 Klein y no FLUX.1 dev, Kontext o Qwen-Image-Edit?

Esos modelos tienen entre 12.000 y 20.000 millones de parámetros, y nadie los ha adaptado para ejecutarse en un navegador. Además, una pestaña solo puede usar unos 5 GB de memoria de GPU. FLUX.2 Klein 4B es de Black Forest Labs, los creadores de FLUX: es el modelo más capaz de esa familia que cabe en un navegador, y genera y edita con el mismo modelo.

## Desarrollo

Es una web estática sin compilación. Para probarla en local basta con cualquier servidor de archivos:

```bash
python3 -m http.server 8000
# abre http://localhost:8000
```

Añade `?demo` a la URL (`http://localhost:8000/?demo`) para probar la interfaz con un motor simulado, sin GPU ni descargas.

### Estructura

| Archivo | Qué hace |
|---|---|
| `index.html`, `assets/styles.css` | Interfaz |
| `assets/app.js` | Lógica de la interfaz, historial, progreso |
| `assets/engine.js` | Comprobación de WebGPU, detección y descarga del modelo, generación y edición |
| `assets/engine-demo.js` | Motor simulado (`?demo`) |
| `vendor/flux-klein.js/` | Motor WebGPU de FLUX.2 Klein (copia de [flux-klein.js](https://www.npmjs.com/package/flux-klein.js) 0.7.0) |
| `coi-serviceworker.min.js` | Activa el aislamiento entre orígenes en GitHub Pages, para que ONNX Runtime pueda usar varios hilos de CPU |

Dependencias que se cargan desde jsDelivr: `onnxruntime-web` 1.31.1 y `@huggingface/transformers` 4.3.2 (solo el tokenizador). Los pesos se descargan del repositorio [radames/flux2-klein-edge-web](https://huggingface.co/radames/flux2-klein-edge-web) en Hugging Face.

## Licencias y créditos

- Código de este proyecto: MIT.
- [flux-klein.js](https://www.npmjs.com/package/flux-klein.js), de Radames Ajna: MIT.
- [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker), de Guido Zuidhof: MIT.
- [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), de Black Forest Labs: Apache 2.0.
