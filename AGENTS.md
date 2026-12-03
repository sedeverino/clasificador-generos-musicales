# AGENTS.md — Guía y restricciones del proyecto

Andamiaje para cualquier persona que clone este repo o para un agente que vaya a modificarlo.
Leer antes de tocar código. El [README](README.md) explica **qué** es el proyecto; este archivo
explica **cómo se trabaja sobre él** y **qué no hay que romper**.

---

## 1. Contexto académico

Trabajo Práctico Integrador de **Redes Neuronales Profundas**, Ingeniería en Sistemas de Información,
UTN Facultad Regional Mendoza. El componente inteligente es un **clasificador de género musical**:
recibe un fragmento de audio, lo convierte en un espectrograma de Mel y predice uno de 10 géneros
(blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock) con una CNN preentrenada
en ImageNet y ajustada (*fine-tuning*) sobre GTZAN.

Lo que la cátedra exige y condiciona el código: **fine-tuning de un modelo preentrenado** (no usarlo
tal cual), entrenamiento en **PyTorch**, dataset público, interfaz en **Streamlit** desplegada en
hosting gratuito, estructura `data/` + `dev/` + `prod/` con `prod/` autocontenido, y notebooks que
documenten dataset, entrenamiento y evaluación.

> **[`docs/contexto-academico.md`](docs/contexto-academico.md)** tiene el resto: la tabla completa de
> requisitos con su estado, el mapa entre las etapas del proyecto y los pasos del pipeline, y de dónde
> sacar la consigna. **Leerlo antes de planificar una entrega** o de discutir si algo cumple con lo
> pedido. Las fechas del PDF de la consigna son de 2025 y no son las de esta cursada.

---

## 2. Mapa del repo

```
dev/        FUENTE DE VERDAD. Los 5 pasos del pipeline, cada uno un notebook (.ipynb)
            ejecutable en local y en Colab, más los módulos compartidos sin número
            (config.py, audio_utils.py, model_utils.py), que siguen siendo .py porque
            los notebooks los importan.
prod/       App Streamlit desplegable. Es lo único que necesita el deploy.
docs/       Documentación del proyecto: un PDF de resumen y uno de evidencia por paso,
            el documento general vivo, y el generador que los imprime (ver la sección 6).
            Guarda también contexto-academico.md y la consigna, que no se versiona.
data/       Todo lo que genera el pipeline: crudos, audios extraídos, tensores de
            entrenamiento / validación / prueba, checkpoints y resultados.
            NO se versiona (ver la sección 3).
```

> La consigna ubica los notebooks de desarrollo dentro de `dev/` (por ejemplo `model_dev.ipynb`), y
> ahí viven. La carpeta que la consigna no pide es `docs/`: aclararlo en el README.

Estructura interna de `data/` (la crean los scripts, no se arma a mano):

```
data/
├── raw/            Descarga cruda del dataset (gtzan.tar.gz y gtzan.py de Hugging Face)
├── audio/          WAV extraídos: audio/<split>/<genero>/*.wav + manifest.csv
├── processed/      Tensores listos para entrenar: train.pt, val.pt, test.pt + manifest.json
├── checkpoints/    Pesos y curvas de cada corrida de entrenamiento
└── results/        Métricas, matriz de confusión y reportes del paso 4
```

---

## 3. Stack y decisiones técnicas

| Aspecto | Decisión |
|---|---|
| **Dataset** | **GTZAN, versión *fault-filtered*** del repo de Hugging Face [`yangwang825/gtzan`](https://huggingface.co/datasets/yangwang825/gtzan): 10 géneros, clips de 30 s a 22050 Hz, **443 / 197 / 290** clips para train / validación / prueba (930 en total). El audio viene en `.au` dentro de un `gtzan.tar.gz` de 1,2 GB |
| **Modelo a ajustar** | **ResNet18** de `torchvision.models` con pesos `IMAGENET1K_V1` (≈ 11,7 M de parámetros; el `.pth` pesa unas pocas decenas de MB). Alternativa a comparar en el paso 3: EfficientNet-B0 |
| **Framework** | **PyTorch + torchvision**. En el entorno local de desarrollo: `torch==2.5.1+cpu` y `torchvision==0.20.1+cpu` —alcanza, porque los pasos 1, 2, 4 y 5 no usan GPU—. En Colab **no se instalan**: se usa el que trae el runtime |
| **App** | **Streamlit 1.68.0** (la última publicada al 3-dic-2026). Streamlit ya no soporta Python 3.10 desde la 1.66: usar **Python 3.11 o 3.12** y elegir esa misma versión al desplegar |
| **Audio** | `librosa` + `soundfile` para leer audio y calcular el espectrograma. **No usar `torchaudio.datasets` ni `torchaudio.load`**: desde la 2.9 TorchAudio está en fase de mantenimiento y la lectura/escritura pasó a TorchCodec |
| **Descarga** | `huggingface_hub` + `tarfile` + `soundfile`. Se evita `datasets` por dos razones: para no depender del decodificador de audio de TorchCodec, y porque este repo es de los que traen *script* de carga, que `datasets` ya no soporta desde la 3.x |
| **Métricas** | `scikit-learn`: Accuracy, **macro F1**, **MCC**, precision y recall (macro) |
| **Entrenamiento** | **Google Colab con CUDA** |
| **Notebooks** | `jupyter` + `nbconvert` (ejecutar y exportar), `nbstripout` (no commitear outputs), `ipykernel` |
| **Documentación** | HTML + CSS impreso a PDF con el Chrome o el Edge del sistema en modo headless, vía `docs/generar_pdf.py`. Sin pandoc, sin LaTeX, sin instalar nada |

Notas sobre las decisiones:

- **Por qué la partición *fault-filtered*.** El GTZAN original tiene etiquetas dudosas y canciones
  repetidas; esta versión las filtra a mano y ya trae su propio reparto train / validación / prueba.
  Usamos ese reparto tal cual (ver "Respetar el split" más abajo). Las tres listas de clips viven en
  el `gtzan.py` del repo, como `FILTERED_TRAIN` (443), `FILTERED_VALID` (197) y `FILTERED_TEST` (290);
  cada clip se asigna por el nombre del archivo, no por carpeta.
- **Por qué este repo y no `confit/gtzan`.** Era la primera opción y hubo que descartarla: es un repo
  *gated*, devuelve `401` sin aprobación manual de Hugging Face, y además no publica parquet sino un
  zip. `yangwang825/gtzan` es público y trae la misma partición.
- **Por qué la versión de Streamlit se pinea.** El comando de instalación de `prod/requirements.txt`
  debe dar el mismo resultado hoy y el día de la defensa.
- **Versión de PyTorch.** El paso 3 guarda `torch.__version__` y `torchvision.__version__` dentro del
  checkpoint, y **ese es el pin autoritativo**: `prod/requirements.txt` tiene que pinear la versión que
  guardó el modelo (la de Colab), no la del entorno local. Hasta que exista el primer checkpoint, el
  pin de `prod/` es provisorio y queda marcado como tal en el archivo.
- **Los pines exactos del resto** (`librosa`, `soundfile`, `scikit-learn`, etc.) salen de un
  `pip freeze` del entorno donde el pipeline corrió bien, y se escriben en `dev/requirements.txt`
  y `prod/requirements.txt`.

### Restricción: `data/` no se versiona

El dataset pesa ≈ 1,2 GB y se regenera completo con el paso 1. Por eso **nada de `data/` entra al
repo**. `.gitignore` excluye:

```
data/
*.wav   *.parquet   *.pt
docs/corridas/*.html
docs/Trabajo Práctico Integrador*.pdf
```

El HTML de `docs/corridas/` es un intermedio generado y pesado: al repo entra solo su PDF.

**Reglas:**

- No commitear audios, parquets, tensores ni checkpoints.
- Tampoco material de la cátedra (la consigna en PDF): se usa en local, no se republica.
- No subir el dataset a un release, a un drive público ni a Hugging Face.
- Si hace falta mostrar muestras (informe, presentación, README), usar **espectrogramas y capturas de
  la app**, no volcados del dataset.
- Los únicos binarios que entran al repo son el **modelo entrenado** (`prod/modelo.pth`) y los **PDF
  de `docs/`**. `modelo.pth` debe pesar menos de 100 MB (límite de GitHub): con ResNet18 sobra margen,
  y si crece, pasarlo a Git LFS.

---

## 4. Pipeline de reproducción

Orden estricto: cada paso consume lo que produjo el anterior. Cada paso es un notebook y se corre
**sin abrirlo**, desde la raíz del repo:

```bash
pip install -r dev/requirements.txt      # Python 3.11 o 3.12
jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1800 \
        dev/01_download_and_extract.ipynb
```

El criterio de éxito, qué hacer cuando el paso termina bien y por qué no se abre el notebook están
en la sección 5. Los parámetros se pasan por variable de entorno (`ARCH`, `REVISION`, `SMOKE`),
porque un notebook ejecutado con `nbconvert` no recibe argumentos de línea de comandos.

| Paso | Notebook (en `dev/`) | Consume | Produce |
|---|---|---|---|
| 1 | `01_download_and_extract.ipynb` | repo `yangwang825/gtzan` en Hugging Face | `data/raw/` y `data/audio/` |
| 2 | `02_preprocess_and_dataset.ipynb` | `data/audio/` | `data/processed/` |
| 3 | `03_train.ipynb` (`ARCH=resnet18`) | `data/processed/` | `data/checkpoints/` |
| 4 | `04_evaluate_model.ipynb` | `data/checkpoints/` y `data/processed/` | `data/results/` |
| 5 | `05_export_model.ipynb` | `data/checkpoints/` | `prod/modelo.pth` |

### Reproducibilidad

El pipeline tiene que dar el mismo resultado en cualquier máquina. Para eso:

- **Semillas fijas** (`random`, `numpy`, `torch` y `torch.cuda`) desde `config.py`, y
  `torch.backends.cudnn.deterministic = True` en el paso 3. Aun así, en GPU puede quedar una
  variación mínima entre corridas: documentarla, no esconderla.
- **Dataset fijado a una revisión.** El paso 1 registra en el manifiesto el *commit* (`revision`) del
  repo de Hugging Face que descargó, y acepta `REVISION=<commit>` para volver a esa misma versión.
- **Cada paso escribe un `manifest.json`** con parámetros, versiones de las librerías, cantidades y
  semilla, para poder reconstruir cómo se generó cada artefacto.
- **Los scripts nunca pisan un destino.** Si la carpeta de salida ya existe, abortan. Para rehacerla,
  borrarla o pasar otra ruta de salida.
- **Todos los parámetros viven en `dev/config.py`.** Los defaults de este archivo son un punto de
  partida: si se cambia uno, se documenta en la celda de parámetros del notebook, en el manifiesto y
  en el PDF de resumen del paso.

### Paso 1 — `01_download_and_extract.ipynb`

- Descarga el repo `yangwang825/gtzan` con `huggingface_hub.snapshot_download` a `data/raw/`. No hace
  falta token: el dataset es público.
- **Extrae** `gtzan.tar.gz` con `tarfile` y **convierte** cada clip de `.au` a WAV con `soundfile`,
  en `data/audio/<split>/<genero>/`.
- El split de cada clip sale de las listas `FILTERED_TRAIN` / `FILTERED_VALID` / `FILTERED_TEST` del
  `gtzan.py` del repo, que se parsean del archivo descargado y se copian al manifiesto. No se arma
  un reparto propio.
- Genera `data/audio/manifest.csv` con `ruta, genero, label, split`.
- **Valida** al terminar: 10 clases, y 443 / 197 / 290 clips por split. Si no coinciden, falla.
- Si `data/audio/` ya existe, aborta. Si `data/raw/` ya existe, saltea la descarga y solo extrae.

> Al implementarlo, verificar que los `.au` estén a 22050 Hz y en mono: si alguno no lo está, se
> remuestrea en este paso y se deja anotado en el manifiesto. Si el repo cambiara de formato, ajustar
> la extracción y anotarlo igual.

### Paso 2 — `02_preprocess_and_dataset.ipynb`

Convierte cada clip en ventanas de espectrograma. **El split ya viene hecho por clip** (paso 1), así
que cortar en ventanas después de dividir garantiza que ventanas de un mismo clip no aparezcan en dos
particiones.

Parámetros de partida (en `config.py`):

| Parámetro | Valor |
|---|---|
| Frecuencia de muestreo | 22050 Hz, mono |
| Ventana | 3 s (train con solape del 50 %; validación y prueba sin solape) |
| Espectrograma de Mel | `n_mels=128`, `n_fft=2048`, `hop_length=512`, escala log (dB) |
| Forma por ventana | `(128, T)` con `T = 130` frames |
| Normalización | media y desvío calculados **solo sobre train** |
| Aumentos (solo train) | máscaras de tiempo y frecuencia (SpecAugment) |

El paso 2 deja en `data/processed/` un archivo por split (`train.pt`, `val.pt`, `test.pt`) y un
`manifest.json`. Cada archivo es un diccionario con `mels` de forma `(N, 128, T)` en `float16` (sin
normalizar), `labels` de forma `(N,)`, `clip_ids` y `window_idx` (para poder reagrupar las ventanas
por clip en la evaluación), y los nombres de las clases. La media y el desvío de train van en
`manifest.json`.

Son tensores y **no** objetos `Dataset` pickleados: `torch.load` usa `weights_only=True` por defecto y
un objeto arbitrario no carga sin bajar esa guarda. La función `cargar_split()` del paso 2 los lee y
devuelve el `Dataset` armado (normaliza, y replica a 3 canales para encajar con la entrada del modelo
preentrenado).

**Respetar el split que trae el dataset.** No re-splitear ni mezclar particiones: el reparto
*fault-filtered* existe justamente para evitar fuga entre train y prueba.

### Paso 3 — `03_train.ipynb`

Fine-tuning en dos fases sobre ResNet18 (reemplazar `fc` por una capa de 10 clases):

1. **Fase 1:** entrenar solo la capa nueva, con el resto congelado.
2. **Fase 2:** descongelar todo y seguir con learning rate más bajo.

Reglas:

- El modelo se crea con `weights=IMAGENET1K_V1` (descarga los pesos de `download.pytorch.org`; en
  Colab funciona).
- **El paso 3 nunca toca el conjunto de prueba.** Elige el mejor checkpoint por **macro F1 en
  validación** (desempate por MCC).
- Usa CUDA si está disponible, con `torch.autocast` (precisión mixta). Imprime al inicio el
  dispositivo y las versiones.
- Guarda en `data/checkpoints/<corrida>/`: el mejor checkpoint, `history.json` (curvas de loss y
  métricas de validación) y el `manifest.json` de la corrida.
- Se comparan al menos: una CNN chica desde cero (*baseline*), ResNet18 con solo `fc` entrenada, y
  ResNet18 con fine-tuning completo. EfficientNet-B0 es opcional.
- **Acepta `SMOKE=1`**: un epoch, un subconjunto chico, sin CUDA y sin escribir checkpoint. Es la
  prueba de humo que deja verificar el paso en CPU en menos de un minuto, y hace falta porque es el
  único paso que ningún agente puede correr de verdad (ver la sección 5).

### Paso 4 — `04_evaluate_model.ipynb`

Único lugar donde se evalúa sobre **prueba**, y una sola vez por modelo candidato final.

Métricas, calculadas con `scikit-learn` a **dos niveles**: por ventana de 3 s y por clip de 30 s
(promediando las probabilidades de sus ventanas):

| Métrica | Cómo se calcula |
|---|---|
| Accuracy | `accuracy_score` |
| Macro F1 | `f1_score(average="macro")` |
| MCC | `matthews_corrcoef` (versión multiclase) |
| Precision | `precision_score(average="macro")` |
| Recall | `recall_score(average="macro")` |

Además produce en `data/results/`: `metrics.json`, el reporte por clase (CSV) y la matriz de
confusión (PNG).

### Paso 5 — `05_export_model.ipynb`

Exporta el mejor checkpoint a **`prod/modelo.pth`**, un único archivo con un diccionario de tipos
simples (carga con `weights_only=True`):

```
state_dict, arch, clases (en orden), parámetros de preprocesamiento
(sr, ventana, n_mels, n_fft, hop, media y desvío), métricas finales,
versiones de torch y torchvision
```

Tiene que cerrar con una **prueba de humo**: cargar `modelo.pth` en CPU, hacer una predicción sobre un
clip y comprobar que el preprocesamiento de `prod/utils.py` da el mismo espectrograma (dentro de una
tolerancia) que el de `dev/audio_utils.py`.

---

## 5. Flujo de trabajo

**Se trabaja solo sobre `main`.** No hay ramas de feature ni pull requests: para un TP de cuatro
semanas con un grupo chico, el control de ramas es ceremonia que no paga. Lo que sí importa:

- **`git pull --rebase` antes de pushear.** Varias personas sobre la misma rama chocan seguido; con
  rebase el historial queda lineal en vez de lleno de merges automáticos.
- **El reparto de carpetas es estricto.** Todo el pipeline, de la descarga a la exportación del
  modelo, vive en `dev/`. En `prod/` solo va lo necesario para desplegar la app de Streamlit. Nada de
  entrenar, evaluar o preprocesar desde `prod/`.
- **El modelo exportado es el único puente `dev/` → `prod/`.** Re-exportarlo solo justo antes de
  desplegar, no en cada corrida de entrenamiento: si dos personas exportan a la vez sobre `main`, el
  conflicto es feo de resolver.

### Los notebooks son la fuente de verdad

**La fuente de verdad vive en `dev/`, y es el `.ipynb`.** Cada uno de los cinco pasos del pipeline
es un notebook: no hay versión `.py` de la que se genere ni a la que haya que volcar cambios, y no
existe `notebooks/`. Lo que se edita es el notebook, y lo que se ejecuta es el notebook.

Los módulos compartidos (`config.py`, `audio_utils.py`, `model_utils.py`) **siguen siendo `.py`**:
son librerías que los cinco notebooks importan, y **un notebook no se puede importar**. Viven sin
prefijo numérico porque un módulo que empieza con un número tampoco es importable. Todo lo que
comparten los pasos va ahí, no duplicado celda por celda.

**Los notebooks se commitean siempre sin outputs.** Instalar el filtro una vez por clon:

```bash
nbstripout --install --attributes .gitattributes
```

Sin ese filtro se commitean figuras en base64: diffs ilegibles y repo inflado. El filtro actúa al
hacer `git add`, así que **el archivo en disco conserva sus outputs** y lo que se guarda limpio es la
copia de git. De eso depende la secuencia de la sección 6: se ejecuta, se exporta la evidencia desde
el archivo con outputs, y recén al final se limpian.

Cuatro convenciones, para que el mismo notebook corra en local y en Colab y para que sirva de
entregable:

- **Celda 1, arranque:** bloque idempotente que, si detecta Colab, clona el repo, se ubica en `dev/`
  e instala lo que falte. En local no hace nada. Deja de ser una comodidad y pasa a ser requisito:
  la corrida de entrega es en Colab y es de punta a punta (ver más abajo).

```python
import os, sys
if "google.colab" in sys.modules and not os.path.exists("config.py"):
    os.system("git clone https://github.com/sedeverino/clasificador-generos-musicales repo")
    os.chdir("repo/dev")
    os.system("pip install -q librosa soundfile huggingface_hub scikit-learn")
```

- **Celda 2, entorno:** `config.imprimir_entorno()`, que imprime fecha y hora, dispositivo, versiones
  de `torch`, `torchvision` y `librosa`, la semilla y la `revision` del dataset. Ese output es la
  primera página del PDF de evidencia y es lo que identifica a qué corrida corresponde cada
  documento.
- **Celda 3, parámetros:** `os.environ.get("NOMBRE", config.DEFECTO)` para cada parámetro que se
  quiera poder cambiar sin editar el notebook. **No se usa `argparse`:** un notebook ejecutado con
  `nbconvert` no recibe argumentos de línea de comandos. En local se pasa como variable de entorno
  (`ARCH=efficientnet_b0 jupyter nbconvert ...`) y en Colab se edita la celda.
- **Figuras:** `plt.savefig()` al PNG en `data/results/` **y además** `plt.show()`. El archivo es lo
  que embebe el PDF de resumen; la figura inline es lo que hace útil al PDF de evidencia.

### Cómo se ejecutan los notebooks

Preparación, **una vez por máquina** (el kernel no viene registrado y sin él la ejecución falla):

```bash
pip install -r dev/requirements.txt
python -m ipykernel install --user --name genero-musical --display-name "genero-musical"
nbstripout --install --attributes .gitattributes
```

Los pasos que corren en CPU (1, 2, 4 y 5) los ejecuta un agente solo, sin intervención:

```bash
jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1800 \
        dev/02_preprocess_and_dataset.ipynb
```

**El criterio de éxito es el código de salida, no la inspección del notebook.** `nbconvert` corta en
la primera celda que lanza una excepción y devuelve un código distinto de cero con el traceback en
`stderr`. Si da 0, el paso corrió completo y arranca la secuencia de documentación de la sección 6.
En Windows escupe además un warning de `zmq` sobre el event loop y otro sobre TCP sin cifrar: son
ruido del kernel local, no fallas.

**No abrir el notebook para verificarlo.** Un notebook ejecutado con figuras pesa decenas de miles de
tokens en base64: leerlo —o peor, `cat`earlo— después de cada corrida es el gasto más caro y más
evitable de todo el flujo. Lo que haya que ver se imprime con `print` y sale por `stdout`. Para
depurar, con los outputs de texto alcanza:

```bash
jq -r '.cells[] | select(.outputs) | .outputs[] | (.text? // .data["text/plain"]? // empty)' \
   dev/02_preprocess_and_dataset.ipynb | tail -60
```

**El paso 3 no lo corre ningún agente**: necesita GPU, o sea Colab, que pide sesión de navegador y
login de Google. Para que igual sea verificable sin GPU acepta `SMOKE=1` (ver la sección 4).

### La corrida de entrega se hace en Colab, de punta a punta

El repo transporta **código**, no corridas: los notebooks viajan limpios y los checkpoints no entran.
La ejecución que se le entrega a la cátedra la hace una persona en Colab, corriendo los cinco
notebooks en orden en la misma sesión, y vive **fuera del repo**: los `.ipynb` ejecutados se bajan
(*File > Download .ipynb*) y se guardan en la carpeta de Drive del grupo, nombrados por entrega y
fecha.

Eso implica que los cinco notebooks tienen que ser ejecutables en Colab, no solo el paso 3:

- La celda de arranque idempotente es obligatoria en todos.
- Ninguna ruta puede asumir que estás en local, y nada puede depender de Chrome headless, que en
  Colab no existe: **los PDFs se generan siempre en una máquina local**, nunca desde un notebook.
- Los pasos 1 y 2 corren en el runtime: ≈ 1,2 GB de descarga más el ventaneo. Conviene hacer la
  corrida de una sentada, o montar Drive y persistir `data/processed/` para no volver a bajar todo.
- La evidencia del paso 3 sale de esa corrida: en Colab se exporta con
  `jupyter nbconvert --to html --no-prompt`, se baja el HTML y se imprime en local.

> **Cadencia de entrega:** no hay entrega semanal fija. Se avanza y se entrega **por etapa
> terminada**, y el vehículo es este repositorio público más el PDF de resumen de la etapa. Si en
> algún momento la cátedra pide el archivo en vez del link, se baja de Colab el `.ipynb` ejecutado.

### Entrenamiento en Google Colab

El paso 3 corre en Colab con CUDA (*Runtime > Change runtime type > GPU*). El notebook se abre
desde **File > Open notebook > GitHub**, pegando `https://github.com/sedeverino/clasificador-generos-musicales`
y eligiendo `dev/03_train.ipynb`:
Colab no abre notebooks del filesystem del runtime, así que no sirve clonar primero. Lo que clona el
repo es la celda de arranque del propio notebook, para que los módulos compartidos y `data/` estén
donde el código los espera. Después, *Runtime > Run all*.

Tres cosas que muerden en Colab:

- **No instalar el `torch` pinneado.** Colab ya trae uno compilado contra su CUDA; forzar otra versión
  es lento y puede romper la GPU. Instalar solo lo que falte. Los pines de `dev/requirements.txt` son
  para correr local.
- **El runtime se muere y se lleva `data/`.** Montar Drive y copiar a ahí los checkpoints (y, si se
  quiere ahorrar la descarga, `data/processed/`) antes de cerrar, o se pierde el entrenamiento:

  ```python
  from google.colab import drive
  drive.mount("/content/drive")
  !cp -r ../data/checkpoints /content/drive/MyDrive/<carpeta-del-proyecto>/
  ```
- **El dataset no está en el repo** (ver la sección 3). Se regenera corriendo los pasos 1 y 2 en el
  runtime (≈ 1,2 GB de descarga) o se restaura `data/processed/` desde Drive.

### Formato de los commits

```
<area>: breve descripción de lo que se hizo
```

`area` sale de esta lista cerrada:

| area | Para qué |
|---|---|
| `setup` | Estructura del repo, dependencias, configuración, hooks |
| `dataset` | Paso 1: descarga y extracción del audio |
| `preprocesamiento` | Paso 2: espectrogramas, ventanas y tensores |
| `entrenamiento` | Paso 3: modelo, fine-tuning y experimentos |
| `evaluacion` | Paso 4: métricas, matriz de confusión, análisis de errores |
| `exportacion` | Paso 5: exportación del modelo a `prod/` |
| `app` | La app de Streamlit y su despliegue |
| `docs` | README, AGENTS.md, informe |
| `fix` | Corrección de un bug, en cualquier área |

Ejemplos:

```
dataset: extrae los wav del tar.gz y valida los conteos por split
preprocesamiento: agrega mascaras de tiempo y frecuencia en train
entrenamiento: ajusta resnet18 en dos fases con lr diferenciado
fix: corrige el promedio de probabilidades por clip en el paso 4
app: muestra el top 3 de generos con su espectrograma
```

La descripción va en castellano, en minúscula, sin punto final, y cuenta **qué se hizo** — no qué
archivo se tocó, que eso ya lo dice el diff. Si el commit necesita más contexto (una decisión, un
porqué), va en el cuerpo del mensaje, no estirando el título.

---

## 6. Documentación: tres documentos, un generador

**Cada paso que termina bien deja documentación.** Tres documentos con roles que no se pisan, todos
PDF, todos impresos por `docs/generar_pdf.py`:

| Documento | Rol | Se escribe | Páginas |
|---|---|---|---|
| `docs/pasos/NN_<paso>.pdf` | **Entender**: qué hace el código que corrió y por qué | a mano | 7 como techo |
| `docs/corridas/NN_<paso>.pdf` | **Probar**: el notebook ejecutado con sus outputs | generado | las que salgan |
| `docs/docGeneral_clasificadorGenerosMusicales.pdf` | El ciclo de vida completo, vivo | ensamblado | sin tope |

```
docs/   estilo.css y generar_pdf.py, la consigna de la cátedra (no se versiona), y:
        general/    narrativa por etapa: lo único que se redacta del documento general
        pasos/      NN_<paso>.html (fragmento, se versiona) + NN_<paso>.pdf
        corridas/   NN_<paso>.pdf (su .html es un intermedio y está en .gitignore)
```

### Secuencia al cerrar un paso

```bash
NB=dev/02_preprocess_and_dataset.ipynb

# 1. ejecutar: el notebook en disco queda con sus outputs
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 $NB
# 2. exportar la evidencia, lo único que necesita esos outputs
jupyter nbconvert --to html --no-prompt --output-dir docs/corridas $NB
python docs/generar_pdf.py corridas/02_preprocess_and_dataset.html
# 3. actualizar docs/pasos/02_preprocess_and_dataset.html y reimprimirlo
python docs/generar_pdf.py pasos/02_preprocess_and_dataset.html
# 4. reensamblar el documento general
python docs/generar_pdf.py
# 5. limpiar los outputs: el archivo vuelve a quedar igual al del repo
jupyter nbconvert --clear-output --inplace $NB
```

El orden importa: el 2 va antes del 5 porque la evidencia es lo único que necesita los outputs, y
el 5 abarata toda lectura posterior del notebook.

### Qué lleva cada documento

**Resumen** (`pasos/`): fragmento de HTML —solo el cuerpo: el envoltorio y el CSS los pone el
generador— con seis secciones fijas: qué hace el paso y por qué · contrato (qué lee, qué escribe) ·
el código bloque por bloque · decisiones y alternativas descartadas · resultados de la corrida
(`resumen.json` y figuras de `data/results/`) · verificaciones y errores conocidos. Reglas:

- **Arranca con la ficha de corrida** (fecha, entorno, versiones, semilla, `revision`): tiene que
  declarar qué corrida documenta, porque la de entrega se hace en Colab y puede no ser esta.
- **Las 7 páginas son techo, no objetivo:** los pasos 1, 2 y 5 se explican en 3 o 4. Lo que no entra
  va al documento general, que no tiene tope.
- **No transcribir el código completo:** se desactualiza solo y come la mitad de las páginas.
- Si cambió la corrida, **se actualiza solo la sección de resultados**.
- La etapa de la app lleva resumen igual (`06_app_y_despliegue.html`), aunque no tenga notebook: es
  el entregable de la semana 4.

**Evidencia** (`corridas/`): no se redacta, sale de `nbconvert --to html --no-prompt`. Nombre sin
fecha y siempre sobrescrito: el historial de git ya guarda las versiones. La identifica su primera
página, el output de `config.imprimir_entorno()`. Se regenera cuando la corrida vale —antes de una
entrega, o si cambió el código—, no en cada prueba.

**Documento general**: **se ensambla, no se redacta.** El generador concatena los fragmentos de
`docs/general/` con los resumen de `docs/pasos/`, así que documentar un paso lo actualiza solo. Su
`.html` no se edita a mano (se regenera), y en `docs/general/` no se repite lo que dice un resumen.

## 7. La app (`prod/`)

```
prod/
├── app.py             Interfaz de Streamlit
├── utils.py           Carga del modelo y preprocesamiento (copia fiel del de dev/)
├── modelo.pth         Salida del paso 5
├── requirements.txt
└── README.md          Cómo clonar, instalar y ejecutar; URL de la app desplegada
```

Contrato de la app:

- Acepta `.wav` y `.mp3` con `st.file_uploader`. Si falla la lectura de `.mp3` en Streamlit Cloud,
  agregar un `packages.txt` con `ffmpeg`.
- Lee el audio a 22050 Hz mono, lo corta en ventanas de 3 s sin solape, y **procesa como máximo los
  primeros 30 s** para acotar memoria y tiempo.
- Muestra el reproductor (`st.audio`), el espectrograma y el **top 3 de géneros con su probabilidad**
  (promedio de las probabilidades de todas las ventanas).
- Maneja los casos de error: archivo ilegible, audio de menos de 3 s.
- Carga el modelo una sola vez con `@st.cache_resource`.
- El modelo se construye con `weights=None` y se le cargan los pesos de `modelo.pth`: la app **no
  descarga nada** de internet al arrancar.

`prod/requirements.txt` incluye `streamlit==1.68.0`, `torch` y `torchvision` en versión **CPU** (con
`--extra-index-url https://download.pytorch.org/whl/cpu`), `librosa`, `soundfile`, `numpy` y
`matplotlib`, todos pinneados.

---

## 8. Convenciones al modificar el repo

- **No renombrar los scripts numerados** ni sus módulos compartidos sin actualizar todos los imports,
  los notebooks y este archivo.
- `config.py` es la **única fuente** de los parámetros de audio y de entrenamiento. Si hay que
  tocar un parámetro de preprocesamiento, cambia también en `prod/utils.py` (se copia, porque `prod/`
  no puede importar de `dev/`), hay que volver a correr los pasos 2 a 5 y hay que regenerar la
  documentación de esos pasos.
- Los scripts siguen un **contrato** en su docstring: qué lee y qué escribe. Mantenerlo actualizado si
  cambia.
- Un solo pin por dependencia en todo el repo. Si se bumpea una en `dev/`, bumpear la misma en
  `prod/`.
- `prod/requirements.txt` usa **torch CPU** porque Streamlit Cloud no tiene GPU. No meter ahí la rueda
  CUDA.
- `prod/` tiene que poder correr **solo**, sin `dev/` ni `data/`. No importar nada de `dev/` desde la
  app.
- **El conjunto de prueba se usa una sola vez**, en el paso 4. Elegir modelo o hiperparámetros mirando
  prueba invalida la evaluación.
- **Nunca abrir ni `cat`ear un `.ipynb` con outputs.** Es la operación más cara del repo. Para
  verificar un paso alcanza el código de salida; para depurar, los outputs de texto con `jq` (ver la
  sección 5).
- **Los PDFs se generan en local**, nunca desde un notebook: en Colab no hay Chrome headless.
- `docs/pasos/*.html` y `docs/general/*.html` son **fragmentos de cuerpo**, no documentos completos.
  El `docGeneral_....html` y los PDFs son generados: no se editan a mano.
- Escribir en castellano (código, docstrings, commits, docs).
- Archivos temporales fuera del repo, no en `data/`.

### Archivos críticos: confirmar antes de publicar

`AGENTS.md`, `CLAUDE.md` y `README.md` son los archivos que orientan a todo el que llega al repo.
**Si un cambio los toca, antes de hacer `git push` hay que mostrarle al usuario el diff entre lo
publicado y lo que está por subir, y esperar su confirmación.** No se publican cambios en estos tres
archivos por iniciativa propia.

**La regla se cumple a mano.** En este repo no hay ningún hook que la automatice, y de todos modos
otros agentes (Codex, Cursor, etc.) no ejecutan hooks de Claude Code: la regla escrita es la única
garantía que vale para todos.

---

## 9. Estado actual

Hecho:

- Este archivo, con la estructura y las decisiones, más `README.md` y `docs/contexto-academico.md`.
- El andamiaje de documentación de `docs/`: `generar_pdf.py`, `estilo.css` y las plantillas de
  resumen y de narrativa.
- El repositorio: `.gitignore`, el filtro de `nbstripout` y el repo público en
  [GitHub](https://github.com/sedeverino/clasificador-generos-musicales).
- `dev/requirements.txt` y `prod/requirements.txt`, y el kernel `genero-musical` registrado.

Pendiente, en orden:

1. Documento de la etapa 1 (3 propuestas de dataset y aplicación).
2. `dev/config.py` y los módulos compartidos (`audio_utils.py`, `model_utils.py`).
3. Los cinco notebooks, cada uno con su resumen y su evidencia.
4. `prod/app.py`, `prod/utils.py` y `prod/README.md`, con su resumen de la etapa de la app.
5. Deploy en Streamlit Cloud, con la URL en el README.
6. Presentación final.
