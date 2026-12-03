# Plan del TP Integrador: Clasificador de Género Musical

**Materia:** Redes Neuronales Profundas, Ingeniería en Sistemas de Información (UTN FRM)
**Proyecto:** Clasificador de género musical con PyTorch y Streamlit
**Dataset principal:** GTZAN (1000 clips de 30 s, 10 géneros, 100 por género)

> Las fechas del PDF de la consigna corresponden a 2025. Este plan está organizado por semana de entregable, no por fecha: ajustalo al calendario de tu cursada.

---

## Idea general

El audio se convierte en un **espectrograma de Mel**, que se trata como una imagen. Sobre esas imágenes se hace **fine-tuning de una CNN preentrenada en ImageNet** (ResNet18 como primera opción, EfficientNet-B0 o MobileNetV3 como alternativas). La app de Streamlit recibe un archivo de audio, lo segmenta, lo clasifica y muestra el top-3 de géneros con su probabilidad.

```
audio (.wav/.mp3) -> ventanas de 3 s -> mel-spectrograma -> CNN (fine-tuning) -> probabilidades por género
```

**Géneros:** blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock.

---

## Resumen del cronograma

| Semana | Foco | Entregable |
|---|---|---|
| 1 | Elección de dataset y definición de la app | Documento con 3 propuestas |
| 2 | Dataset en PyTorch y preprocesamiento | Notebook de preparación de datos + dataset preprocesado |
| 3 | Entrenamiento y selección del mejor modelo | Notebook con experimentos + modelo entrenado |
| 4 | Interfaz y despliegue | Repo en GitHub + app en Streamlit Cloud |
| 5 | Presentación final | PowerPoint de 15 min + demo en vivo |

---

## Semana 1: Elección del dataset y definición de la aplicación

**Entregable:** documento con la descripción del problema, el dataset y la aplicación propuesta. **Hay que presentar tres opciones** (el profesor elige una).

### Tareas
1. Descargar GTZAN y verificar que se pueda reproducir (ver abajo).
2. Escuchar algunos clips de cada género y revisar el balance de clases.
3. Definir el problema: clasificación multiclase de 10 géneros a partir de audio.
4. Elegir métricas: accuracy, F1 macro y matriz de confusión.
5. Proponer arquitectura candidata (CNN preentrenada sobre espectrogramas) y plan de entrenamiento (Colab o Kaggle con GPU).
6. Identificar riesgos y cómo mitigarlos.
7. Redactar el documento con tres opciones.

### Cómo conseguir GTZAN (probá en este orden)
- `torchaudio.datasets.GTZAN(root, download=True)`. Si falla la descarga automática, pasar a las otras.
- Kaggle: *GTZAN Dataset - Music Genre Classification* (andradaolteanu).
- Hugging Face: versión "fault-filtered" (443 / 197 / 290 clips para train / validación / test), que evita el solapamiento de canciones entre splits.

### Estructura sugerida del documento
1. Problema y motivación
2. Las tres opciones (cada una con dataset, modelo propuesto, app, dificultad y riesgos)
3. Opción recomendada por el grupo
4. Cronograma tentativo

**Opciones sugeridas para presentar:**
- **Opción A (recomendada):** clasificador de género musical con GTZAN.
- **Opción B:** reconocimiento de instrumentos con IRMAS (6705 clips de 3 s para entrenamiento y 2874 para test).
- **Opción C:** clasificador de subgéneros de música electrónica (EDM Music Genres, 16 subgéneros).

### Riesgos conocidos de GTZAN (mencionarlos suma)
- Es chico: 1000 clips en total.
- Tiene algunas etiquetas dudosas y canciones repetidas.
- Alguna copia del dataset trae un archivo corrupto (suele ser `jazz.00054.wav`). Verificar que todos los archivos carguen.
- El riesgo principal es la **fuga de datos**: si se cortan los clips en ventanas y se reparten al azar entre train y test, fragmentos de la misma canción caen en ambos conjuntos y la métrica queda inflada.

### Checklist de la semana
- [ ] Dataset descargado y verificado
- [ ] Tres opciones redactadas
- [ ] Roles del grupo definidos
- [ ] Repositorio de GitHub creado con la estructura `data/`, `dev/`, `prod/`

---

## Semana 2: Creación del dataset en PyTorch

**Entregable:** dataset preprocesado y código de preparación de datos, documentado en un notebook (`dev/`).

### Tareas
1. **Exploración (EDA):**
   - Cantidad de clips por género.
   - Duración y frecuencia de muestreo.
   - Visualizar forma de onda y espectrograma de un clip de cada género.
2. **Split train / validación / test por archivo, antes de segmentar.** Por ejemplo, 70 / 15 / 15, estratificado por género con semilla fija. Es la decisión más importante de la semana: nunca dividir después de cortar en ventanas.
3. **Segmentación:** cortar cada clip de 30 s en ventanas de 3 s, con o sin solapamiento. Esto multiplica los ejemplos por ~10.
4. **Transformación a espectrograma de Mel** (con `torchaudio.transforms`):
   - Resamplear a una frecuencia fija (por ejemplo, 22050 Hz).
   - `MelSpectrogram` con ~128 bandas, y conversión a escala logarítmica (`AmplitudeToDB`).
   - Normalizar (media y desviación estándar calculadas **solo sobre train**).
   - Replicar a 3 canales y redimensionar para que sea compatible con el modelo preentrenado (por ejemplo, 224x224).
5. **Data augmentation (solo en train):** `TimeMasking` y `FrequencyMasking` (SpecAugment), y opcionalmente ruido leve o cambio de ganancia.
6. **Clase `Dataset` de PyTorch** (`__len__`, `__getitem__`) y `DataLoader` con batch size, `shuffle` y `num_workers`.
7. **Decidir si se preprocesa online u offline:**
   - Online: más simple, pero más lento por época.
   - Offline: guardar tensores o imágenes en `data/` y entrenar más rápido. Si es muy pesado para GitHub, no subirlo y documentar cómo regenerarlo.
8. Documentar cada decisión en el notebook con su justificación.

### Archivos esperados
- `dev/01_preparacion_datos.ipynb`
- `data/` con los splits (por ejemplo `splits.csv` con ruta, género y partición) y/o datos preprocesados
- Funciones reutilizables (después pasan a `prod/utils.py`)

### Checklist de la semana
- [ ] Splits por archivo, sin fuga de datos
- [ ] Estadísticas de normalización calculadas solo con train
- [ ] Un batch visualizado con sus etiquetas para validar que todo es coherente
- [ ] Notebook ejecutable de principio a fin

---

## Semana 3: Entrenamiento y selección del mejor modelo

**Entregable:** modelo entrenado, resultados de evaluación y justificación de la selección, documentado en un notebook (`dev/`).

### Tareas
1. **Baseline:** una CNN pequeña entrenada desde cero, para tener una referencia contra la cual comparar el fine-tuning.
2. **Fine-tuning en dos fases** sobre ResNet18 (`torchvision.models`, pesos de ImageNet):
   - Fase 1: reemplazar la última capa por una de 10 clases y entrenar solo esa, con el resto congelado.
   - Fase 2: descongelar total o parcialmente (por ejemplo, las últimas capas) y seguir con learning rate más bajo.
3. **Comparar al menos 2 o 3 configuraciones.** Por ejemplo:

| Experimento | Modelo | Estrategia | LR | Augmentation |
|---|---|---|---|---|
| E0 | CNN desde cero | Entrenamiento completo | | |
| E1 | ResNet18 | Solo última capa | | |
| E2 | ResNet18 | Fine-tuning completo | | |
| E3 | EfficientNet-B0 o MobileNetV3 | Fine-tuning completo | | |

4. **Ajuste de hiperparámetros:** learning rate, batch size, optimizador (Adam o AdamW), weight decay, scheduler, label smoothing y cantidad de épocas con early stopping.
5. **Evaluación:**
   - Accuracy y F1 macro en validación.
   - Matriz de confusión: es de esperar que se confundan géneros cercanos (rock / metal, disco / pop, por ejemplo); analizarlo da material para la presentación.
   - Curvas de loss y accuracy (train vs. validación) para diagnosticar sobreajuste.
6. **Evaluación a nivel canción:** cada clip de 30 s se clasifica promediando las probabilidades de sus ventanas. Compararlo con la métrica por ventana.
7. **Selección:** elegir el modelo por validación y evaluar en test **una sola vez**. Justificar con métricas, tamaño del archivo y velocidad de inferencia, que importan para Streamlit Cloud.
8. **Guardar:** `modelo.pth` (con `state_dict`) y la lista de clases con su orden.

### Consejos prácticos
- Usar GPU gratuita de Colab o Kaggle y guardar checkpoints en Drive.
- Fijar semillas para poder reproducir los resultados.
- Si el modelo sobreajusta rápido (algo esperable con pocos datos), aumentar el augmentation, congelar más capas o usar más weight decay.
- Registrar cada experimento en una tabla, aunque falle: sirve para la justificación.

### Checklist de la semana
- [ ] Baseline y al menos 2 variantes de fine-tuning comparadas
- [ ] Tabla de resultados con métricas
- [ ] Matriz de confusión y análisis de errores
- [ ] Test evaluado una sola vez
- [ ] `modelo.pth` guardado, probado y con tamaño razonable (idealmente muy por debajo de 100 MB)

---

## Semana 4: Interfaz y despliegue en Streamlit Cloud

**Entregable:** proyecto completo en GitHub, con la app desplegada y su URL.

### Estructura del repositorio (exigida por la consigna)
```
repo/
├── data/                  # datasets o scripts/instrucciones para obtenerlos
├── dev/
│   ├── 01_preparacion_datos.ipynb
│   └── model_dev.ipynb    # entrenamiento y experimentos
└── prod/
    ├── app.py             # interfaz de Streamlit
    ├── modelo.pth         # pesos del modelo entrenado
    ├── utils.py           # preprocesamiento y carga del modelo
    ├── requirements.txt
    └── README.md
```

### Tareas de la aplicación
1. **`utils.py`:**
   - Definir la arquitectura del modelo (la misma que en entrenamiento) y cargar `modelo.pth`.
   - Cargar audio, resamplear, segmentar en ventanas de 3 s y generar el espectrograma con **exactamente el mismo preprocesamiento del entrenamiento**.
   - Función de predicción que promedie las probabilidades de todas las ventanas.
2. **`app.py`:**
   - `st.file_uploader` para subir `.wav` o `.mp3`.
   - `st.audio` para reproducir lo subido.
   - Mostrar el espectrograma (con matplotlib).
   - Mostrar el top-3 de géneros con probabilidades (`st.bar_chart` o barras de progreso).
   - Mensaje claro si el archivo es inválido o demasiado corto.
   - Cargar el modelo con `@st.cache_resource` para no recargarlo en cada interacción.
3. **`requirements.txt`:** `streamlit`, `torch`, `torchvision`, `torchaudio` o `librosa`, `matplotlib`, `numpy`. Para que Streamlit Cloud no instale la versión con GPU (pesada), conviene usar la versión CPU de PyTorch con `--extra-index-url https://download.pytorch.org/whl/cpu`.
4. **`README.md`:** descripción, cómo clonar el repo, instalar dependencias y ejecutar (`streamlit run prod/app.py`), más la URL de la app.
5. Probar la app **en local** con audios que el modelo nunca vio, y con un mp3 real (por ejemplo, una canción conocida de cada género).

### Despliegue
1. Subir todo a GitHub (repo público).
2. En Streamlit Community Cloud: conectar GitHub, elegir el repo y la rama, y como archivo principal `prod/app.py`.
3. Verificar que se instalen las dependencias. Si falla la lectura de mp3, agregar un `packages.txt` con `ffmpeg`.
4. Probar la URL pública desde otro dispositivo.
5. Tener en cuenta que las apps gratuitas "duermen" si no se usan: abrirla unos minutos antes de la presentación.

### Checklist de la semana
- [ ] App funcionando en local
- [ ] Preprocesamiento idéntico al del entrenamiento
- [ ] Repo con la estructura pedida
- [ ] App desplegada y URL incluida en el README
- [ ] Probada con audios nuevos y con mp3 y wav

---

## Semana 5: Presentación final (15 minutos)

**Entregable:** presentación en PowerPoint con demo en vivo de la app desplegada.

### Estructura sugerida (≈ 15 min)
| Bloque | Tiempo | Contenido |
|---|---|---|
| Problema y motivación | 1 min | Qué se resuelve y por qué |
| Dataset | 2 min | GTZAN, balance de clases, limitaciones y riesgo de fuga de datos |
| Creación del dataset | 2 min | Segmentación, espectrogramas, augmentation, splits |
| Entrenamiento | 4 min | Baseline vs. fine-tuning, hiperparámetros, métricas, matriz de confusión |
| Interfaz y despliegue | 2 min | Streamlit, estructura del repo, Streamlit Cloud |
| Demo en vivo | 3 min | Subir canciones y mostrar predicciones |
| Conclusiones | 1 min | Resultados, limitaciones y trabajo futuro |

### Consejos
- Preparar **2 o 3 audios de prueba** de antemano (uno que el modelo acierte con claridad y uno que confunda) y tenerlos guardados en el equipo.
- Tener un **plan B** por si falla internet o la app está dormida: capturas de pantalla o un video corto de la demo, y la app corriendo en local.
- Repartir las secciones entre los integrantes y ensayar con cronómetro.
- Mostrar un error del modelo y explicarlo (por ejemplo, rock confundido con metal) demuestra que se entiende el problema.

---

## División de roles sugerida (grupo de hasta 4)

| Rol | Responsabilidad principal |
|---|---|
| Datos | EDA, splits, preprocesamiento, `Dataset` y `DataLoader` |
| Modelado | Entrenamiento, experimentos y evaluación |
| Aplicación | `app.py`, `utils.py` y despliegue |
| Documentación | README, documento de la semana 1 y presentación |

Todos deberían entender todas las etapas, ya que la presentación y la defensa pueden preguntar por cualquiera.

---

## Mejoras opcionales (si sobra tiempo)
- Comparar espectrograma de Mel contra MFCC.
- Agregar un segundo modelo y permitir elegir entre ambos en la app.
- Mostrar en la app cómo cambia la predicción a lo largo de la canción (probabilidades por ventana).
- Probar un modelo de audio preentrenado (por ejemplo, AST) como comparación, si los recursos lo permiten.
