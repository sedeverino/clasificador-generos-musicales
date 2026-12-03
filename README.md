# Clasificador de géneros musicales

Aplicación web que recibe un fragmento de audio y predice a cuál de diez géneros musicales
pertenece: **blues, classical, country, disco, hiphop, jazz, metal, pop, reggae** y **rock**.

Trabajo Práctico Integrador de **Redes Neuronales Profundas**, Ingeniería en Sistemas de
Información, UTN Facultad Regional Mendoza.

## Cómo funciona

El audio no se clasifica como señal sino **como imagen**: se corta en ventanas de 3 segundos, cada
ventana se convierte en un espectrograma de Mel en escala logarítmica, y ese espectrograma alimenta
una red convolucional preentrenada en ImageNet (**ResNet18**) a la que se le hizo *fine-tuning* sobre
el dataset del problema.

```
audio (.wav/.mp3) → ventanas de 3 s → espectrograma de Mel → CNN (fine-tuning) → probabilidades por género
```

La predicción que se muestra es la del clip completo, no la de una ventana: se promedian las
probabilidades de todas sus ventanas y se informa el **top 3** de géneros.

| | |
|---|---|
| **Dataset** | [GTZAN *fault-filtered*](https://huggingface.co/datasets/yangwang825/gtzan) — 930 clips de 30 s (443 / 197 / 290 para entrenamiento, validación y prueba) |
| **Modelo** | ResNet18 (`IMAGENET1K_V1`) con *fine-tuning* en dos fases |
| **Framework** | PyTorch + torchvision |
| **Interfaz** | Streamlit |
| **App desplegada** | pendiente |

## Estructura del repositorio

```
dev/     Los 5 pasos del pipeline, cada uno un notebook ejecutable en local y en Colab,
         más los módulos compartidos (config.py, audio_utils.py, model_utils.py).
prod/    La app de Streamlit. Es lo único que necesita el despliegue, y corre sola:
         no importa nada de dev/ ni de data/.
docs/    Documentación: un PDF de resumen y uno de evidencia por cada paso, y el
         documento general con todo el ciclo de vida del proyecto.
data/    Todo lo que genera el pipeline (audios, tensores, checkpoints, resultados).
         NO se versiona: se regenera corriendo los pasos 1 y 2.
```

> La consigna pide las carpetas `data/`, `dev/` y `prod/`. `docs/` es un agregado del grupo.

## El pipeline

Cada paso consume lo que produjo el anterior, y se corre sin abrir el notebook:

```bash
pip install -r dev/requirements.txt      # Python 3.11 o 3.12
jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1800 \
        dev/01_download_and_extract.ipynb
```

| Paso | Notebook | Qué produce |
|---|---|---|
| 1 | `01_download_and_extract.ipynb` | Descarga GTZAN y extrae los WAV |
| 2 | `02_preprocess_and_dataset.ipynb` | Espectrogramas en ventanas, listos para entrenar |
| 3 | `03_train.ipynb` | *Fine-tuning* de ResNet18 (**necesita GPU: se corre en Colab**) |
| 4 | `04_evaluate_model.ipynb` | Métricas, matriz de confusión y reportes |
| 5 | `05_export_model.ipynb` | Exporta el modelo a `prod/modelo.pth` |

Preparación, una vez por máquina:

```bash
python -m ipykernel install --user --name genero-musical --display-name "genero-musical"
nbstripout --install --attributes .gitattributes
```

## Cómo ejecutar la app

```bash
pip install -r prod/requirements.txt
streamlit run prod/app.py
```

## Documentación

- **[AGENTS.md](AGENTS.md)** — cómo se trabaja sobre este repo y qué no hay que romper. Léelo antes
  de tocar código.
- **[docs/contexto-academico.md](docs/contexto-academico.md)** — qué pide la cátedra y cómo se mapea
  al pipeline.
- **`docs/docGeneral_clasificadorGenerosMusicales.pdf`** — el ciclo de vida completo del proyecto, en
  un documento que crece con cada etapa.
- **`docs/pasos/`** y **`docs/corridas/`** — por cada paso, un resumen de hasta 7 páginas que explica
  el código, y la evidencia de la corrida que lo produjo.

## Estado

En desarrollo. Hecho: la estructura del repositorio y el sistema de documentación. Lo que sigue: los
módulos compartidos y el paso 1.
