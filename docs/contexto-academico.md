# Contexto académico

Qué pide la cátedra y cómo se mapea a este repo. Lo separamos de [AGENTS.md](../AGENTS.md) porque
ese archivo se carga entero en cada sesión de trabajo y esto se consulta de a ratos: **antes de
planificar una entrega, o para discutir si algo cumple con lo pedido**. Las reglas de cómo se trabaja
sobre el código siguen estando allá.

Trabajo Práctico Integrador de **Redes Neuronales Profundas**, Ingeniería en Sistemas de Información,
UTN Facultad Regional Mendoza.

## La consigna

El PDF de la consigna es material de la cátedra y **no se republica**:
`docs/Trabajo Práctico Integrador - Red Neuronal con Aplicación Web.pdf`. Está en `docs/` para tenerlo
a mano, y `.gitignore` tiene que excluirlo. Pedírselo al grupo o a la cátedra si no lo tenés.

El componente inteligente es un **clasificador de género musical**: recibe un fragmento de audio, lo
convierte en un espectrograma de Mel y predice uno de 10 géneros (blues, classical, country, disco,
hiphop, jazz, metal, pop, reggae, rock) con una CNN preentrenada en ImageNet y ajustada
(*fine-tuning*) sobre GTZAN.

## Requisitos de la cátedra (no negociables)

| Requisito | Estado en este repo |
|---|---|
| Fine-tuning de un modelo preentrenado (**no** usarlo tal cual) | ResNet18 con pesos de ImageNet, ajustado en `dev/03_train.ipynb` |
| Entrenamiento en **PyTorch** | `dev/03_train.ipynb` |
| Dataset público | GTZAN, partición *fault-filtered* en Hugging Face (ver la sección 3 de AGENTS.md) |
| Interfaz en **Streamlit**, funcional (no hace falta UI elaborada) | `prod/app.py` |
| Desplegada en hosting gratuito (se recomienda Streamlit Cloud), con la URL en el README | pendiente |
| Estructura `data/` + `dev/` + `prod/` | ver la sección 2 de AGENTS.md (con `docs/` de más) |
| `prod/` con `app.py`, `utils.py`, `requirements.txt`, `README.md` y `modelo.pth` | pendiente |
| Notebooks que documenten dataset, entrenamiento y evaluación | los cinco pasos de `dev/` **son** notebooks; la corrida que se entrega se hace en Colab (ver la sección 5 de AGENTS.md) |
| Un PDF de resumen y uno de evidencia por paso, más el documento general vivo | ver la sección 6 de AGENTS.md |
| Presentación final en PowerPoint (15 min) con demo en vivo | pendiente |

> El PDF que tenemos es la edición con fechas de 2025 (mayo–junio). **No tomar esas fechas como las
> de esta cursada**: confirmar el cronograma vigente antes de usarlas para planificar.

## Mapa entre las etapas y el pipeline

Las filas son las entregas tal como las enumera la consigna. **Nuestra cadencia no es semanal:** se
avanza y se entrega por etapa terminada.

| Entrega de la cátedra | Pasos del pipeline | Qué se entrega |
|---|---|---|
| Semana 1: elección del dataset | — | Documento con 3 propuestas |
| Semana 2: dataset en PyTorch | 1 y 2 | `dev/02_preprocess_and_dataset.ipynb` y datos preparados |
| Semana 3: entrenamiento y selección | 3 y 4 | `dev/03_train.ipynb`, `dev/04_evaluate_model.ipynb` y modelo entrenado |
| Semana 4: interfaz y despliegue | 5 | `prod/` completo, repo en GitHub y URL de la app |
| Presentación final | — | PowerPoint de 15 min y demo en vivo |

La corrida que se entrega se hace en Colab de punta a punta y vive fuera del repo (sección 5 de
AGENTS.md). El vehículo de cada entrega es el [repositorio
público](https://github.com/sedeverino/clasificador-generos-musicales) más el PDF de resumen de la
etapa; si la cátedra pide el archivo en vez del link, se baja de Colab el `.ipynb` ejecutado.
