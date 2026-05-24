# Pipeline ML Tarea 2 Implementación Pipeline ML E2E

Alumno: Fabrizzio Chavez Tejada

## Setup

Requiere Python 3.10+

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Descargar desde
<https://drive.google.com/drive/folders/1BbaYLS_Cy5pbvfE6JH3P7KlLdlRf_Cds>
y colocar los CSV en `data/raw/`.

## Uso

Entrenamiento sobre todas las particiones disponibles en `data/raw/`:

```bash
python main.py --mode train
```

Inferencia sobre una partición:

```bash
python main.py --mode inference --partition p10
```

Dashboard de resultados y monitoreo:

```bash
streamlit run dashboard.py
```

Visualizar experimentos:

```bash
mlflow ui
```

### Flags de ejecución

| Flag | Default | Descripción |
| --- | --- | --- |
| `--mode` | (requerido) | `train` o `inference` |
| `--input` | `data/raw/` | Carpeta o CSV de entrada |
| `--partition` | `p10` | Partición a inferenciar |
| `--n-trials` | 30 | Iteraciones de Optuna |
| `--max-retrain` | 1 | Reentrenamientos automáticos por ejecución |

## Estructura

```text
ml-pipeline/
├── main.py             Orquestador (CLI)
├── preprocessing.py    Lectura, limpieza, encoding, split por partición
├── training.py         XGBoost + Optuna + MLflow + joblib
├── monitoring.py       PSI, AUC, Recall por decil
├── postprocessing.py   Score TLV, grupos de ejecución, réplica
├── dashboard.py        Dashboard Streamlit
├── config.py           Constantes
├── requirements.txt
└── data/
    ├── raw/            CSVs del dataset
    ├── processed/      Splits, modelo persistido (best_model.joblib)
    ├── postprocessed/  output_tlv.csv y output_tlv_<particion>.csv
    ├── monitoring/     Reportes PSI por timestamp, metrics_history.csv
    └── replica/{s3, athena, onpremise}/  scr_<modelo>_<particion>.txt
```

## Reentrenamiento automático

Durante la inferencia se calculan dos métricas de drift contra el train de referencia:

- PSI del score predicho.
- PSI de la distribución de `grupo_ejec_tlv`.

Si alguna supera 0.25 el pipeline relanza el entrenamiento y vuelve a inferenciar. El límite de reintentos por ejecución se controla con `--max-retrain`.

## Dirección Repositorio

- <https://github.com/fabrizziocht/pipeline-ml-e2e.git>
