"""Preprocesamiento: lectura, limpieza, encoding y split."""

import glob

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as cfg


def load_data(path):
    """Lee todos los CSV de la carpeta indicada (o un único CSV) y concatena."""
    path = str(path)
    files = sorted(glob.glob(path + "/*.csv")) if not path.endswith(".csv") else [path]
    if not files:
        raise FileNotFoundError(f"No se encontraron CSVs en {path}")
    try:
        import polars as pl
        dfs = [pl.read_csv(f, infer_schema_length=20_000).to_pandas() for f in files]
    except ImportError:
        dfs = [pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def drop_high_nan(df, threshold=cfg.NAN_THRESHOLD):
    """Descarta columnas con más del ``threshold`` % de NaN."""
    nan_pct = df.isna().mean() * 100
    cols_drop = nan_pct[nan_pct > threshold].index.tolist()
    return df.drop(columns=cols_drop), cols_drop


def _impute_numeric(df, cols, value):
    for col in cols:
        if col in df.columns:
            df[col] = df[col].fillna(value).astype("float32")
    return df


def _one_hot_encode(df, col, known_values):
    """One-hot encoding: valores en ``known_values`` se mantienen, el resto va a OTRO."""
    if col not in df.columns:
        return df
    df[col] = df[col].astype("string").fillna(cfg.OHE_OTHER_LABEL)
    df.loc[~df[col].isin(known_values), col] = cfg.OHE_OTHER_LABEL
    categories = list(known_values) + [cfg.OHE_OTHER_LABEL]
    dummies = pd.get_dummies(pd.Categorical(df[col], categories=categories), prefix=col).astype(int)
    dummies.index = df.index
    return pd.concat([df.drop(columns=[col]), dummies], axis=1)


def process_vars(df):
    """Imputa numéricas con sentinel y aplica one-hot a las categóricas."""
    df = df.replace(["", "null", "None"], np.nan)
    df = _impute_numeric(df, cfg.NUMERIC_FEATURES, cfg.NUMERIC_IMPUTE_VALUE)
    for col, known in cfg.OHE_KNOWN_VALUES.items():
        df = _one_hot_encode(df, col, known)
    if "partition" in df.columns:
        df["partition"] = df["partition"].astype("string")
    return df


def split_by_partition(df, validation_partition=cfg.VALIDATION_PARTITION,
                      test_size=cfg.TEST_SIZE, random_state=cfg.RANDOM_STATE):
    """Validación = ``validation_partition``; train/test = el resto."""
    df_val = df[df["partition"] == validation_partition].copy()
    df_main = df[df["partition"] != validation_partition].copy()
    df_train, df_test = train_test_split(df_main, test_size=test_size, random_state=random_state)
    return df_train, df_test, df_val


def model_feature_columns(df):
    """Columnas que entran al modelo: numéricas + one-hot."""
    numeric = [c for c in cfg.NUMERIC_FEATURES if c in df.columns]
    ohe = []
    for col in cfg.OHE_KNOWN_VALUES:
        ohe.extend([c for c in df.columns if c.startswith(col + "_")])
    return numeric + ohe


def run_preprocessing(data_path, nan_threshold=cfg.NAN_THRESHOLD, save=True):
    """Pipeline completo. Devuelve (df_train, df_test, df_val, metadata)."""
    print(f"[preprocessing] Cargando datos desde {data_path}")
    df = load_data(data_path)
    print(f"  Filas x columnas iniciales: {df.shape}")

    df, cols_drop = drop_high_nan(df, nan_threshold)
    print(f"  Columnas eliminadas (>{nan_threshold}% NaN): {len(cols_drop)}")

    df = process_vars(df)
    df_train, df_test, df_val = split_by_partition(df)
    print(f"  Train={df_train.shape}  Test={df_test.shape}  Val={df_val.shape}")

    if save:
        cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df_train.to_csv(cfg.TRAIN_PATH, index=False)
        df_test.to_csv(cfg.TEST_PATH, index=False)
        df_val.to_csv(cfg.VAL_PATH, index=False)
        print(f"  Splits guardados en {cfg.PROCESSED_DIR}")

    return df_train, df_test, df_val, {"dropped": cols_drop}
