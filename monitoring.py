"""Monitoreo: PSI, AUC y Recall por decil."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as cfg


def calculate_psi(expected, actual, buckets=cfg.PSI_BUCKETS_FEATURES):
    """PSI = sum((E - A) * ln(E / A)) sobre buckets percentiles."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    e = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    a = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    e = np.where(e == 0, 1e-6, e)
    a = np.where(a == 0, 1e-6, a)
    return float(np.sum((e - a) * np.log(e / a)))


def psi_flag(psi):
    """OK / WARN / ALERT según el valor de PSI."""
    if psi < cfg.PSI_THRESHOLD_WARN:
        return "OK"
    if psi < cfg.PSI_THRESHOLD_ALERT:
        return "WARN"
    return "ALERT"


def psi_features(df_ref, df_actual, buckets=cfg.PSI_BUCKETS_FEATURES):
    """PSI feature-by-feature sobre columnas numéricas comunes."""
    rows = []
    for col in df_actual.columns:
        if col not in df_ref.columns or not pd.api.types.is_numeric_dtype(df_actual[col]):
            continue
        ref = df_ref[col].dropna().to_numpy()
        act = df_actual[col].dropna().to_numpy()
        if len(ref) == 0 or len(act) == 0:
            continue
        psi = calculate_psi(ref, act, buckets)
        rows.append({"feature": col, "psi": psi, "flag": psi_flag(psi)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def compute_recall_by_decile(y_true, scores, n_deciles=10):
    """Recall acumulado por decil (decil 1 = top scores)."""
    df = pd.DataFrame({"score": np.asarray(scores), "target": np.asarray(y_true)})
    df["decil"] = pd.qcut(df["score"], q=n_deciles,
                          labels=range(n_deciles, 0, -1), duplicates="drop")
    df = df.sort_values("decil")
    total = df["target"].sum()
    if total == 0:
        return pd.DataFrame()
    result, cum = [], 0
    for d in range(1, n_deciles + 1):
        mask = df["decil"] == d
        cum += df.loc[mask, "target"].sum()
        result.append({"decil": d, "n": int(mask.sum()),
                       "positivos": int(df.loc[mask, "target"].sum()),
                       "recall_acumulado": float(cum / total)})
    return pd.DataFrame(result)


def run_monitoring(df_train, df_val, val_scores=None, train_scores=None,
                   id_cols=None, target_col=cfg.TARGET_COL,
                   output_dir=cfg.MONITORING_DIR, mlflow_active=False):
    """PSI features + PSI scores + AUC + Recall por decil. Devuelve dict con
    ``alert=True`` si el PSI del score supera el umbral de reentrenamiento."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

    if id_cols is None:
        id_cols = [target_col, cfg.GROUP_COL]
    df_train_psi = df_train.drop(columns=[c for c in id_cols if c in df_train.columns])
    df_val_psi = df_val.drop(columns=[c for c in id_cols if c in df_val.columns])

    psi_df = psi_features(df_train_psi, df_val_psi)
    psi_df.to_csv(output_dir / f"psi_features_{ts}.csv", index=False)
    n_alert = (psi_df["flag"] == "ALERT").sum() if not psi_df.empty else 0
    print(f"[monitoring] PSI features: {len(psi_df)} columnas, {n_alert} en ALERT")

    psi_score = 0.0
    if val_scores is not None and train_scores is not None:
        psi_score = calculate_psi(train_scores, val_scores, cfg.PSI_BUCKETS_SCORES)
        print(f"[monitoring] PSI score: {psi_score:.4f} [{psi_flag(psi_score)}]")

    result = {"psi_features": psi_df, "psi_score": psi_score}

    if val_scores is not None and target_col in df_val.columns:
        y_val = df_val[target_col].to_numpy()
        try:
            result["auc_val"] = roc_auc_score(y_val, val_scores)
            print(f"[monitoring] AUC validación: {result['auc_val']:.4f}")
        except ValueError:
            result["auc_val"] = None
        recall_df = compute_recall_by_decile(y_val, val_scores)
        result["recall_decil"] = recall_df
        if not recall_df.empty:
            recall_df.to_csv(output_dir / f"recall_decil_{ts}.csv", index=False)

    result["alert"] = bool(psi_score >= cfg.PSI_THRESHOLD_ALERT)

    if mlflow_active:
        try:
            import mlflow
            mlflow.log_metric("psi_score", psi_score)
            if result.get("auc_val") is not None:
                mlflow.log_metric("auc_val", result["auc_val"])
            mlflow.log_metric("n_features_alert", int(n_alert))
        except Exception as exc:
            print(f"[monitoring] MLflow logging falló: {exc}")

    return result
