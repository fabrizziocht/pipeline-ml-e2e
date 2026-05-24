"""Orquestador del pipeline ML E2E.

Modos:
    python main.py --mode train
    python main.py --mode inference --partition p10

Reentrenamiento automático si rompe el PSI del score o el PSI sobre la
matriz de ejecución por grupo.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg
import monitoring as mon
import postprocessing as posp
import preprocessing as pp
import training as tr



def _header(title):
    print(f"\n{'=' * 70}\n  {title}\n{'=' * 70}")


def _snapshot_grp_dist(model, df_train):
    """Guarda la distribución de grupo_ejec_tlv del train como referencia."""
    X_train, _ = tr._xy(df_train)
    scores = model.predict_proba(X_train)[:, 1]
    df_groups = posp.run_postprocessing(scores, df_train.copy())
    dist = df_groups["grupo_ejec_tlv"].value_counts(normalize=True).sort_index()
    cfg.GRP_DIST_REF_PATH.parent.mkdir(parents=True, exist_ok=True)
    cfg.GRP_DIST_REF_PATH.write_text(json.dumps({str(k): float(v) for k, v in dist.items()}))


def _grp_ejec_drift(df_post):
    """PSI sobre la matriz de ejecución por grupo (actual vs train)."""
    if not cfg.GRP_DIST_REF_PATH.exists():
        return 0.0
    ref = json.loads(cfg.GRP_DIST_REF_PATH.read_text())
    actual = df_post["grupo_ejec_tlv"].value_counts(normalize=True).sort_index()
    actual_dict = {str(k): float(v) for k, v in actual.items()}
    groups = sorted(set(ref) | set(actual_dict), key=lambda x: int(float(x)))
    ref_arr = np.array([max(ref.get(g, 1e-6), 1e-6) for g in groups])
    act_arr = np.array([max(actual_dict.get(g, 1e-6), 1e-6) for g in groups])
    psi = float(np.sum((ref_arr - act_arr) * np.log(ref_arr / act_arr)))
    print(f"[main] PSI matriz de ejecución por grupo: {psi:.4f} [{mon.psi_flag(psi)}]")
    return psi


def _log_metrics(partition, monitor_result, grp_psi):
    """Acumula AUC y PSI por inferencia en metrics_history.csv."""
    row = pd.DataFrame([{
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
        "partition": partition,
        "auc_val": monitor_result.get("auc_val"),
        "psi_score": monitor_result.get("psi_score"),
        "psi_grupos": grp_psi,
    }])
    cfg.MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    if cfg.METRICS_HISTORY_PATH.exists():
        row = pd.concat([pd.read_csv(cfg.METRICS_HISTORY_PATH), row], ignore_index=True)
    row.to_csv(cfg.METRICS_HISTORY_PATH, index=False)


def run_training(input_path, n_trials=cfg.OPTUNA_N_TRIALS):
    """Pipeline de entrenamiento sobre todas las particiones."""
    _header("ENTRENAMIENTO")
    df_train, df_test, df_val, _ = pp.run_preprocessing(input_path)

    _header("MONITOREO PSI features (train vs val)")
    mon.run_monitoring(df_train, df_val)

    _header(f"AutoML XGBoost + Optuna ({n_trials} trials) + MLflow")
    _, model = tr.train_and_log(n_trials=n_trials)

    _snapshot_grp_dist(model, df_train)


def run_inference(input_path, partition, max_retrain=1,
                  n_trials=cfg.OPTUNA_N_TRIALS, _retrains=0):
    """Inferencia sobre una partición + postprocesamiento + réplica."""
    _header(f"INFERENCIA (partition={partition})")
    try:
        model = tr.load_best_model()
    except FileNotFoundError as exc:
        print(exc)
        sys.exit(1)

    df_train, _, df_val_all, _ = pp.run_preprocessing(input_path, save=False)
    df_full = pd.concat([df_train, df_val_all], ignore_index=True)
    df_target = df_full[df_full["partition"] == partition].copy()
    if df_target.empty:
        print(f"[main] No hay registros para partition={partition}.")
        sys.exit(1)
    print(f"[main] Registros a inferenciar: {len(df_target)}")

    X_train, _ = tr._xy(df_train)
    X_target, _ = tr._xy(df_target)
    train_scores = model.predict_proba(X_train)[:, 1]
    val_scores = model.predict_proba(X_target)[:, 1]

    _header("MONITOREO PSI scores + AUC + Recall por decil")
    monitor_result = mon.run_monitoring(
        df_train, df_target, val_scores=val_scores, train_scores=train_scores)

    _header("POSTPROCESAMIENTO TLV + grupos de ejecución")
    df_post = posp.run_postprocessing(val_scores, df_target, cfg.POST_PATH)
    df_post.to_csv(cfg.POSTPROCESSED_DIR / f"output_tlv_{partition}.csv", index=False)
    posp.save_replica(df_post, partition=partition)

    grp_psi = _grp_ejec_drift(df_post)
    _log_metrics(partition, monitor_result, grp_psi)
    needs_retrain = monitor_result["alert"] or grp_psi >= cfg.PSI_THRESHOLD_ALERT
    if needs_retrain and _retrains < max_retrain:
        print(f"\n[main] ALERTA: drift >= {cfg.PSI_THRESHOLD_ALERT}. Reentrenando...")
        run_training(input_path, n_trials=n_trials)
        run_inference(input_path, partition, max_retrain, n_trials, _retrains + 1)
    elif needs_retrain:
        print(f"[main] Drift detectado pero max_retrain={max_retrain} alcanzado.")


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML E2E - CU Venta")
    parser.add_argument("--mode", choices=["train", "inference"], required=True)
    parser.add_argument("--input", type=Path, default=cfg.RAW_DIR)
    parser.add_argument("--partition", type=str, default=cfg.VALIDATION_PARTITION)
    parser.add_argument("--max-retrain", type=int, default=1)
    parser.add_argument("--n-trials", type=int, default=cfg.OPTUNA_N_TRIALS)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"No existe {args.input}. Ubicar los CSV en data/raw/.")
        sys.exit(1)

    start = time.time()
    if args.mode == "train":
        run_training(args.input, n_trials=args.n_trials)
    else:
        run_inference(args.input, args.partition, args.max_retrain, args.n_trials)
    print(f"\n[main] Pipeline completado en {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
