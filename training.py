"""Entrenamiento XGBoost con Optuna + MLflow + joblib."""

import joblib
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

import config as cfg
import preprocessing as pp

try:
    import mlflow
    import mlflow.xgboost
    _MLFLOW_AVAILABLE = True
except ImportError:
    _MLFLOW_AVAILABLE = False

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _xy(df):
    cols = pp.model_feature_columns(df)
    X = df[cols].copy()
    y = df[cfg.TARGET_COL] if cfg.TARGET_COL in df.columns else None
    return X, y


def _scale_pos_weight(y):
    pos, neg = (y == 1).sum(), (y == 0).sum()
    return float(neg / pos) if pos > 0 else 1.0


def _decay_pct(auc_train, auc_test):
    return ((auc_train - auc_test) / auc_train) * 100 if auc_train > 0 else float("inf")


def _build_objective(X_train, y_train, X_test, y_test, spw):
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", *cfg.OPTUNA_SPACE["n_estimators"]),
            "max_depth": trial.suggest_int("max_depth", *cfg.OPTUNA_SPACE["max_depth"]),
            "learning_rate": trial.suggest_float("learning_rate", *cfg.OPTUNA_SPACE["learning_rate"], log=True),
            "subsample": trial.suggest_float("subsample", *cfg.OPTUNA_SPACE["subsample"]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *cfg.OPTUNA_SPACE["colsample_bytree"]),
            "scale_pos_weight": spw, "eval_metric": "logloss",
            "tree_method": "hist", "n_jobs": -1, "random_state": cfg.RANDOM_STATE,
        }
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        return roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    return objective


def train_and_log(train_path=cfg.TRAIN_PATH, test_path=cfg.TEST_PATH,
                  val_path=cfg.VAL_PATH, n_trials=cfg.OPTUNA_N_TRIALS,
                  experiment_name=cfg.MLFLOW_EXPERIMENT_NAME):
    """Optuna + reentrena con best_params + persiste en joblib y MLflow."""
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    X_train, y_train = _xy(df_train)
    X_test, y_test = _xy(df_test)
    print(f"[training] Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"  Positivos: {int(y_train.sum())} ({y_train.mean() * 100:.2f} %)")

    spw = _scale_pos_weight(y_train)
    study = optuna.create_study(direction="maximize")
    study.optimize(_build_objective(X_train, y_train, X_test, y_test, spw),
                   n_trials=n_trials, show_progress_bar=True)
    print(f"  Mejor AUC test (Optuna): {study.best_value:.4f}")
    print(f"  Mejores parámetros: {study.best_params}")

    best_params = {**study.best_params, "scale_pos_weight": spw,
                   "eval_metric": "logloss", "tree_method": "hist",
                   "n_jobs": -1, "random_state": cfg.RANDOM_STATE}
    model = xgb.XGBClassifier(**best_params)
    model.fit(X_train, y_train)

    auc_train = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    auc_test = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    decay = _decay_pct(auc_train, auc_test)
    print(f"  AUC train: {auc_train:.4f} | AUC test: {auc_test:.4f} | Decay: {decay:.2f}%")
    if decay >= cfg.MAX_DECAY_PERCENT:
        print(f"  [WARN] Decay {decay:.2f}% >= {cfg.MAX_DECAY_PERCENT}%: modelo sobreajustado.")

    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, cfg.BEST_MODEL_PATH)
    print(f"  Modelo guardado en {cfg.BEST_MODEL_PATH}")

    run_id = None
    if _MLFLOW_AVAILABLE:
        try:
            if not hasattr(model, "_estimator_type"):
                model._estimator_type = "classifier"
            mlflow.set_experiment(experiment_name)
            with mlflow.start_run() as run:
                mlflow.log_params(best_params)
                mlflow.log_metric("test.auc", auc_test)
                mlflow.log_metric("train.auc", auc_train)
                mlflow.log_metric("decay_pct", decay)
                mlflow.xgboost.log_model(model, artifact_path="model",
                                         registered_model_name=cfg.MLFLOW_MODEL_NAME)
                run_id = run.info.run_id
            print(f"  MLflow run_id: {run_id}")
        except Exception as exc:
            print(f"  [WARN] MLflow logging falló: {exc}")

    return run_id, model


def load_best_model(path=cfg.BEST_MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Ejecutar `python main.py --mode train`.")
    return joblib.load(path)
