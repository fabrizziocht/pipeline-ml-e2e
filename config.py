"""Constantes del pipeline ML E2E (CU Venta)."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
POSTPROCESSED_DIR = DATA_DIR / "postprocessed"
MONITORING_DIR = DATA_DIR / "monitoring"
REPLICA_DIR = DATA_DIR / "replica"

TRAIN_PATH = PROCESSED_DIR / "df_train.csv"
TEST_PATH = PROCESSED_DIR / "df_test.csv"
VAL_PATH = PROCESSED_DIR / "df_val.csv"
BEST_MODEL_PATH = PROCESSED_DIR / "best_model.joblib"
GRP_DIST_REF_PATH = PROCESSED_DIR / "grp_ejec_train_dist.json"
POST_PATH = POSTPROCESSED_DIR / "output_tlv.csv"
METRICS_HISTORY_PATH = MONITORING_DIR / "metrics_history.csv"

TARGET_COL = "target"
GROUP_COL = "grp_campecs06m"
VALIDATION_PARTITION = "p10"

NUMERIC_FEATURES = [
    "nro_producto_6m", "prom_uso_tc_rccsf3m", "ctd_sms_received",
    "max_usotcribksf06m", "ctd_camptot06m", "dsv_svppallsf06m",
    "prm_svprmecs06m", "ctd_app_productos_m1", "ctd_campecsm01",
    "lin_tcrrstsf03m", "mnt_ptm", "dif_no_gestionado_4meses",
    "max_campecs06m", "beta_pctusotcr12m", "rat_disefepnm01",
    "flg_saltotppe12m", "prom_sow_lintcribksf3m", "openhtml_1m",
    "nprod_1m", "nro_transfer_6m", "max_usotcrrstsf03m",
    "prm_cnt_fee_amt_u7d", "pas_avg6m_max12m", "beta_saltotppe12m",
    "seg_un", "ant_ultprdallsf", "avg_sald_pas_3m", "pas_1m_avg3m",
    "num_incrsaldispefe06m", "cnl_age_p4m_p12m", "cnl_atm_p4m_p12m",
    "cre_lin_tc_rccibk_m07", "prm_svprmlibdis06m", "ingreso_neto",
    "max_nact_12m", "cre_sldtotfinprm03", "dif_contacto_efectivo_10meses",
    "act_1m_avg3m", "monto_consumos_ecommerce_tc", "ctd_camptotm01",
    "prop_atm_4m", "prom_pct_saldopprcc6m", "apppag_1m",
    "nro_configuracion_6m", "act_avg6m_max12m", "sldvig_tcrsrcf",
    "prom_score_acepta_12meses", "telefonos_6meses", "pas_1m_avg6m",
    "ctd_camptototrcnl06m", "prm_saltotrdpj03m", "bpitrx_1m",
    "prm_lintcribksf03m", "ctd_entrdm01", "avg_openhtml_6m", "tea",
    "pct_usotcrm01", "senthtml_1m",
]

OHE_KNOWN_VALUES = {"ent_1erlntcrallsfm01": ["INTERBANK"]}
OHE_OTHER_LABEL = "OTRO"

NAN_THRESHOLD = 80
NUMERIC_IMPUTE_VALUE = -9999999
TEST_SIZE = 0.30
RANDOM_STATE = 123

PSI_BUCKETS_FEATURES = 1000
PSI_BUCKETS_SCORES = 100
PSI_THRESHOLD_WARN = 0.10
PSI_THRESHOLD_ALERT = 0.25

OPTUNA_N_TRIALS = 30
MLFLOW_EXPERIMENT_NAME = "cu_venta_e2e"
MLFLOW_MODEL_NAME = "cu_venta_xgb"

OPTUNA_SPACE = {
    "n_estimators": (50, 500),
    "max_depth": (3, 10),
    "learning_rate": (1e-3, 0.3),
    "subsample": (0.5, 1.0),
    "colsample_bytree": (0.5, 1.0),
}

MAX_DECAY_PERCENT = 10.0

DIST_GE = [0, 0.035, 0.087, 0.237, 0.393, 0.529, 0.664, 0.787, 0.862, 0.95, 1.0]

REPLICA_TIPDOC = "1"
REPLICA_MODELO = "EC OMNICANAL"

REPLICA_FEATURES = ["flg_saltotppe12m", "ctd_campecsm01", "prom_uso_tc_rccsf3m"]
