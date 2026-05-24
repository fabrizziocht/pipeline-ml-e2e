"""Score TLV, grupos de ejecución y réplica pipe-delimitada.

Fórmula TLV:
    puntuacion_tlv = prob * prob_value_contact * log(monto + 1) * prob_frescura
prob_frescura por grp_campecs06m:
    G1->0.066, G2->0.028, G3->0.022, G4->0.008, otros->0.004
"""

from datetime import date

import numpy as np
import pandas as pd

import config as cfg


def get_groups(scores, df_post):
    """Aplica fórmula TLV y asigna grupo_ejec_tlv (1-10) por cuantiles DIST_GE."""
    df_post = df_post.copy()
    df_post["prob"] = scores
    df_post["prob_frescura"] = np.where(
        df_post["grp_campecs06m"] == "G1", 0.066,
        np.where(df_post["grp_campecs06m"] == "G2", 0.028,
                 np.where(df_post["grp_campecs06m"] == "G3", 0.022,
                          np.where(df_post["grp_campecs06m"] == "G4", 0.008,
                                   0.004))))
    df_post["prob_value_contact"] = df_post["prob_value_contact"].fillna(0.000001)
    df_post["puntuacion_tlv"] = (
        df_post["prob"]
        * df_post["prob_value_contact"]
        * np.log(df_post["monto"] + 1)
        * df_post["prob_frescura"]
    )
    df_post["grupo_ejec_tlv"] = pd.qcut(
        df_post["puntuacion_tlv"], q=cfg.DIST_GE,
        labels=[10, 9, 8, 7, 6, 5, 4, 3, 2, 1])
    return df_post


def run_postprocessing(scores, df_post, output_path=None):
    """get_groups() con guardado opcional a CSV."""
    result = get_groups(np.asarray(scores), df_post)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index=False)
        print(f"[postprocessing] TLV guardado en {output_path}")
    return result


def save_replica(df_post, partition, model_name=cfg.MLFLOW_MODEL_NAME,
                 dir_s3=cfg.REPLICA_DIR / "s3",
                 dir_athena=cfg.REPLICA_DIR / "athena",
                 dir_onpremise=cfg.REPLICA_DIR / "onpremise"):
    """Réplica pipe-delimitada en s3/athena/onpremise."""
    f1, f2, f3 = cfg.REPLICA_FEATURES
    df_rep = pd.DataFrame({
        "codmes": df_post["partition"],
        "tipdoc": cfg.REPLICA_TIPDOC,
        "coddoc": df_post["key_value"],
        "puntuacion": df_post["puntuacion_tlv"],
        "modelo": cfg.REPLICA_MODELO,
        "fec_replica": date.today().strftime("%Y%m%d"),
        "grupo_ejec": df_post["grupo_ejec_tlv"].astype(int),
        "score": df_post["prob"],
        "orden": "",
        f1: df_post[f1],
        f2: df_post[f2],
        f3: df_post[f3],
    })
    df_rep = df_rep.sort_values("puntuacion", ascending=False)
    df_rep = df_rep.drop_duplicates("coddoc", keep="first")
    df_rep["orden"] = df_rep["puntuacion"].rank(method="first", ascending=False).astype(int)

    paths = {}
    for tag, directory in [("s3", dir_s3), ("athena", dir_athena), ("onpremise", dir_onpremise)]:
        directory.mkdir(parents=True, exist_ok=True)
        out = directory / f"scr_{model_name}_{partition}.txt"
        df_rep.to_csv(out, sep="|", index=False)
        paths[tag] = out
        print(f"[postprocessing] Réplica {tag}: {out}")
    return paths
