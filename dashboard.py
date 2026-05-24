"""Dashboard del pipeline ML E2E.

Ejecutar:
    streamlit run dashboard.py
"""

import glob

import pandas as pd
import streamlit as st

import config as cfg

st.set_page_config(page_title="Pipeline ML E2E — Dashboard", layout="wide")
st.title("Pipeline ML E2E")


def _load_outputs():
    files = sorted(glob.glob(str(cfg.POSTPROCESSED_DIR / "output_tlv_*.csv")))
    if files:
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if cfg.POST_PATH.exists():
        return pd.read_csv(cfg.POST_PATH)
    return pd.DataFrame()


df = _load_outputs()
if df.empty:
    st.warning(
        "No hay salidas de inferencia. Ejecutar `python main.py --mode inference` primero.")
    st.stop()

particiones = sorted(df["partition"].unique())
seleccion = st.sidebar.multiselect(
    "Particiones", particiones, default=particiones)
df = df[df["partition"].isin(seleccion)] if seleccion else df

st.sidebar.metric("Registros", f"{len(df):,}")
st.sidebar.metric("Particiones", len(seleccion))


st.header("Distribución de grupos de ejecución")
counts = df["grupo_ejec_tlv"].value_counts().sort_index()
st.bar_chart(counts)


st.header("Evolución de AUC y PSI por partición")
if cfg.METRICS_HISTORY_PATH.exists():
    history = pd.read_csv(cfg.METRICS_HISTORY_PATH)
    history = history.sort_values(
        "timestamp").drop_duplicates("partition", keep="last")
    history = history.set_index("partition").reindex(
        sorted(history["partition"].unique()))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("AUC validación")
        st.line_chart(history["auc_val"])
    with c2:
        st.subheader("PSI score")
        st.line_chart(history[["psi_score", "psi_grupos"]])
else:
    st.info(
        "Sin histórico todavía. Correr `python main.py --mode inference` para alimentar.")


st.header("Top 20 clientes por puntuación TLV")
top = (df.nlargest(20, "puntuacion_tlv")
       [["partition", "key_value", "prob", "puntuacion_tlv", "grupo_ejec_tlv"]])
st.dataframe(top)


st.header("Efectividad y monto promedio por grupo")
c1, c2 = st.columns(2)
with c1:
    st.subheader("Efectividad (%) por grupo")
    if "target" in df.columns:
        eff = df.groupby("grupo_ejec_tlv")["target"].mean() * 100
        st.bar_chart(eff)
    else:
        st.info("`target` no disponible.")
with c2:
    st.subheader("Monto promedio por grupo")
    avg_monto = df.groupby("grupo_ejec_tlv")["monto"].mean()
    st.bar_chart(avg_monto)


if len(seleccion) > 1:
    st.header("Efectividad y monto promedio por grupo y partición")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Efectividad (%)")
        if "target" in df.columns:
            piv = (df.groupby(["grupo_ejec_tlv", "partition"])[
                   "target"].mean() * 100).unstack()
            st.line_chart(piv)
    with c2:
        st.subheader("Monto promedio")
        piv = df.groupby(["grupo_ejec_tlv", "partition"])[
            "monto"].mean().unstack()
        st.line_chart(piv)
