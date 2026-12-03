"""Step 7: Interactive Streamlit + Plotly web app with CSV upload and live DBSCAN results."""

from __future__ import annotations

import importlib
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

prep_mod = importlib.import_module("src.01_preprocessing")
clust_mod = importlib.import_module("src.02_clustering")
val_mod = importlib.import_module("src.03_validation")

DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
GRAPHS_DIR = ROOT / "graphs"

st.set_page_config(
    page_title="Coal Mine Monitoring System — DBSCAN Dashboard",
    page_icon="⛏️",
    layout="wide",
)


def _fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _render_cluster_png(df: pd.DataFrame) -> bytes:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    noise = df[df["Cluster"] == -1]
    clustered = df[df["Cluster"] != -1]
    if not noise.empty:
        ax.scatter(
            noise["Ground_Movement"], noise["Strain"],
            c="#94A3B8", marker="x", s=28, alpha=0.75, label=f"Noise (-1) [n={len(noise)}]",
        )
    cmap = plt.get_cmap("tab10")
    for idx, cid in enumerate(sorted(clustered["Cluster"].unique())):
        sub = clustered[clustered["Cluster"] == cid]
        regime = str(sub["Cluster_Regime"].iloc[0])
        ax.scatter(
            sub["Ground_Movement"], sub["Strain"],
            color=cmap(idx % 10), s=18, alpha=0.72,
            label=f"Cluster {cid} ({regime}, n={len(sub)})",
        )
    ax.set_title("DBSCAN Clustering: Ground Movement vs. Rock Strain")
    ax.set_xlabel("Ground Movement (mm)")
    ax.set_ylabel("Strain")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=True, loc="upper left")
    return _fig_to_png_bytes(fig)


def _run_live_pipeline(
    raw_sensors: pd.DataFrame,
    raw_incidents: pd.DataFrame | None,
    auto_tune: bool,
    eps: float,
    min_samples: int,
    pred_window_h: float,
) -> dict:
    cleaned_df, prep_summary = prep_mod.preprocess_dataframe(raw_sensors)
    cluster_df, tuning_df, clust_summary = clust_mod.cluster_dataframe(
        cleaned_df,
        eps=None if auto_tune else eps,
        min_samples=None if auto_tune else min_samples,
    )
    alerts_df, val_df, metrics_df, val_summary = val_mod.validate_dataframe(
        cluster_df, raw_incidents, prediction_window_hours=pred_window_h
    )
    return {
        "prep_summary": prep_summary,
        "cleaned_df": cleaned_df,
        "cluster_df": cluster_df,
        "tuning_df": tuning_df,
        "clust_summary": clust_summary,
        "alerts_df": alerts_df,
        "val_df": val_df,
        "metrics_df": metrics_df,
        "val_summary": val_summary,
        "incidents_df": raw_incidents if raw_incidents is not None else pd.DataFrame(),
    }


def main() -> None:
    st.title("⛏️ Coal Mine Monitoring System — DBSCAN Subsidence Pattern Analysis")
    st.caption(
        "DBSCAN-Based Early Detection of Underground Coal Mine Subsidence Event Clusters Using Low-Cost Sensor Networks "
        "| Aadith Krishna C (Reg. 12414748, Roll 5) | Guide: Dr. Bhupinder Singh"
    )

    # Sidebar controls
    st.sidebar.header("1. DBSCAN & Validation Controls")
    auto_tune = st.sidebar.checkbox("Auto-Tune DBSCAN (eps & min_samples)", value=True)
    eps_val = st.sidebar.slider("Epsilon (eps)", 0.10, 1.50, 0.22, 0.02, disabled=auto_tune)
    ms_val = st.sidebar.slider("Min Samples", 2, 30, 12, 1, disabled=auto_tune)
    pred_win_h = st.sidebar.slider("Prediction Look-Ahead Window (hours)", 12, 72, 48, 6)
    run_clicked = st.sidebar.button("Run DBSCAN Analysis & Update Graphs", type="primary", width="stretch")

    # Top Data Upload Section (always visible on the main page)
    with st.expander("📂 Upload Your Own CSV Data Files (runs live DBSCAN & updates all graphs below)", expanded=True):
        u_col1, u_col2 = st.columns(2)
        with u_col1:
            sensor_file = st.file_uploader(
                "1. Upload Sensor Data CSV (Timestamp, Sensor_ID, Mine_Section, Ground_Movement, Strain)",
                type=["csv"],
                key="sensor_csv_uploader",
            )
            if (DATA_DIR / "sensor_data.csv").exists():
                st.download_button(
                    "Download Sample sensor_data.csv",
                    (DATA_DIR / "sensor_data.csv").read_bytes(),
                    file_name="sample_sensor_data.csv",
                    mime="text/csv",
                )
        with u_col2:
            incident_file = st.file_uploader(
                "2. Upload Subsidence Incidents CSV (optional — Incident_ID, Incident_Date, Mine_Section)",
                type=["csv"],
                key="incident_csv_uploader",
            )
            if (DATA_DIR / "subsidence_incidents.csv").exists():
                st.download_button(
                    "Download Sample subsidence_incidents.csv",
                    (DATA_DIR / "subsidence_incidents.csv").read_bytes(),
                    file_name="sample_subsidence_incidents.csv",
                    mime="text/csv",
                )

    raw_sensors = None
    raw_incidents = None
    using_builtin = sensor_file is None

    if not using_builtin:
        try:
            raw_sensors = pd.read_csv(sensor_file)
            if incident_file is not None:
                raw_incidents = pd.read_csv(incident_file)
            source_label = f"Uploaded File: {sensor_file.name}"
        except Exception as exc:
            st.error(f"Could not read uploaded CSV file: {exc}")
            st.stop()
    else:
        if not (DATA_DIR / "sensor_data.csv").exists():
            st.error("Built-in dataset not found in data/. Please upload a sensor_data.csv file above.")
            st.stop()
        raw_sensors = pd.read_csv(DATA_DIR / "sensor_data.csv")
        if (DATA_DIR / "subsidence_incidents.csv").exists():
            raw_incidents = pd.read_csv(DATA_DIR / "subsidence_incidents.csv")
        source_label = "Built-In Simulated Dataset (data/)"

    # Run live pipeline cleanly on current parameters/files
    try:
        results = _run_live_pipeline(
            raw_sensors=raw_sensors,
            raw_incidents=raw_incidents,
            auto_tune=auto_tune,
            eps=eps_val,
            min_samples=ms_val,
            pred_window_h=float(pred_win_h),
        )
        if run_clicked:
            st.toast("Analysis updated!", icon="✅")
    except ValueError as err:
        st.error(f"Input CSV validation error: {err}")
        st.stop()
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        st.stop()

    cluster_df = results["cluster_df"]
    incidents_df = results["incidents_df"]
    val_df = results["val_df"]
    metrics_df = results["metrics_df"]
    alerts_df = results["alerts_df"]
    tuning_df = results["tuning_df"]
    clust_summary = results["clust_summary"]
    prep_summary = results["prep_summary"]
    cleaned_df = results["cleaned_df"]
    m_map = dict(zip(metrics_df["Metric"], metrics_df["Value"]))

    is_sim = bool(
        ("Is_Simulated" in raw_sensors.columns and raw_sensors["Is_Simulated"].astype(bool).any())
        or using_builtin
    )
    if is_sim:
        st.warning(
            f"**Active Data:** {source_label} — **Simulated prototype data**; cannot replace certified mine monitoring equipment."
        )
    else:
        st.success(
            f"**Active Data:** {source_label} | Cleaned {prep_summary['cleaned_rows']:,} rows "
            f"(removed {prep_summary['duplicates_removed']} duplicates, imputed {prep_summary['missing_values_imputed']} missing values) "
            f"| DBSCAN eps={clust_summary['eps']}, min_samples={clust_summary['min_samples']}"
        )

    # Section filter
    st.sidebar.header("2. Display Filters")
    all_sections = sorted(cluster_df["Mine_Section"].astype(str).unique().tolist())
    sel_sections = st.sidebar.multiselect("Mine Sections", all_sections, default=all_sections)
    if not sel_sections:
        st.info("Select at least one Mine Section in the sidebar to display charts.")
        st.stop()
    filtered_df = cluster_df[cluster_df["Mine_Section"].astype(str).isin(sel_sections)]

    tabs = st.tabs([
        "1. Overview",
        "2. DBSCAN Analysis",
        "3. Sensor Monitoring",
        "4. Pattern Analysis",
        "5. Incident Validation",
        "6. Reports & Downloads",
    ])

    # 1. Overview
    with tabs[0]:
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Total Readings", f"{int(m_map.get('Total Readings', 0)):,}")
        c2.metric("Clusters Found", f"{clust_summary['n_clusters']}")
        c3.metric("Noise Readings (-1)", f"{int(m_map.get('Noise Readings (-1)', 0)):,}")
        c4.metric("Incident Records", f"{int(m_map.get('Historical Incidents', 0))}")
        prec_v = m_map.get("Precision")
        f1_v = m_map.get("F1-Score")
        c5.metric("Precision", f"{float(prec_v) * 100:.1f}%" if pd.notna(prec_v) else "N/A")
        c6.metric("F1-Score", f"{float(f1_v) * 100:.1f}%" if pd.notna(f1_v) else "N/A")

        col_l, col_r = st.columns([1.3, 1])
        with col_l:
            fig_ov = px.scatter(
                filtered_df,
                x="Ground_Movement",
                y="Strain",
                color=filtered_df["Cluster"].astype(str),
                symbol=filtered_df["Cluster_Regime"],
                hover_data=["Timestamp", "Sensor_ID", "Mine_Section"],
                title=f"DBSCAN Cluster Distribution (eps={clust_summary['eps']}, min_samples={clust_summary['min_samples']})",
            )
            st.plotly_chart(fig_ov, width="stretch")
        with col_r:
            st.subheader("Evaluation Summary")
            st.dataframe(metrics_df, width="stretch", hide_index=True)

    # 2. DBSCAN Analysis
    with tabs[1]:
        st.subheader("Cluster Counts & Regimes")
        summary_tbl = (
            filtered_df.groupby(["Cluster", "Cluster_Regime"])
            .agg(
                Readings=("Sensor_ID", "count"),
                Mean_Movement_mm=("Ground_Movement", "mean"),
                Mean_Strain=("Strain", "mean"),
            )
            .reset_index()
        )
        st.dataframe(summary_tbl, width="stretch", hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Parameter Tuning Sweep (eps vs. min_samples)")
            st.dataframe(tuning_df, width="stretch", hide_index=True)
        with col_b:
            st.subheader("Live DBSCAN Cluster Graph")
            cluster_png = _render_cluster_png(filtered_df)
            st.image(cluster_png, caption="Live DBSCAN Clusters vs. Noise (-1)", width="stretch")

    # 3. Sensor Monitoring
    with tabs[2]:
        st.subheader("Ground Movement & Strain Monitoring Over Time")
        mov_sec = filtered_df.groupby(["Timestamp", "Mine_Section"])["Ground_Movement"].mean().reset_index()
        fig_m = px.line(mov_sec, x="Timestamp", y="Ground_Movement", color="Mine_Section", title="Mean Ground Movement (mm)")
        st.plotly_chart(fig_m, width="stretch")

        str_sec = filtered_df.groupby(["Timestamp", "Mine_Section"])["Strain"].mean().reset_index()
        fig_s = px.line(str_sec, x="Timestamp", y="Strain", color="Mine_Section", title="Mean Rock Strain")
        st.plotly_chart(fig_s, width="stretch")

    # 4. Pattern Analysis
    with tabs[3]:
        st.subheader("Detected Elevated Pattern Alerts (Causal Rule)")
        st.write(
            "Alerts are triggered using **only** past/current readings in a causal 6-hour window with >=3 elevated "
            "clustered readings in the same section — never using future incident records."
        )
        st.dataframe(alerts_df[alerts_df["Mine_Section"].astype(str).isin(sel_sections)], width="stretch", hide_index=True)

        st.subheader("Isolated Noise Points (-1) Sample")
        noise_sample = filtered_df[filtered_df["Cluster"] == -1][
            ["Timestamp", "Sensor_ID", "Mine_Section", "Ground_Movement", "Strain"]
        ].head(100)
        st.dataframe(noise_sample, width="stretch", hide_index=True)

    # 5. Incident Validation
    with tabs[4]:
        st.subheader("Historical Subsidence Incident Comparison")
        fig_val = go.Figure()
        for sec in sel_sections:
            s_df = filtered_df[filtered_df["Mine_Section"].astype(str) == sec].groupby("Timestamp")["Ground_Movement"].mean().reset_index()
            fig_val.add_trace(go.Scatter(x=s_df["Timestamp"], y=s_df["Ground_Movement"], mode="lines", name=f"Section {sec}"))

        if not incidents_df.empty and "Incident_Date" in incidents_df.columns:
            inc_plot = incidents_df.copy()
            inc_plot["Incident_Date"] = pd.to_datetime(inc_plot["Incident_Date"], errors="coerce")
            for _, inc in inc_plot[inc_plot["Mine_Section"].astype(str).isin(sel_sections)].dropna(subset=["Incident_Date"]).iterrows():
                fig_val.add_vline(x=inc["Incident_Date"], line_color="red", line_width=1.5)

        for _, al in alerts_df[alerts_df["Mine_Section"].astype(str).isin(sel_sections)].iterrows():
            fig_val.add_vline(x=al["Alert_Start"], line_color="orange", line_dash="dash", line_width=1.3)

        fig_val.update_layout(
            title="Section Movement with Causal Alerts (Orange Dashed) & Recorded Incidents (Red Solid)",
            xaxis_title="Timestamp",
            yaxis_title="Ground Movement (mm)",
        )
        st.plotly_chart(fig_val, width="stretch")

        if incidents_df.empty:
            st.info("No incident log uploaded — showing detected pattern alerts only. Upload `subsidence_incidents.csv` to compute Precision, Recall, and F1.")
        else:
            st.dataframe(val_df, width="stretch", hide_index=True)

    # 6. Reports & Downloads
    with tabs[5]:
        st.subheader("Download Results from Current Analysis")
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button(
            "Cleaned Sensor Data (CSV)",
            cleaned_df.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_sensor_data.csv",
            mime="text/csv",
        )
        d2.download_button(
            "Cluster Results (CSV)",
            cluster_df.to_csv(index=False).encode("utf-8"),
            file_name="cluster_results.csv",
            mime="text/csv",
        )
        d3.download_button(
            "Validation Results (CSV)",
            val_df.to_csv(index=False).encode("utf-8"),
            file_name="validation_results.csv",
            mime="text/csv",
        )
        d4.download_button(
            "Evaluation Metrics (CSV)",
            metrics_df.to_csv(index=False).encode("utf-8"),
            file_name="evaluation_metrics.csv",
            mime="text/csv",
        )

        st.subheader("Download Live Cluster Graph (PNG)")
        st.download_button(
            "Download Cluster Plot (PNG)",
            _render_cluster_png(filtered_df),
            file_name="cluster_plot.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()
