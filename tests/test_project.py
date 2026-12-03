"""Verification tests for Coal_Mine_Subsidence_Project."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_outputs_and_graphs_exist():
    for fname in [
        "cleaned_sensor_data.csv",
        "cluster_results.csv",
        "validation_results.csv",
        "evaluation_metrics.csv",
        "dbscan_tuning.csv",
        "alerts_detected.csv",
    ]:
        p = ROOT / "outputs" / fname
        assert p.exists(), f"Missing {p}"
        assert len(pd.read_csv(p)) > 0

    for gname in [
        "cluster_plot.png",
        "movement_plot.png",
        "strain_plot.png",
        "incident_comparison.png",
    ]:
        assert (ROOT / "graphs" / gname).exists()

    assert (ROOT / "dashboard" / "static_report.html").exists()


def test_no_missing_after_preprocessing():
    df = pd.read_csv(ROOT / "outputs" / "cleaned_sensor_data.csv")
    assert df[["Ground_Movement", "Strain", "Movement_Scaled", "Strain_Scaled"]].isna().sum().sum() == 0
    assert (df["Ground_Movement"] >= 0).all()
    assert (df["Strain"] >= 0).all()


def test_dbscan_identifies_clusters_and_noise():
    df = pd.read_csv(ROOT / "outputs" / "cluster_results.csv")
    assert "Cluster" in df.columns
    assert (df["Cluster"] != -1).sum() > 0
    assert (df["Cluster"] == -1).sum() > 0


def test_validation_metrics_bounds():
    m_df = pd.read_csv(ROOT / "outputs" / "evaluation_metrics.csv")
    m = dict(zip(m_df["Metric"], m_df["Value"]))
    assert 0.0 <= float(m["Precision"]) <= 1.0
    assert 0.0 <= float(m["Recall"]) <= 1.0
    assert 0.0 <= float(m["F1-Score"]) <= 1.0


def test_uploaded_in_memory_pipeline_with_and_without_incidents():
    prep_mod = importlib.import_module("src.01_preprocessing")
    clust_mod = importlib.import_module("src.02_clustering")
    val_mod = importlib.import_module("src.03_validation")

    ts = pd.date_range("2026-02-01 00:00:00", periods=60, freq="1h")
    rows = []
    for sid in ["S1", "S2"]:
        for idx, t in enumerate(ts):
            elev = 40 <= idx < 52
            rows.append(
                {
                    "Timestamp": t,
                    "Sensor_ID": sid,
                    "Mine_Section": "A",
                    "Ground_Movement": (8.5 if elev else 2.2) + (idx % 3) * 0.1,
                    "Strain": (0.015 if elev else 0.003) + (idx % 2) * 0.0002,
                }
            )
    # Add 1 isolated spike
    rows[10]["Ground_Movement"] = 25.0
    rows[10]["Strain"] = 0.05

    raw_df = pd.DataFrame(rows)
    cleaned, summary = prep_mod.preprocess_dataframe(raw_df)
    assert summary["cleaned_rows"] == 120

    clustered, _, c_sum = clust_mod.cluster_dataframe(cleaned, eps=0.35, min_samples=5)
    assert c_sum["n_clusters"] >= 2
    assert c_sum["n_noise"] >= 1

    # Without incidents CSV
    alerts, val_df, m_df, _ = val_mod.validate_dataframe(clustered, None)
    assert len(alerts) >= 1
    assert val_df.empty

    # With incidents CSV
    inc_df = pd.DataFrame(
        [{"Incident_ID": "I99", "Incident_Date": ts[52], "Mine_Section": "A", "Severity": "High"}]
    )
    _, val_df2, _, v_sum = val_mod.validate_dataframe(clustered, inc_df)
    assert v_sum["tp"] == 1
    assert not val_df2.empty

