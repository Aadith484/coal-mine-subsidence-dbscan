"""Step 6: Causal alert rule and historical subsidence incident validation.

Important: Alerts are generated strictly from causal sensor-pattern rules
(using readings up to timestamp t) without using incident dates (no data leakage).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_INCIDENT_COLUMNS = {"Incident_ID", "Incident_Date", "Mine_Section"}


def generate_causal_alerts(
    cluster_df: pd.DataFrame,
    lookback_hours: int = 6,
    min_section_elevated_readings: int = 3,
    cooldown_hours: int = 24,
) -> pd.DataFrame:
    """Define discrete alerts using only past/current elevated clustered readings."""
    df = cluster_df.sort_values(["Mine_Section", "Timestamp"]).copy()
    elev = df[df["Cluster_Regime"] == "Elevated Pattern"].copy()
    cols = [
        "Alert_ID",
        "Mine_Section",
        "Alert_Start",
        "Alert_End",
        "Active_Sensors",
        "Peak_Movement",
        "Peak_Strain",
    ]
    if elev.empty:
        return pd.DataFrame([], columns=cols)

    alerts: List[Dict] = []
    alert_idx = 1

    for sec, grp in elev.groupby("Mine_Section"):
        grp = grp.sort_values("Timestamp").reset_index(drop=True)
        times = grp["Timestamp"].to_numpy()
        last_alert_time = None
        i = 0
        min_sensors_req = min(2, max(1, int(df[df["Mine_Section"] == sec]["Sensor_ID"].nunique())))
        while i < len(grp):
            t_cur = pd.Timestamp(times[i])
            t_win_start = t_cur - pd.Timedelta(hours=lookback_hours)
            win = grp[(grp["Timestamp"] >= t_win_start) & (grp["Timestamp"] <= t_cur)]
            if len(win) >= min_section_elevated_readings and win["Sensor_ID"].nunique() >= min_sensors_req:
                if last_alert_time is None or (t_cur - last_alert_time).total_seconds() / 3600.0 >= cooldown_hours:
                    ep_end = t_cur
                    j = i + 1
                    while j < len(grp) and (pd.Timestamp(times[j]) - ep_end).total_seconds() / 3600.0 <= 6.0:
                        ep_end = pd.Timestamp(times[j])
                        j += 1
                    ep_slice = grp[(grp["Timestamp"] >= t_cur) & (grp["Timestamp"] <= ep_end)]
                    alerts.append(
                        {
                            "Alert_ID": f"A{alert_idx:03d}",
                            "Mine_Section": sec,
                            "Alert_Start": t_cur,
                            "Alert_End": ep_end,
                            "Active_Sensors": int(ep_slice["Sensor_ID"].nunique()),
                            "Peak_Movement": round(float(ep_slice["Ground_Movement"].max()), 3),
                            "Peak_Strain": round(float(ep_slice["Strain"].max()), 5),
                        }
                    )
                    alert_idx += 1
                    last_alert_time = t_cur
                    i = j
                    continue
            i += 1

    return pd.DataFrame(alerts, columns=cols)


def validate_dataframe(
    cluster_df: pd.DataFrame,
    incidents_df: pd.DataFrame | None = None,
    prediction_window_hours: float = 48.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Validate causal alerts against optional historical incidents in memory."""
    alerts_df = generate_causal_alerts(cluster_df)
    n_total = len(cluster_df)
    n_clustered = int((cluster_df["Cluster"] != -1).sum())
    n_noise = int((cluster_df["Cluster"] == -1).sum())

    if incidents_df is None or incidents_df.empty:
        metrics_df = pd.DataFrame(
            [
                {"Metric": "Total Readings", "Value": n_total},
                {"Metric": "Clustered Readings", "Value": n_clustered},
                {"Metric": "Noise Readings (-1)", "Value": n_noise},
                {"Metric": "Detected Pattern Alerts", "Value": len(alerts_df)},
                {"Metric": "Historical Incidents", "Value": 0},
                {"Metric": "Precision", "Value": None},
                {"Metric": "Recall", "Value": None},
                {"Metric": "F1-Score", "Value": None},
            ]
        )
        val_df = pd.DataFrame(
            columns=["Incident_ID", "Mine_Section", "Incident_Date", "Severity", "Matched_Alert_ID", "Alert_Start", "Lead_Time_Hours", "Status"]
        )
        return alerts_df, val_df, metrics_df, {
            "tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None, "f1": None,
            "mean_lead_hours": 0.0, "n_clustered": n_clustered, "n_noise": n_noise,
        }

    missing_cols = REQUIRED_INCIDENT_COLUMNS - set(incidents_df.columns)
    if missing_cols:
        raise ValueError(f"Incidents CSV missing required columns: {sorted(missing_cols)}")

    inc_df = incidents_df.copy()
    inc_df["Incident_Date"] = pd.to_datetime(inc_df["Incident_Date"], errors="coerce")
    inc_df["Mine_Section"] = inc_df["Mine_Section"].astype(str)
    if "Severity" not in inc_df.columns:
        inc_df["Severity"] = "Unknown"
    inc_df = inc_df.dropna(subset=["Incident_Date"]).sort_values("Incident_Date").reset_index(drop=True)

    matched_alerts = set()
    records: List[Dict] = []

    for _, inc in inc_df.iterrows():
        sec = inc["Mine_Section"]
        inc_dt = pd.Timestamp(inc["Incident_Date"])
        candidates = alerts_df[
            (alerts_df["Mine_Section"] == sec)
            & (~alerts_df["Alert_ID"].isin(matched_alerts))
            & (alerts_df["Alert_Start"] < inc_dt)
            & ((inc_dt - alerts_df["Alert_Start"]).dt.total_seconds() / 3600.0 <= prediction_window_hours)
        ]
        if not candidates.empty:
            best = candidates.iloc[0]
            matched_alerts.add(best["Alert_ID"])
            lead_h = round((inc_dt - pd.Timestamp(best["Alert_Start"])).total_seconds() / 3600.0, 2)
            records.append(
                {
                    "Incident_ID": inc["Incident_ID"],
                    "Mine_Section": sec,
                    "Incident_Date": inc_dt,
                    "Severity": inc["Severity"],
                    "Matched_Alert_ID": best["Alert_ID"],
                    "Alert_Start": best["Alert_Start"],
                    "Lead_Time_Hours": lead_h,
                    "Status": "TP (Preceded by Alert)",
                }
            )
        else:
            records.append(
                {
                    "Incident_ID": inc["Incident_ID"],
                    "Mine_Section": sec,
                    "Incident_Date": inc_dt,
                    "Severity": inc["Severity"],
                    "Matched_Alert_ID": "--",
                    "Alert_Start": pd.NaT,
                    "Lead_Time_Hours": np.nan,
                    "Status": "FN (Missed Incident)",
                }
            )

    for _, al in alerts_df.iterrows():
        if al["Alert_ID"] not in matched_alerts:
            records.append(
                {
                    "Incident_ID": "--",
                    "Mine_Section": al["Mine_Section"],
                    "Incident_Date": pd.NaT,
                    "Severity": "--",
                    "Matched_Alert_ID": al["Alert_ID"],
                    "Alert_Start": al["Alert_Start"],
                    "Lead_Time_Hours": np.nan,
                    "Status": "FP (Unmatched Alert)",
                }
            )

    val_df = pd.DataFrame(records)
    tp = int((val_df["Status"] == "TP (Preceded by Alert)").sum())
    fn = int((val_df["Status"] == "FN (Missed Incident)").sum())
    fp = int((val_df["Status"] == "FP (Unmatched Alert)").sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    lead_vals = val_df.loc[val_df["Status"] == "TP (Preceded by Alert)", "Lead_Time_Hours"].dropna()
    mean_lead = float(lead_vals.mean()) if not lead_vals.empty else 0.0

    metrics_df = pd.DataFrame(
        [
            {"Metric": "Total Readings", "Value": n_total},
            {"Metric": "Clustered Readings", "Value": n_clustered},
            {"Metric": "Noise Readings (-1)", "Value": n_noise},
            {"Metric": "Historical Incidents", "Value": len(inc_df)},
            {"Metric": "True Positives (TP)", "Value": tp},
            {"Metric": "False Positives (FP)", "Value": fp},
            {"Metric": "False Negatives (FN)", "Value": fn},
            {"Metric": "Precision", "Value": round(precision, 4)},
            {"Metric": "Recall", "Value": round(recall, 4)},
            {"Metric": "F1-Score", "Value": round(f1, 4)},
            {"Metric": "Mean Lead Time (Hours)", "Value": round(mean_lead, 2)},
        ]
    )
    summary = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_lead_hours": round(mean_lead, 2),
        "n_clustered": n_clustered,
        "n_noise": n_noise,
    }
    return alerts_df, val_df, metrics_df, summary


def run_validation(
    cluster_path: Path | None = None,
    incidents_path: Path | None = None,
    validation_out: Path | None = None,
    metrics_out: Path | None = None,
    prediction_window_hours: float = 48.0,
) -> Dict:
    """Read CSVs, validate causal alerts against incidents, and save CSV results."""
    c_csv = cluster_path or (ROOT / "outputs" / "cluster_results.csv")
    i_csv = incidents_path or (ROOT / "data" / "subsidence_incidents.csv")
    v_csv = validation_out or (ROOT / "outputs" / "validation_results.csv")
    m_csv = metrics_out or (ROOT / "outputs" / "evaluation_metrics.csv")

    cluster_df = pd.read_csv(c_csv, parse_dates=["Timestamp"])
    incidents_df = pd.read_csv(i_csv, parse_dates=["Incident_Date"])
    alerts_df, val_df, metrics_df, summary = validate_dataframe(
        cluster_df, incidents_df, prediction_window_hours=prediction_window_hours
    )

    alerts_df.to_csv(v_csv.parent / "alerts_detected.csv", index=False)
    val_df.to_csv(v_csv, index=False)
    metrics_df.to_csv(m_csv, index=False)

    print(
        f"Validation completed: TP={summary['tp']}, FP={summary['fp']}, FN={summary['fn']} | "
        f"Precision={summary['precision']:.3f}, Recall={summary['recall']:.3f}, F1={summary['f1']:.3f}"
    )
    return summary


if __name__ == "__main__":
    run_validation()
