"""Step 5: Generate the four required matplotlib visualizations and static HTML report."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "figure.dpi": 200,
    }
)


def _plot_clusters(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    noise = df[df["Cluster"] == -1]
    clustered = df[df["Cluster"] != -1]

    if not noise.empty:
        ax.scatter(
            noise["Ground_Movement"],
            noise["Strain"],
            c="#94A3B8",
            marker="x",
            s=30,
            alpha=0.7,
            label=f"Noise (-1) [n={len(noise)}]",
        )

    cmap = plt.get_cmap("tab10")
    for idx, cid in enumerate(sorted(clustered["Cluster"].unique())):
        sub = clustered[clustered["Cluster"] == cid]
        regime = str(sub["Cluster_Regime"].iloc[0])
        ax.scatter(
            sub["Ground_Movement"],
            sub["Strain"],
            color=cmap(idx % 10),
            s=18,
            alpha=0.72,
            label=f"Cluster {cid} ({regime}, n={len(sub)})",
        )

    ax.set_title("DBSCAN Clustering: Ground Movement vs. Rock Strain (Simulated Data)")
    ax.set_xlabel("Ground Movement (mm)")
    ax.set_ylabel("Strain")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_movement_time(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.5))
    sec_avg = df.groupby(["Timestamp", "Mine_Section"])["Ground_Movement"].mean().reset_index()
    for sec, grp in sec_avg.groupby("Mine_Section"):
        ax.plot(grp["Timestamp"], grp["Ground_Movement"], lw=1.3, label=f"Section {sec}")
    ax.set_title("Ground Movement Over Time Across Underground Sections (Simulated Data)")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Mean Ground Movement (mm)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_strain_time(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.5))
    sec_avg = df.groupby(["Timestamp", "Mine_Section"])["Strain"].mean().reset_index()
    for sec, grp in sec_avg.groupby("Mine_Section"):
        ax.plot(grp["Timestamp"], grp["Strain"], lw=1.3, label=f"Section {sec}")
    ax.set_title("Rock Strain Over Time Across Underground Sections (Simulated Data)")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Mean Strain")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_incident_comparison(
    df: pd.DataFrame, alerts_df: pd.DataFrame, incidents_df: pd.DataFrame, out_path: Path
) -> None:
    sections = sorted(df["Mine_Section"].unique())
    fig, axes = plt.subplots(len(sections), 1, figsize=(10.5, 7.6), sharex=True)
    if len(sections) == 1:
        axes = [axes]

    for ax, sec in zip(axes, sections):
        sec_df = df[df["Mine_Section"] == sec].groupby("Timestamp")["Ground_Movement"].mean()
        ax.plot(sec_df.index, sec_df.values, color="#1E3A5F", lw=1.2, label="Mean Movement (mm)")

        sec_al = alerts_df[alerts_df["Mine_Section"] == sec]
        for idx, (_, al) in enumerate(sec_al.iterrows()):
            ax.axvline(al["Alert_Start"], color="#EA580C", linestyle="--", lw=1.5, label="Alert Start" if idx == 0 else "")

        sec_inc = incidents_df[incidents_df["Mine_Section"] == sec]
        for idx, (_, inc) in enumerate(sec_inc.iterrows()):
            ax.axvline(inc["Incident_Date"], color="#DC2626", linestyle="-", lw=2.0, label="Incident Recorded" if idx == 0 else "")

        ax.set_ylabel(f"Sec {sec} (mm)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.8, ncol=3)

    axes[0].set_title("Detected Elevated-Pattern Alerts vs. Historical Subsidence Incidents (Simulated Data)")
    axes[-1].set_xlabel("Timestamp")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_static_html(
    cluster_df: pd.DataFrame,
    val_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    out_html: Path,
) -> None:
    """Build a standalone zero-server HTML web dashboard in dashboard/static_report.html."""
    m_map = dict(zip(metrics_df["Metric"], metrics_df["Value"]))
    val_rows = val_df.to_html(index=False, classes="data-table")
    met_rows = metrics_df.to_html(index=False, classes="data-table")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Coal Mine Monitoring System — DBSCAN Final Results</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 24px; }}
  .banner {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px; margin-bottom: 18px; }}
  .pill {{ display: inline-block; background: rgba(249,115,22,0.18); color: #fdba74; border: 1px solid #f97316; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
  .kpi span {{ display: block; font-size: 12px; color: #94a3b8; text-transform: uppercase; }}
  .kpi strong {{ font-size: 24px; color: #fff; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 16px; margin-bottom: 18px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }}
  .card img {{ width: 100%; border-radius: 8px; background: white; }}
  .data-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  .data-table th, .data-table td {{ padding: 8px 10px; border-bottom: 1px solid #334155; text-align: left; }}
  .data-table th {{ color: #94a3b8; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="banner">
    <span class="pill">SIMULATED ACADEMIC PROTOTYPE — NOT FOR LIVE MINE SAFETY</span>
    <h1>Coal Mine Monitoring System: DBSCAN Subsidence Pattern Analysis</h1>
    <p style="color:#94a3b8;margin:0;">Aadith Krishna C (Reg. 12414748, Roll 5) &bull; Guide: Dr. Bhupinder Singh &bull; LPU</p>
  </div>
  <div class="kpis">
    <div class="kpi"><span>Total Readings</span><strong>{int(m_map.get('Total Readings', 0)):,}</strong></div>
    <div class="kpi"><span>Clustered Readings</span><strong>{int(m_map.get('Clustered Readings', 0)):,}</strong></div>
    <div class="kpi"><span>Noise Readings (-1)</span><strong>{int(m_map.get('Noise Readings (-1)', 0)):,}</strong></div>
    <div class="kpi"><span>Precision</span><strong>{float(m_map.get('Precision', 0))*100:.1f}%</strong></div>
    <div class="kpi"><span>Recall</span><strong>{float(m_map.get('Recall', 0))*100:.1f}%</strong></div>
    <div class="kpi"><span>F1-Score</span><strong>{float(m_map.get('F1-Score', 0))*100:.1f}%</strong></div>
  </div>
  <div class="grid">
    <div class="card"><h3>DBSCAN Clusters vs. Noise</h3><img src="../graphs/cluster_plot.png" /></div>
    <div class="card"><h3>Incident Validation Timeline</h3><img src="../graphs/incident_comparison.png" /></div>
    <div class="card"><h3>Ground Movement Trend</h3><img src="../graphs/movement_plot.png" /></div>
    <div class="card"><h3>Rock Strain Trend</h3><img src="../graphs/strain_plot.png" /></div>
  </div>
  <div class="grid">
    <div class="card"><h3>Evaluation Metrics</h3>{met_rows}</div>
    <div class="card"><h3>Historical Incident Validation</h3>{val_rows}</div>
  </div>
</div>
</body>
</html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def run_visualization() -> Dict:
    """Create all four required PNG graphs and the static HTML fallback page."""
    graphs_dir = ROOT / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    cluster_df = pd.read_csv(ROOT / "outputs" / "cluster_results.csv", parse_dates=["Timestamp"])
    incidents_df = pd.read_csv(ROOT / "data" / "subsidence_incidents.csv", parse_dates=["Incident_Date"])
    alerts_df = pd.read_csv(ROOT / "outputs" / "alerts_detected.csv", parse_dates=["Alert_Start", "Alert_End"])
    val_df = pd.read_csv(ROOT / "outputs" / "validation_results.csv")
    metrics_df = pd.read_csv(ROOT / "outputs" / "evaluation_metrics.csv")

    p1 = graphs_dir / "cluster_plot.png"
    p2 = graphs_dir / "movement_plot.png"
    p3 = graphs_dir / "strain_plot.png"
    p4 = graphs_dir / "incident_comparison.png"

    _plot_clusters(cluster_df, p1)
    _plot_movement_time(cluster_df, p2)
    _plot_strain_time(cluster_df, p3)
    _plot_incident_comparison(cluster_df, alerts_df, incidents_df, p4)

    generate_static_html(cluster_df, val_df, metrics_df, ROOT / "dashboard" / "static_report.html")
    print(f"Generated 4 graphs in {graphs_dir} and dashboard/static_report.html")
    return {"graphs": [str(p1), str(p2), str(p3), str(p4)]}


if __name__ == "__main__":
    run_visualization()
