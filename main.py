"""Step 8: Main execution file coordinating the Coal Mine Subsidence ML pipeline."""

from __future__ import annotations

import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    print("==================================")
    print("COAL MINE SUBSIDENCE PROJECT")
    print("==================================")

    gen_mod = importlib.import_module("src.00_generate_data")
    prep_mod = importlib.import_module("src.01_preprocessing")
    clust_mod = importlib.import_module("src.02_clustering")
    val_mod = importlib.import_module("src.03_validation")
    vis_mod = importlib.import_module("src.04_visualization")

    print("1. Loading datasets...")
    sensors_csv = ROOT / "data" / "sensor_data.csv"
    incidents_csv = ROOT / "data" / "subsidence_incidents.csv"
    if not sensors_csv.exists() or not incidents_csv.exists():
        gen_mod.main()

    print("2. Preprocessing sensor readings...")
    prep_summary = prep_mod.run_preprocessing()

    print("3. Applying DBSCAN...")
    clust_summary = clust_mod.run_clustering()

    print("4. Detecting clusters and noise...")
    print(
        f"   Clusters found: {clust_summary['n_clusters']} | "
        f"Elevated clusters: {clust_summary['elevated_clusters']} | "
        f"Clustered: {clust_summary['n_clustered']} | Noise (-1): {clust_summary['n_noise']}"
    )

    print("5. Validating historical incidents...")
    val_summary = val_mod.run_validation()

    print("6. Generating visualizations...")
    vis_mod.run_visualization()

    print("ML PIPELINE COMPLETED!")
    print(
        f"Summary -> Precision={val_summary['precision']:.3f}, "
        f"Recall={val_summary['recall']:.3f}, F1={val_summary['f1']:.3f}, "
        f"Mean Lead={val_summary['mean_lead_hours']:.2f} h"
    )
    print("Starting dashboard separately:")
    print("streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
