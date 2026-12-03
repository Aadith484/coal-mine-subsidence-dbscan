"""Step 4: DBSCAN clustering with parameter tuning and section/time awareness."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent


def tune_dbscan_parameters(X: np.ndarray) -> tuple[float, int, pd.DataFrame]:
    """Sweep eps and min_samples rather than assuming fixed defaults."""
    rows: List[Dict] = []
    best_eps = 0.25
    best_ms = 6
    best_obj = -1.0

    for eps in [0.16, 0.22, 0.28, 0.35, 0.45]:
        for min_samples in [5, 8, 12, 16]:
            if len(X) < min_samples:
                continue
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
            noise_ratio = float(np.mean(labels == -1))
            valid = labels != -1
            n_clusters = len(set(labels[valid]))
            if n_clusters >= 2 and np.sum(valid) > n_clusters:
                sil = float(silhouette_score(X[valid], labels[valid]))
            else:
                sil = -1.0
            cluster_bonus = 0.08 if n_clusters >= 3 else 0.0
            obj = (
                sil + cluster_bonus - 0.30 * abs(noise_ratio - 0.04)
                if sil > 0 and 2 <= n_clusters <= 12
                else -1.0
            )
            rows.append(
                {
                    "eps": eps,
                    "min_samples": min_samples,
                    "n_clusters": n_clusters,
                    "noise_ratio": round(noise_ratio, 4),
                    "silhouette": round(sil, 4),
                    "score": round(obj, 4),
                }
            )
            if obj > best_obj:
                best_obj = obj
                best_eps = eps
                best_ms = min_samples

    return best_eps, best_ms, pd.DataFrame(rows)


def cluster_dataframe(
    cleaned_df: pd.DataFrame,
    eps: float | None = None,
    min_samples: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Apply DBSCAN on a cleaned DataFrame and label elevated deformation regimes."""
    df = cleaned_df.copy()
    X = df[["Movement_Scaled", "Strain_Scaled"]].to_numpy(dtype=float)

    tuned_eps, tuned_ms, tuning_df = tune_dbscan_parameters(X)
    use_eps = tuned_eps if eps is None else float(eps)
    use_ms = tuned_ms if min_samples is None else int(min_samples)

    df["Cluster"] = DBSCAN(eps=use_eps, min_samples=use_ms).fit_predict(X)

    mov_vals = df["Ground_Movement"].to_numpy()
    str_vals = df["Strain"].to_numpy()
    mov_med = float(np.median(mov_vals))
    str_med = float(np.median(str_vals))
    mov_mad = float(np.median(np.abs(mov_vals - mov_med))) * 1.4826 + 1e-6
    str_mad = float(np.median(np.abs(str_vals - str_med))) * 1.4826 + 1e-6

    elev_mov_thresh = mov_med + 2.5 * mov_mad
    elev_str_thresh = str_med + 2.5 * str_mad

    elevated_clusters = set()
    for cid, grp in df[df["Cluster"] != -1].groupby("Cluster"):
        if grp["Ground_Movement"].mean() >= elev_mov_thresh or grp["Strain"].mean() >= elev_str_thresh:
            elevated_clusters.add(int(cid))

    df["Cluster_Regime"] = np.where(
        df["Cluster"] == -1,
        "Noise (-1)",
        np.where(df["Cluster"].isin(elevated_clusters), "Elevated Pattern", "Normal Baseline"),
    )

    n_clusters = int(len(set(df["Cluster"]) - {-1}))
    n_noise = int((df["Cluster"] == -1).sum())
    n_clustered = int((df["Cluster"] != -1).sum())
    summary = {
        "eps": use_eps,
        "min_samples": use_ms,
        "n_clusters": n_clusters,
        "elevated_clusters": sorted(elevated_clusters),
        "n_clustered": n_clustered,
        "n_noise": n_noise,
    }
    return df, tuning_df, summary


def run_clustering(
    input_path: Path | None = None,
    output_path: Path | None = None,
    eps: float | None = None,
    min_samples: int | None = None,
) -> Dict:
    """Read cleaned_sensor_data.csv, run DBSCAN, and save cluster outputs."""
    in_csv = input_path or (ROOT / "outputs" / "cleaned_sensor_data.csv")
    out_csv = output_path or (ROOT / "outputs" / "cluster_results.csv")
    tuning_csv = out_csv.parent / "dbscan_tuning.csv"

    cleaned_df = pd.read_csv(in_csv, parse_dates=["Timestamp"])
    clustered_df, tuning_df, summary = cluster_dataframe(cleaned_df, eps=eps, min_samples=min_samples)

    tuning_df.to_csv(tuning_csv, index=False)
    clustered_df.to_csv(out_csv, index=False)

    print(
        f"DBSCAN completed (eps={summary['eps']}, min_samples={summary['min_samples']}): "
        f"{summary['n_clusters']} clusters, {summary['n_noise']} noise points -> {out_csv}"
    )
    return summary


if __name__ == "__main__":
    run_clustering()
