"""Step 3: Data preprocessing (cleaning, deduplication, timestamp parsing, scaling)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_SENSOR_COLUMNS = {
    "Timestamp",
    "Sensor_ID",
    "Mine_Section",
    "Ground_Movement",
    "Strain",
}


def preprocess_dataframe(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Clean, deduplicate, and scale an in-memory sensor DataFrame."""
    missing_cols = REQUIRED_SENSOR_COLUMNS - set(raw_df.columns)
    if missing_cols:
        raise ValueError(f"Sensor CSV missing required columns: {sorted(missing_cols)}")

    df = raw_df.copy()
    raw_rows = len(df)

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp", "Sensor_ID", "Mine_Section"]).copy()
    df["Sensor_ID"] = df["Sensor_ID"].astype(str)
    df["Mine_Section"] = df["Mine_Section"].astype(str)

    before_dedup = len(df)
    df = df.sort_values(["Mine_Section", "Sensor_ID", "Timestamp"]).drop_duplicates(
        subset=["Timestamp", "Sensor_ID"], keep="first"
    )
    duplicates_removed = before_dedup - len(df)

    df["Ground_Movement"] = pd.to_numeric(df["Ground_Movement"], errors="coerce")
    df["Strain"] = pd.to_numeric(df["Strain"], errors="coerce")
    df.loc[df["Ground_Movement"] < 0, "Ground_Movement"] = np.nan
    df.loc[df["Strain"] < 0, "Strain"] = np.nan
    missing_before = int(df[["Ground_Movement", "Strain"]].isna().sum().sum())

    for col in ["Ground_Movement", "Strain"]:
        df[col] = df.groupby("Sensor_ID", group_keys=False)[col].transform(
            lambda s: s.interpolate(method="linear", limit_direction="both")
        )
        df[col] = df.groupby("Sensor_ID", group_keys=False)[col].transform(
            lambda s: s.fillna(s.median())
        )
        # Global fallback if an entire sensor column was NaN
        df[col] = df[col].fillna(df[col].median())

    df["Movement_Rate"] = df.groupby("Sensor_ID", group_keys=False)["Ground_Movement"].diff().fillna(0.0)
    df["Strain_Rate"] = df.groupby("Sensor_ID", group_keys=False)["Strain"].diff().fillna(0.0)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[["Ground_Movement", "Strain"]])
    df["Movement_Scaled"] = np.round(scaled[:, 0], 6)
    df["Strain_Scaled"] = np.round(scaled[:, 1], 6)

    df = df.sort_values(["Timestamp", "Mine_Section", "Sensor_ID"]).reset_index(drop=True)
    summary = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "missing_values_imputed": missing_before,
        "n_sensors": int(df["Sensor_ID"].nunique()),
        "n_sections": int(df["Mine_Section"].nunique()),
    }
    return df, summary


def run_preprocessing(
    input_path: Path | None = None,
    output_path: Path | None = None,
) -> Dict:
    """Read sensor_data.csv, run preprocessing, and save cleaned_sensor_data.csv."""
    in_csv = input_path or (ROOT / "data" / "sensor_data.csv")
    out_csv = output_path or (ROOT / "outputs" / "cleaned_sensor_data.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(in_csv)
    cleaned_df, summary = preprocess_dataframe(raw_df)
    cleaned_df.to_csv(out_csv, index=False)

    print(f"Preprocessing completed! Saved {len(cleaned_df)} cleaned rows -> {out_csv}")
    return summary


if __name__ == "__main__":
    run_preprocessing()
