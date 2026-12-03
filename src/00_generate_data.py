"""Generate clearly labelled SIMULATED sensor and historical incident CSV datasets.

Note: These files are synthetic academic prototype datasets and do not represent
real-world underground coal mine safety measurements.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def generate_datasets(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    sections = ["A", "B", "C", "D"]
    sensors_per_section = 3
    n_steps = 480  # 20 days at 1-hour intervals -> 5,760 raw readings
    timestamps = pd.date_range("2026-01-01 00:00:00", periods=n_steps, freq="1h")

    # Define 12 historical subsidence incidents across Sections A-D
    incident_specs: List[Dict] = [
        {"Incident_ID": "I001", "step": 68,  "Mine_Section": "A", "Incident_Type": "Roof Convergence",     "Severity": "Medium", "has_precursor": True,  "lead_h": 26},
        {"Incident_ID": "I002", "step": 105, "Mine_Section": "B", "Incident_Type": "Localized Subsidence", "Severity": "High",   "has_precursor": True,  "lead_h": 34},
        {"Incident_ID": "I003", "step": 148, "Mine_Section": "C", "Incident_Type": "Strata Separation",    "Severity": "Low",    "has_precursor": True,  "lead_h": 18},
        {"Incident_ID": "I004", "step": 186, "Mine_Section": "D", "Incident_Type": "Localized Subsidence", "Severity": "High",   "has_precursor": True,  "lead_h": 30},
        {"Incident_ID": "I005", "step": 222, "Mine_Section": "A", "Incident_Type": "Floor Heave",          "Severity": "Medium", "has_precursor": True,  "lead_h": 22},
        {"Incident_ID": "I006", "step": 260, "Mine_Section": "B", "Incident_Type": "Roof Convergence",     "Severity": "High",   "has_precursor": True,  "lead_h": 32},
        {"Incident_ID": "I007", "step": 298, "Mine_Section": "C", "Incident_Type": "Localized Subsidence", "Severity": "Medium", "has_precursor": False, "lead_h": 0},
        {"Incident_ID": "I008", "step": 334, "Mine_Section": "D", "Incident_Type": "Strata Separation",    "Severity": "Medium", "has_precursor": True,  "lead_h": 24},
        {"Incident_ID": "I009", "step": 370, "Mine_Section": "A", "Incident_Type": "Localized Subsidence", "Severity": "High",   "has_precursor": True,  "lead_h": 28},
        {"Incident_ID": "I010", "step": 405, "Mine_Section": "B", "Incident_Type": "Roof Convergence",     "Severity": "Low",    "has_precursor": False, "lead_h": 0},
        {"Incident_ID": "I011", "step": 436, "Mine_Section": "C", "Incident_Type": "Localized Subsidence", "Severity": "High",   "has_precursor": True,  "lead_h": 30},
        {"Incident_ID": "I012", "step": 462, "Mine_Section": "D", "Incident_Type": "Floor Heave",          "Severity": "Medium", "has_precursor": True,  "lead_h": 20},
    ]

    incidents_df = pd.DataFrame(
        [
            {
                "Incident_ID": inc["Incident_ID"],
                "Incident_Date": timestamps[inc["step"]],
                "Mine_Section": inc["Mine_Section"],
                "Incident_Type": inc["Incident_Type"],
                "Severity": inc["Severity"],
                "Is_Simulated": True,
            }
            for inc in incident_specs
        ]
    )

    # Non-incident false anomaly bursts (maintenance / blasting) to test precision realistically
    false_bursts = [
        {"section": "C", "start": 76, "dur": 7},
        {"section": "B", "start": 190, "dur": 8},
    ]

    rows: List[pd.DataFrame] = []
    sensor_counter = 1
    for sec in sections:
        sec_offset = sections.index(sec) * 0.35
        for _ in range(sensors_per_section):
            sid = f"S{sensor_counter:02d}"
            sensor_counter += 1

            # Baseline normal movement (mm) & strain (microstrain-normalized units)
            t_hours = np.arange(n_steps, dtype=float)
            movement = 2.0 + sec_offset + 0.25 * np.sin(2 * np.pi * t_hours / 24.0) + rng.normal(0.0, 0.28, n_steps)
            strain = 0.0025 + sec_offset * 0.0004 + 0.0003 * np.sin(2 * np.pi * t_hours / 24.0) + rng.normal(0.0, 0.00045, n_steps)

            # Inject precursor ramps before incident timestamps
            for inc in incident_specs:
                if inc["Mine_Section"] != sec or not inc["has_precursor"]:
                    continue
                end_step = inc["step"]
                start_step = max(0, end_step - inc["lead_h"])
                span = np.arange(start_step, end_step)
                prog = (span - start_step + 1) / max(1, len(span))
                if inc["Severity"] == "High":
                    mov_shift = 7.4 + 2.2 * prog
                    str_shift = 0.0135 + 0.0038 * prog
                elif inc["Severity"] == "Medium":
                    mov_shift = 4.6 + 1.4 * prog
                    str_shift = 0.0082 + 0.0024 * prog
                else:
                    mov_shift = 3.8 + 1.0 * prog
                    str_shift = 0.0068 + 0.0018 * prog

                movement[span] += mov_shift + rng.normal(0.0, 0.28, len(span))
                strain[span] += str_shift + rng.normal(0.0, 0.00045, len(span))

                # Brief post-event settling
                after = np.arange(end_step, min(n_steps, end_step + 3))
                movement[after] += 1.2
                strain[after] += 0.0018

            # Inject occasional operational false bursts
            for fb in false_bursts:
                if fb["section"] == sec:
                    span = np.arange(fb["start"], min(n_steps, fb["start"] + fb["dur"]))
                    movement[span] += 4.5 + rng.normal(0.0, 0.25, len(span))
                    strain[span] += 0.0080 + rng.normal(0.0, 0.0004, len(span))

            df_s = pd.DataFrame(
                {
                    "Timestamp": timestamps,
                    "Sensor_ID": sid,
                    "Mine_Section": sec,
                    "Ground_Movement": np.round(np.maximum(0.1, movement), 3),
                    "Strain": np.round(np.maximum(0.0002, strain), 5),
                    "Is_Simulated": True,
                }
            )
            rows.append(df_s)

    sensor_df = pd.concat(rows, ignore_index=True).sort_values(["Timestamp", "Mine_Section", "Sensor_ID"]).reset_index(drop=True)

    # Inject isolated single-reading spikes (DBSCAN should flag as noise -1)
    spike_idx = rng.choice(len(sensor_df), size=95, replace=False)
    for idx in spike_idx:
        sensor_df.loc[idx, "Ground_Movement"] = round(float(sensor_df.loc[idx, "Ground_Movement"] + rng.uniform(5.0, 11.0)), 3)
        sensor_df.loc[idx, "Strain"] = round(float(sensor_df.loc[idx, "Strain"] + rng.uniform(0.009, 0.022)), 5)

    # Inject ~0.8% missing values for preprocessing to clean
    miss_m = rng.random(len(sensor_df)) < 0.008
    miss_s = rng.random(len(sensor_df)) < 0.008
    sensor_df.loc[miss_m, "Ground_Movement"] = np.nan
    sensor_df.loc[miss_s, "Strain"] = np.nan

    # Inject 25 duplicate rows for preprocessing deduplication
    dups = sensor_df.sample(25, random_state=seed)
    sensor_df = pd.concat([sensor_df, dups], ignore_index=True)

    return sensor_df, incidents_df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sensors_df, incidents_df = generate_datasets()
    sensors_df.to_csv(DATA_DIR / "sensor_data.csv", index=False)
    incidents_df.to_csv(DATA_DIR / "subsidence_incidents.csv", index=False)
    print(f"Generated SIMULATED datasets: {len(sensors_df)} sensor rows, {len(incidents_df)} incidents.")


if __name__ == "__main__":
    main()
