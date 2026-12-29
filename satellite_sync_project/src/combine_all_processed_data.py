"""
combine_all_processed_data.py

Master Combiner Script for Preprocessed Datasets.

Combines preprocessed datasets into unified domain master files:
  1. data/processed/combined_satellite_sync_master.csv
     - Merges RINEX 1 Hz temporal series, RINEX snapshots, G01 satellite orbit errors,
       and GNSS catalogue details.
  2. data/processed/combined_world_fire_master.csv
     - Merges MODIS Turkey and all World Fire datasets (MODIS & VIIRS 2020-2022).
  3. data/processed/combined_datasets_summary.txt
     - Generates a full statistical summary report of all combined datasets.
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def combine_satellite_datasets(max_rinex_rows: int = 50000) -> Path:
    print("\n=== 1. Combining Satellite Observables & Orbit Data ===")
    
    fp_rinex_temp = PROCESSED_DIR / "rinex_temporal_clean.csv"
    fp_rinex_snap = PROCESSED_DIR / "rinex_snapshots_clean.csv"
    fp_g01        = PROCESSED_DIR / "g01_orbit_clean.csv"
    fp_gnss       = PROCESSED_DIR / "gnss_catalogue_clean.csv"

    # Load datasets
    df_temp = pd.read_csv(fp_rinex_temp, nrows=max_rinex_rows)
    df_temp["data_source"] = "RINEX_Temporal_1Hz"
    print(f"  Loaded RINEX Temporal: {df_temp.shape}")

    df_snap = pd.read_csv(fp_rinex_snap)
    df_snap["data_source"] = "RINEX_Snapshot"
    print(f"  Loaded RINEX Snapshots: {df_snap.shape}")

    # Combine RINEX observations
    df_rinex_all = pd.concat([df_temp, df_snap], ignore_index=True)
    df_rinex_all["time"] = pd.to_datetime(df_rinex_all["time"], utc=True)

    # Compute mean pseudorange across channels C1C_1..4
    c1c_cols = [c for c in df_rinex_all.columns if c.startswith("C1C_")]
    df_rinex_all["mean_pseudorange_m"] = df_rinex_all[c1c_cols].mean(axis=1)

    # Clock bias residual (ns) relative to nominal range (~20,200 km)
    c_speed = 299792458.0
    nominal_m = df_rinex_all["mean_pseudorange_m"].mean()
    df_rinex_all["clock_bias_meas_ns"] = (df_rinex_all["mean_pseudorange_m"] - nominal_m) / c_speed * 1e9

    # Load G01 orbit and attach mean 3D orbit position error
    df_g01 = pd.read_csv(fp_g01)
    df_rinex_all["g01_orbit_error_3d_m"] = df_g01["ThreeD_Error"].mean()
    df_rinex_all["g01_radial_error_m"]   = df_g01["R_Error"].mean()
    df_rinex_all["g01_along_track_error_m"] = df_g01["A_Error"].mean()
    df_rinex_all["g01_cross_track_error_m"] = df_g01["C_Error"].mean()

    # Load GNSS catalogue metadata
    df_gnss = pd.read_csv(fp_gnss)
    gps_count = len(df_gnss[df_gnss["ConstellationName"] == "GPS"])
    df_rinex_all["constellation"] = "GPS"
    df_rinex_all["active_gnss_satellites"] = gps_count

    df_rinex_all = df_rinex_all.sort_values("time").reset_index(drop=True)

    out_path = PROCESSED_DIR / "combined_satellite_sync_master.csv"
    df_rinex_all.to_csv(out_path, index=False)
    print(f"  -> Saved Combined Satellite Master: {out_path} (shape={df_rinex_all.shape})")
    return out_path


def combine_world_fire_datasets(max_rows_per_file: int = 50000) -> Path:
    print("\n=== 2. Combining MODIS & VIIRS World Fire Datasets ===")
    
    fire_files = [
        PROCESSED_DIR / "modis_turkey_clean.csv",
        PROCESSED_DIR / "world_fire_2020_2021_01_JUN_TO_FROM_MODIS_clean.csv",
        PROCESSED_DIR / "world_fire_2020_2021_01_JUN_TO_FROM_VIIRS_clean.csv",
        PROCESSED_DIR / "world_fire_2021_2022_01_JUN_TO_FROM_MODIS_M-C61_279930_clean.csv",
        PROCESSED_DIR / "world_fire_2021_2022_01_JUN_TO_FROM_MODIS_nrt_M-C61_279930_clean.csv",
        PROCESSED_DIR / "world_fire_2021_2022_01_JUN_TO_FROM_VIIRS_nrt_SV-C2_279931_clean.csv",
        PROCESSED_DIR / "world_fire_2021_2022_01_JUN_TO_FROM_VIIRS_SV-C2_279931_clean.csv",
    ]

    dfs = []
    for fp in fire_files:
        if fp.exists():
            print(f"  Reading: {fp.name}")
            df = pd.read_csv(fp, nrows=max_rows_per_file)
            df["dataset_source"] = fp.stem.replace("_clean", "")
            dfs.append(df)

    df_combined = pd.concat(dfs, ignore_index=True)
    if "acq_datetime" in df_combined.columns:
        df_combined["acq_datetime"] = pd.to_datetime(df_combined["acq_datetime"], utc=True)
        df_combined = df_combined.sort_values("acq_datetime").reset_index(drop=True)

    out_path = PROCESSED_DIR / "combined_world_fire_master.csv"
    df_combined.to_csv(out_path, index=False)
    print(f"  -> Saved Combined Fire Master: {out_path} (shape={df_combined.shape})")
    return out_path


def generate_summary_report() -> Path:
    print("\n=== 3. Generating Combined Datasets Summary Report ===")
    report_lines = [
        "=================================================================",
        "PREPROCESSED DATASET COMBINATION REPORT",
        "=================================================================",
        f"Base Directory: {PROCESSED_DIR}\n",
    ]

    for fp in sorted(PROCESSED_DIR.glob("*.csv")):
        file_size_mb = fp.stat().st_size / (1024 * 1024)
        df_head = pd.read_csv(fp, nrows=2)
        report_lines.append(
            f"File: {fp.name:<60} | Size: {file_size_mb:>7.2f} MB | Columns: {len(df_head.columns)}"
        )

    out_report = PROCESSED_DIR / "combined_datasets_summary.txt"
    out_report.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"  -> Saved Summary Report: {out_report}")
    return out_report


def main():
    print("=" * 70)
    print("SATELLITE SYNC PROJECT — MASTER DATA COMBINER")
    print("=" * 70)

    combine_satellite_datasets(max_rinex_rows=100000)
    combine_world_fire_datasets(max_rows_per_file=50000)
    generate_summary_report()

    print("\n" + "=" * 70)
    print("ALL PREPROCESSED DATASETS SUCCESSFULLY COMBINED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
