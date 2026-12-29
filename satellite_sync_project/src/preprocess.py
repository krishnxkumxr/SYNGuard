"""
preprocess.py

Unified preprocessing pipeline for all datasets in the satellite sync project.

Datasets handled
----------------
1. archive/G01_data.csv          – GPS G01 orbit & position-error data
2. archive (1)/gnss.csv          – GNSS constellation / NORAD catalogue
3. archive (2)/Snapshot_Data/snapshots.csv   – RINEX snapshot data (nontemporal)
4. archive (2)/Temporal_Data/rinex_csv_*.csv – RINEX time-series data (1 Hz, 15 min each)
5. archive (3)/TURKEY/modis_*.csv            – MODIS fire-detection data (Turkey)
6. archive (3)/WORLD/*.csv                   – MODIS/VIIRS world fire-detection data

Steps applied per dataset
-------------------------
  1. Remove exact duplicate rows
  2. Handle missing / sentinel values (NaN, zeros treated as missing per README)
  3. Select required / meaningful columns
  4. Convert timestamp columns to pandas datetime (UTC-aware)
  5. Convert clock-related units (ns → µs, ns/s → ps/s) where applicable
  6. Remove invalid measurements (out-of-range, physically impossible values)

Outputs
-------
All cleaned data is written to  data/processed/  as CSV files.
A preprocessing report is printed to stdout and also written to
data/processed/preprocessing_report.txt.
"""

import os
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent          # satellite_sync_project/
DATA_DIR = BASE_DIR / "data" / "dataset"
OUT_DIR  = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_LINES: list[str] = []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    print(msg)
    REPORT_LINES.append(msg)


def _summary(tag: str, before: int, after: int, detail: str = "") -> None:
    removed = before - after
    pct = removed / before * 100 if before else 0.0
    line = (
        f"  [{tag}]  rows before={before:>7,}  after={after:>7,}  "
        f"removed={removed:>6,}  ({pct:.2f}%){' | ' + detail if detail else ''}"
    )
    _log(line)


def _save(df: pd.DataFrame, name: str) -> Path:
    out = OUT_DIR / name
    df.to_csv(out, index=False)
    _log(f"  -> Saved: {out}  shape={df.shape}")
    return out


# ---------------------------------------------------------------------------
# Step helpers
# ---------------------------------------------------------------------------

def remove_duplicates(df: pd.DataFrame, label: str) -> pd.DataFrame:
    n0 = len(df)
    df = df.drop_duplicates()
    _summary("dup_rows", n0, len(df), label)
    return df


def handle_missing(df: pd.DataFrame, label: str,
                   sentinel_cols: list[str] | None = None,
                   strategy: str = "drop") -> pd.DataFrame:
    """
    Replace zeros in *sentinel_cols* with NaN (per README: missing == 0),
    then either drop or interpolate rows with NaN values.

    Parameters
    ----------
    strategy : 'drop'        – drop any row with at least one NaN
               'interpolate' – linear interpolation (for time-ordered data)
    """
    n0 = len(df)

    # treat zeros as missing where documented
    if sentinel_cols:
        df[sentinel_cols] = df[sentinel_cols].replace(0.0, np.nan)

    nan_rows = df.isnull().any(axis=1).sum()

    if strategy == "interpolate":
        numeric = df.select_dtypes(include="number").columns.tolist()
        df[numeric] = df[numeric].interpolate(method="linear", limit_direction="both")
        # drop any remaining NaN (edges that could not be interpolated)
        df = df.dropna()
    else:
        df = df.dropna()

    _summary("missing", n0, len(df),
             f"{label} | sentinel_zeros->NaN={bool(sentinel_cols)} | strategy={strategy}")
    return df


def select_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    existing = [c for c in cols if c in df.columns]
    return df[existing].copy()


def convert_timestamps(df: pd.DataFrame, col: str, fmt: str | None = None,
                        utc: bool = True) -> pd.DataFrame:
    """Parse *col* as datetime and add a Unix-seconds column."""
    df[col] = pd.to_datetime(df[col], format=fmt, utc=utc, errors="coerce")
    ts_col = col + "_unix"
    df[ts_col] = df[col].astype(np.int64) // 10**9   # seconds since epoch
    return df


def convert_acq_time_hhmm(df: pd.DataFrame) -> pd.DataFrame:
    """
    MODIS acq_time is stored as an integer HHMM (e.g. 915 → 09:15).
    Combine with acq_date to produce a proper datetime column.
    """
    df = df.copy()
    # zero-pad to 4 digits: 915 → '0915'
    df["acq_time_str"] = df["acq_time"].astype(str).str.zfill(4)
    df["acq_datetime"] = pd.to_datetime(
        df["acq_date"].astype(str) + " " + df["acq_time_str"],
        format="%Y-%m-%d %H%M",
        utc=True,
        errors="coerce"
    )
    df["acq_datetime_unix"] = df["acq_datetime"].astype(np.int64) // 10**9
    df = df.drop(columns=["acq_time_str"])
    return df


# Clock bias/drift unit conversions
# The project's clock model works in nanoseconds (ns) and ns/s.
# For downstream EKF integration we also expose:
#   bias_us   = bias_ns / 1e3      (microseconds)
#   drift_ps_per_s = drift_ns_s * 1e3  (picoseconds per second)

def add_clock_unit_columns(df: pd.DataFrame,
                            bias_col: str | None = None,
                            drift_col: str | None = None) -> pd.DataFrame:
    """
    If the DataFrame carries clock bias (ns) or drift (ns/s) columns,
    add convenience columns in µs / ps·s⁻¹.
    """
    if bias_col and bias_col in df.columns:
        df[bias_col + "_us"]  = df[bias_col] / 1e3          # ns → µs
    if drift_col and drift_col in df.columns:
        df[drift_col + "_ps_per_s"] = df[drift_col] * 1e3   # ns/s → ps/s
    return df


def remove_invalid(df: pd.DataFrame, rules: dict, label: str) -> pd.DataFrame:
    """
    Drop rows where a column value falls outside [lo, hi].

    rules : { col_name : (lo, hi) }   use None for open-ended bound.
    """
    n0 = len(df)
    mask = pd.Series(True, index=df.index)
    for col, (lo, hi) in rules.items():
        if col not in df.columns:
            continue
        if lo is not None:
            mask &= df[col] >= lo
        if hi is not None:
            mask &= df[col] <= hi
    df = df[mask].copy()
    _summary("invalid", n0, len(df), label)
    return df


# ---------------------------------------------------------------------------
# 1. G01 orbit / position-error data
# ---------------------------------------------------------------------------

def preprocess_g01_orbit() -> pd.DataFrame:
    _log("\n=== 1. G01 orbit / position-error data ===")
    path = DATA_DIR / "archive" / "G01_data.csv"
    df = pd.read_csv(path)
    _log(f"  Loaded: {path}  shape={df.shape}")

    # ---- required columns ----
    # broadcast positions (X_b, Y_b, Z_b), precise positions (x_p, y_p, z_p),
    # per-axis errors, 3-D error, radial/along-track/cross-track errors
    required_cols = [
        "target_time", "sv",
        "X_b", "Y_b", "Z_b",
        "x_p", "y_p", "z_p",
        "Error_X", "Error_Y", "Error_Z",
        "ThreeD_Error", "R_Error", "A_Error", "C_Error",
    ]
    df = select_columns(df, required_cols)

    # ---- duplicates ----
    df = remove_duplicates(df, "G01_orbit")

    # ---- timestamps ----
    df = convert_timestamps(df, "target_time", utc=True)

    # ---- missing ----
    df = handle_missing(df, "G01_orbit", strategy="drop")

    # ---- invalid measurements ----
    # GPS orbital radius is roughly 26,560 km; ECEF components bounded by Earth radius ~6,400 km
    # Position errors larger than ~3 km are almost certainly bad broadcast ephemeris epochs
    # Radial error > 500 m, along-track > 500 m, cross-track > 500 m → invalid
    invalid_rules = {
        "X_b":         (-2.5e7, 2.5e7),
        "Y_b":         (-2.5e7, 2.5e7),
        "Z_b":         (-2.5e7, 2.5e7),
        "ThreeD_Error": (0.0, 100.0),   # > 100 m 3-D error = bad epoch
        "R_Error":     (-500.0, 500.0),
        "A_Error":     (-500.0, 500.0),
        "C_Error":     (-500.0, 500.0),
    }
    df = remove_invalid(df, invalid_rules, "G01_orbit (units: m)")

    # ---- sort by time ----
    df = df.sort_values("target_time").reset_index(drop=True)

    _save(df, "g01_orbit_clean.csv")
    return df


# ---------------------------------------------------------------------------
# 2. GNSS constellation catalogue
# ---------------------------------------------------------------------------

def preprocess_gnss_catalogue() -> pd.DataFrame:
    _log("\n=== 2. GNSS constellation catalogue ===")
    path = DATA_DIR / "archive (1)" / "gnss.csv"
    df = pd.read_csv(path)
    _log(f"  Loaded: {path}  shape={df.shape}")

    required_cols = ["Svid", "ConstellationType", "NoradCatID", "ConstellationName"]
    df = select_columns(df, required_cols)

    # ---- duplicates ----
    df = remove_duplicates(df, "gnss_catalogue")

    # ---- missing ----
    df = handle_missing(df, "gnss_catalogue", strategy="drop")

    # ---- invalid: NORAD IDs must be positive integers ----
    invalid_rules = {"NoradCatID": (1, None)}
    df = remove_invalid(df, invalid_rules, "gnss_catalogue")

    _save(df, "gnss_catalogue_clean.csv")
    return df


# ---------------------------------------------------------------------------
# 3. RINEX snapshot data (nontemporal)
# ---------------------------------------------------------------------------

def preprocess_rinex_snapshots() -> pd.DataFrame:
    _log("\n=== 3. RINEX snapshot data ===")
    path = DATA_DIR / "archive (2)" / "Snapshot_Data" / "snapshots.csv"
    df = pd.read_csv(path)
    _log(f"  Loaded: {path}  shape={df.shape}")

    # ---- required columns ----
    # All 16 observables + time
    obs_cols = [f"{obs}_{i}" for i in range(1, 5)
                for obs in ("C1C", "L1C", "D1C", "S1C")]
    required_cols = ["time"] + obs_cols
    df = select_columns(df, required_cols)

    # ---- duplicates ----
    df = remove_duplicates(df, "rinex_snapshots")

    # ---- timestamps ----
    # Format: "2022-12-31T01:01"  (no seconds → add :00)
    df["time"] = df["time"].str.strip()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    _log(f"  Timestamp range: {df['time'].min()} → {df['time'].max()}")

    # ---- missing (zeros treated as missing per README) ----
    numeric_cols = [c for c in df.columns if c != "time"]
    df = handle_missing(df, "rinex_snapshots",
                        sentinel_cols=numeric_cols,
                        strategy="drop")

    # ---- invalid measurements ----
    # Physical validity ranges for each observable type:
    #   C1C (pseudorange, metres)   :  15e6 – 30e6   (GPS L1, ~15,000–30,000 km)
    #   L1C (carrier phase, cycles) :  50e6 – 200e6  (GPS L1 ~1575 MHz, ~300 ms travel time)
    #   D1C (Doppler, Hz)           :  ±5000 Hz      (GPS L1 Doppler at max relative velocity)
    #   S1C (C/N0, dB-Hz)           :  15 – 60       (usable signal quality window)
    invalid_rules: dict = {}
    for i in range(1, 5):
        invalid_rules[f"C1C_{i}"] = (15e6, 30e6)
        invalid_rules[f"L1C_{i}"] = (50e6, 200e6)
        invalid_rules[f"D1C_{i}"] = (-5000.0, 5000.0)
        invalid_rules[f"S1C_{i}"] = (15.0, 60.0)
    df = remove_invalid(df, invalid_rules, "rinex_snapshots")

    df = df.sort_values("time").reset_index(drop=True)
    _save(df, "rinex_snapshots_clean.csv")
    return df


# ---------------------------------------------------------------------------
# 4. RINEX temporal data (1 Hz, 15-min files)
# ---------------------------------------------------------------------------

def preprocess_rinex_temporal() -> pd.DataFrame:
    _log("\n=== 4. RINEX temporal data (1 Hz) ===")
    temporal_dir = DATA_DIR / "archive (2)" / "Temporal_Data"
    files = sorted(temporal_dir.glob("rinex_csv_*.csv"))
    _log(f"  Found {len(files)} temporal files")

    obs_cols = [f"{obs}_{i}" for i in range(1, 5)
                for obs in ("C1C", "L1C", "D1C", "S1C")]
    required_cols = ["time"] + obs_cols

    # ---- invalid measurement bounds (same as snapshots) ----
    invalid_rules: dict = {}
    for i in range(1, 5):
        invalid_rules[f"C1C_{i}"] = (15e6, 30e6)
        invalid_rules[f"L1C_{i}"] = (50e6, 200e6)
        invalid_rules[f"D1C_{i}"] = (-5000.0, 5000.0)
        invalid_rules[f"S1C_{i}"] = (15.0, 60.0)

    chunks: list[pd.DataFrame] = []
    total_raw = total_clean = 0

    for fp in files:
        raw = pd.read_csv(fp)
        n0 = len(raw)
        total_raw += n0

        chunk = select_columns(raw, required_cols)
        chunk = chunk.drop_duplicates()

        numeric_cols = [c for c in chunk.columns if c != "time"]
        chunk[numeric_cols] = chunk[numeric_cols].replace(0.0, np.nan)
        chunk = chunk.dropna()

        chunk["time"] = pd.to_datetime(chunk["time"], utc=True, errors="coerce")
        chunk = chunk.dropna(subset=["time"])

        # invalid bounds
        mask = pd.Series(True, index=chunk.index)
        for col, (lo, hi) in invalid_rules.items():
            if col in chunk.columns:
                if lo is not None:
                    mask &= chunk[col] >= lo
                if hi is not None:
                    mask &= chunk[col] <= hi
        chunk = chunk[mask]

        total_clean += len(chunk)
        chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)
    df = df.sort_values("time").reset_index(drop=True)

    _log(f"  Total raw rows across {len(files)} files : {total_raw:,}")
    _log(f"  Total clean rows                        : {total_clean:,}")
    _log(f"  Total removed                           : {total_raw - total_clean:,}")

    _save(df, "rinex_temporal_clean.csv")
    return df


# ---------------------------------------------------------------------------
# 5. MODIS fire-detection data (Turkey)
# ---------------------------------------------------------------------------

def preprocess_modis_turkey() -> pd.DataFrame:
    _log("\n=== 5. MODIS fire data — Turkey ===")
    turkey_dir = DATA_DIR / "archive (3)" / "TURKEY"
    files = sorted(turkey_dir.glob("modis_*.csv"))

    required_cols = [
        "latitude", "longitude", "brightness", "scan", "track",
        "acq_date", "acq_time", "satellite", "instrument",
        "confidence", "bright_t31", "frp", "daynight", "type",
    ]

    dfs: list[pd.DataFrame] = []
    for fp in files:
        _log(f"  Loading: {fp.name}")
        raw = pd.read_csv(fp)
        _log(f"    Raw shape: {raw.shape}")
        d = select_columns(raw, required_cols)
        dfs.append(d)

    df = pd.concat(dfs, ignore_index=True)
    _log(f"  Combined shape: {df.shape}")

    # ---- duplicates ----
    df = remove_duplicates(df, "modis_turkey")

    # ---- missing ----
    df = handle_missing(df, "modis_turkey", strategy="drop")

    # ---- timestamps ----
    df = convert_acq_time_hhmm(df)

    # ---- invalid measurements ----
    # Brightness temperature (K): 200–600 K physically meaningful
    # Fire radiative power (MW): must be > 0
    # Confidence: 0–100
    # Lat/Lon: Turkey bounding box ~35–43 N, 26–45 E
    invalid_rules = {
        "brightness":  (200.0, 600.0),
        "bright_t31":  (200.0, 600.0),
        "frp":         (0.0, None),
        "confidence":  (0, 100),
        "latitude":    (35.0, 43.0),
        "longitude":   (26.0, 45.0),
    }
    df = remove_invalid(df, invalid_rules, "modis_turkey")

    df = df.sort_values("acq_datetime").reset_index(drop=True)
    _save(df, "modis_turkey_clean.csv")
    return df


# ---------------------------------------------------------------------------
# 6. MODIS / VIIRS world fire-detection data
# ---------------------------------------------------------------------------
# NOTE: The WORLD files are very large (hundreds of MB to >1 GB each).
#       We process them in 500 k-row chunks to avoid memory exhaustion.

WORLD_REQUIRED_COLS = [
    "latitude", "longitude", "brightness", "scan", "track",
    "acq_date", "acq_time", "satellite", "instrument",
    "confidence", "bright_t31", "frp", "daynight", "type",
]

# Physical validity for world-wide fire data
WORLD_INVALID_RULES = {
    "brightness":  (200.0, 600.0),
    "bright_t31":  (200.0, 600.0),
    "frp":         (0.0, None),
    "confidence":  (0, 100),
    "latitude":    (-90.0, 90.0),
    "longitude":   (-180.0, 180.0),
}


def _normalize_confidence(df: pd.DataFrame) -> pd.DataFrame:
    """
    MODIS uses integer 0-100 for confidence.
    VIIRS uses categorical strings: 'l' (low), 'n' (nominal), 'h' (high).
    Map VIIRS strings to approximate integer equivalents so the same
    numeric range filter applies to both instrument types.
    """
    if "confidence" not in df.columns:
        return df
    df = df.copy()
    viirs_map = {"l": 25, "n": 50, "h": 75}
    col = df["confidence"]
    if col.dtype == object:
        # Map known string codes; anything else becomes NaN (will be dropped)
        df["confidence"] = col.str.lower().map(viirs_map)
    else:
        df["confidence"] = pd.to_numeric(col, errors="coerce")
    return df


def _process_world_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = select_columns(chunk, WORLD_REQUIRED_COLS)
    chunk = chunk.drop_duplicates()

    # Normalize confidence before dropping NaN so VIIRS rows survive
    chunk = _normalize_confidence(chunk)
    chunk = chunk.dropna()

    # timestamps
    chunk = convert_acq_time_hhmm(chunk)

    # invalid
    mask = pd.Series(True, index=chunk.index)
    for col, (lo, hi) in WORLD_INVALID_RULES.items():
        if col not in chunk.columns:
            continue
        numeric_col = pd.to_numeric(chunk[col], errors="coerce")
        if lo is not None:
            mask &= numeric_col >= lo
        if hi is not None:
            mask &= numeric_col <= hi
    return chunk[mask]


def preprocess_world_fire() -> None:
    _log("\n=== 6. MODIS/VIIRS fire data — World (chunked) ===")
    world_dir = DATA_DIR / "archive (3)" / "WORLD"
    files = sorted(world_dir.glob("*.csv"))

    for fp in files:
        out_name = "world_fire_" + fp.stem.replace(" ", "_")[:60] + "_clean.csv"
        out_path = OUT_DIR / out_name

        _log(f"\n  Processing: {fp.name}  ({fp.stat().st_size / 1e6:.1f} MB)")

        total_raw = total_clean = 0
        first_chunk = True

        for chunk_df in pd.read_csv(fp, chunksize=500_000, low_memory=False):
            n0 = len(chunk_df)
            total_raw += n0
            cleaned = _process_world_chunk(chunk_df)
            total_clean += len(cleaned)

            mode = "w" if first_chunk else "a"
            cleaned.to_csv(out_path, mode=mode, index=False, header=first_chunk)
            first_chunk = False

        _log(f"  Raw rows: {total_raw:,}  |  Clean rows: {total_clean:,}  |  "
             f"Removed: {total_raw - total_clean:,}  ({(total_raw-total_clean)/total_raw*100:.1f}%)")
        _log(f"  → Saved: {out_path}")


# ---------------------------------------------------------------------------
# 7. Combined observation dataset generation
# ---------------------------------------------------------------------------

def combine_preprocessed_data() -> None:
    _log("\n=== 7. Combining preprocessed datasets ===")
    try:
        from data_loader import ProcessedDataLoader
        loader = ProcessedDataLoader(processed_dir=OUT_DIR)
        combined_df = loader.get_combined_obs_frame(max_epochs=10000)
        out_path = OUT_DIR / "combined_satellite_obs.csv"
        combined_df.to_csv(out_path, index=False)
        _log(f"  -> Combined observation dataset saved: {out_path}  shape={combined_df.shape}")
    except Exception as e:
        _log(f"  [WARN] Could not generate combined dataset: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    _log("=" * 70)
    _log("SATELLITE SYNC PROJECT — DATA PREPROCESSING PIPELINE")
    _log("=" * 70)
    _log(f"Output directory: {OUT_DIR}\n")

    preprocess_g01_orbit()
    preprocess_gnss_catalogue()
    preprocess_rinex_snapshots()
    preprocess_rinex_temporal()
    preprocess_modis_turkey()
    preprocess_world_fire()
    combine_preprocessed_data()

    _log("\n" + "=" * 70)
    _log("PREPROCESSING COMPLETE")
    _log("=" * 70)

    # Write report
    report_path = OUT_DIR / "preprocessing_report.txt"
    report_path.write_text("\n".join(REPORT_LINES), encoding="utf-8")
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()

