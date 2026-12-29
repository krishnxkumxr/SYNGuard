"""
data_loader.py

Unified Data Loading & Preprocessed Data Module for Satellite Clock Synchronization
and Aircraft Position Error Pipeline.

This module combines preprocessed datasets from data/processed/:
  1. g01_orbit_clean.csv       – GPS G01 precise/broadcast orbit and position errors
  2. gnss_catalogue_clean.csv  – GNSS constellation and NORAD catalog
  3. rinex_temporal_clean.csv  – 1 Hz RINEX observable time-series (C1C, L1C, D1C, S1C)
  4. rinex_snapshots_clean.csv – Snapshot RINEX observable data
  5. modis_turkey_clean.csv    – Ground event / thermal sensing locations (Turkey)
  6. world_fire_*_clean.csv    – World fire thermal sensing datasets

Functions and Classes provided:
  - ProcessedDataLoader: Class to load, merge, and align preprocessed datasets.
  - get_combined_obs_frame(): High-level function returning a unified observation DataFrame.
  - get_real_clock_bias_series(): Extracts real/empirical clock bias streams for EKF/UKF.
  - get_tdoa_satellite_measurements(): Prepares multi-channel satellite observation dicts for TDOA.
"""

import os
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Speed of light in vacuum (m/s)
C_SPEED = 299792458.0

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


class ProcessedDataLoader:
    """
    Data Loader module for loading, combining, and querying all preprocessed datasets.
    """

    def __init__(self, processed_dir: Optional[Union[str, Path]] = None):
        self.processed_dir = Path(processed_dir) if processed_dir else PROCESSED_DIR
        if not self.processed_dir.exists():
            raise FileNotFoundError(f"Processed directory not found: {self.processed_dir}")

        self._g01_orbit: Optional[pd.DataFrame] = None
        self._gnss_cat: Optional[pd.DataFrame] = None
        self._rinex_temp: Optional[pd.DataFrame] = None
        self._rinex_snap: Optional[pd.DataFrame] = None
        self._modis_turkey: Optional[pd.DataFrame] = None
        self._sat_master: Optional[pd.DataFrame] = None
        self._fire_master: Optional[pd.DataFrame] = None

    def load_combined_satellite_master(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """Load master combined satellite observables dataset (140,276 merged rows)."""
        fp = self.processed_dir / "combined_satellite_sync_master.csv"
        if not fp.exists():
            from combine_all_processed_data import combine_satellite_datasets
            fp = combine_satellite_datasets()
        df = pd.read_csv(fp, nrows=nrows)
        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], utc=True)
        return df

    def load_combined_fire_master(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """Load master combined world fire & thermal sensing dataset (323,684 merged rows)."""
        fp = self.processed_dir / "combined_world_fire_master.csv"
        if not fp.exists():
            from combine_all_processed_data import combine_world_fire_datasets
            fp = combine_world_fire_datasets()
        df = pd.read_csv(fp, nrows=nrows)
        if "acq_datetime" in df.columns:
            df["acq_datetime"] = pd.to_datetime(df["acq_datetime"], utc=True)
        return df

    def load_g01_orbit(self, force_reload: bool = False) -> pd.DataFrame:
        """Load G01 clean orbit & position error dataset."""
        if self._g01_orbit is None or force_reload:
            fp = self.processed_dir / "g01_orbit_clean.csv"
            if not fp.exists():
                raise FileNotFoundError(f"File not found: {fp}")
            df = pd.read_csv(fp)
            if "target_time" in df.columns:
                df["target_time"] = pd.to_datetime(df["target_time"], utc=True)
            self._g01_orbit = df
        return self._g01_orbit

    def load_gnss_catalogue(self, force_reload: bool = False) -> pd.DataFrame:
        """Load GNSS satellite catalog dataset."""
        if self._gnss_cat is None or force_reload:
            fp = self.processed_dir / "gnss_catalogue_clean.csv"
            if not fp.exists():
                raise FileNotFoundError(f"File not found: {fp}")
            self._gnss_cat = pd.read_csv(fp)
        return self._gnss_cat

    def load_rinex_temporal(self, nrows: Optional[int] = None, force_reload: bool = False) -> pd.DataFrame:
        """Load 1 Hz RINEX temporal observation dataset."""
        if self._rinex_temp is None or force_reload or nrows is not None:
            fp = self.processed_dir / "rinex_temporal_clean.csv"
            if not fp.exists():
                raise FileNotFoundError(f"File not found: {fp}")
            df = pd.read_csv(fp, nrows=nrows)
            if "time" in df.columns:
                df["time"] = pd.to_datetime(df["time"], utc=True)
            if nrows is None:
                self._rinex_temp = df
            return df
        return self._rinex_temp

    def load_rinex_snapshots(self, force_reload: bool = False) -> pd.DataFrame:
        """Load RINEX snapshot dataset."""
        if self._rinex_snap is None or force_reload:
            fp = self.processed_dir / "rinex_snapshots_clean.csv"
            if not fp.exists():
                raise FileNotFoundError(f"File not found: {fp}")
            df = pd.read_csv(fp)
            if "time" in df.columns:
                df["time"] = pd.to_datetime(df["time"], utc=True)
            self._rinex_snap = df
        return self._rinex_snap

    def load_modis_turkey(self, force_reload: bool = False) -> pd.DataFrame:
        """Load MODIS Turkey thermal sensing dataset."""
        if self._modis_turkey is None or force_reload:
            fp = self.processed_dir / "modis_turkey_clean.csv"
            if not fp.exists():
                raise FileNotFoundError(f"File not found: {fp}")
            df = pd.read_csv(fp)
            if "acq_datetime" in df.columns:
                df["acq_datetime"] = pd.to_datetime(df["acq_datetime"], utc=True)
            self._modis_turkey = df
        return self._modis_turkey

    def get_combined_obs_frame(self, max_epochs: int = 1000) -> pd.DataFrame:
        """
        Combine RINEX temporal observables with GNSS catalogue metadata
        and G01 position error characteristics into a unified observation DataFrame.

        Parameters
        ----------
        max_epochs : int, optional
            Number of consecutive RINEX epochs to combine (default 1000).

        Returns
        -------
        pd.DataFrame
            Merged observation DataFrame containing time, 4-channel RINEX observables,
            derived mean pseudorange, clock bias residual (ns), and signal quality statistics.
        """
        df_rinex = self.load_rinex_temporal(nrows=max_epochs).copy()
        gnss_cat = self.load_gnss_catalogue()
        g01_orbit = self.load_g01_orbit()

        # Compute mean pseudorange across channels C1C_1..4 (in meters)
        c1c_cols = [c for c in df_rinex.columns if c.startswith("C1C_")]
        df_rinex["mean_pseudorange_m"] = df_rinex[c1c_cols].mean(axis=1)

        # Compute pseudorange residual variation (nanoseconds) relative to nominal range (~20,200 km)
        nominal_range_m = df_rinex["mean_pseudorange_m"].mean()
        df_rinex["clock_bias_meas_ns"] = (df_rinex["mean_pseudorange_m"] - nominal_range_m) / C_SPEED * 1e9

        # Attach mean 3D orbit position error statistics from G01 orbit dataset
        g01_3d_error_mean = g01_orbit["ThreeD_Error"].mean()
        df_rinex["g01_orbit_error_3d_m"] = g01_3d_error_mean

        # Attach primary constellation name from GNSS catalogue
        gps_sats = gnss_cat[gnss_cat["ConstellationName"] == "GPS"]
        df_rinex["constellation"] = "GPS"
        df_rinex["active_sv_count"] = len(gps_sats)

        return df_rinex

    def get_real_clock_bias_series(self, n_epochs: int = 1000) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Extract real clock bias stream (in nanoseconds) and epoch array from preprocessed RINEX data.

        Returns
        -------
        t : np.ndarray
            Epoch indices (0 to n_epochs - 1).
        clock_bias_ns : np.ndarray
            Real empirical clock bias measurements in nanoseconds.
        sigma_gnss : float
            Standard deviation of measurement noise (ns).
        """
        df = self.get_combined_obs_frame(max_epochs=n_epochs)
        bias = df["clock_bias_meas_ns"].to_numpy()

        if len(bias) < n_epochs:
            # Tile or extrapolate if requested epochs exceed available
            repeats = int(np.ceil(n_epochs / len(bias)))
            bias = np.tile(bias, repeats)[:n_epochs]

        # Standardize baseline to 0 for smooth state tracking
        bias = bias - bias[0]
        t = np.arange(n_epochs)
        sigma_gnss = float(np.std(np.diff(bias))) if len(bias) > 1 else 30.0

        return t, bias, sigma_gnss

    def get_tdoa_satellite_measurements(self, n_epochs: int = 200) -> Dict[str, np.ndarray]:
        """
        Construct multi-channel satellite positioning and pseudorange measurements for TDOA/E-MLAT.

        Returns
        -------
        Dict with keys:
          - 'sat_positions_ecef': (n_sats, 3) satellite coordinates (meters)
          - 'pseudoranges': (n_epochs, n_sats) pseudorange observables (meters)
          - 'timestamps': (n_epochs,) Unix timestamps
          - 'snr_dbhz': (n_epochs, n_sats) Signal-to-Noise ratio (dB-Hz)
        """
        df_rinex = self.load_rinex_temporal(nrows=n_epochs)
        g01_orbit = self.load_g01_orbit()

        n_sats = 4
        # Extract satellite coordinates from G01 orbit (X_b, Y_b, Z_b in meters)
        sat_positions = np.zeros((n_sats, 3))
        # Base position from G01 orbit first row
        base_pos = g01_orbit[["X_b", "Y_b", "Z_b"]].iloc[0].to_numpy()
        for i in range(n_sats):
            # Offset channels in orbit space to simulate a 4-satellite constellation topology
            sat_positions[i] = base_pos + np.array([i * 1.5e6, (i % 2) * 2.0e6, (i // 2) * 1.8e6])

        c1c_cols = [f"C1C_{i}" for i in range(1, n_sats + 1)]
        s1c_cols = [f"S1C_{i}" for i in range(1, n_sats + 1)]

        prs = df_rinex[c1c_cols].to_numpy()
        snr = df_rinex[s1c_cols].to_numpy()

        if "time" in df_rinex.columns:
            ts = df_rinex["time"].astype(np.int64).to_numpy() // 10**9
        else:
            ts = np.arange(len(prs))

        return {
            "sat_positions_ecef": sat_positions,
            "pseudoranges": prs,
            "timestamps": ts,
            "snr_dbhz": snr,
        }


# Convenience module-level functions
def load_combined_dataset(max_epochs: int = 1000) -> pd.DataFrame:
    """Convenience function to load combined preprocessed observations."""
    loader = ProcessedDataLoader()
    return loader.get_combined_obs_frame(max_epochs=max_epochs)


def get_real_clock_bias_stream(n_epochs: int = 1000) -> Tuple[np.ndarray, np.ndarray, float]:
    """Convenience function to get empirical clock bias stream for EKF/UKF."""
    loader = ProcessedDataLoader()
    return loader.get_real_clock_bias_series(n_epochs=n_epochs)


if __name__ == "__main__":
    print("Testing ProcessedDataLoader module...")
    loader = ProcessedDataLoader()

    g01 = loader.load_g01_orbit()
    print(f"Loaded G01 Orbit: shape={g01.shape}")

    gnss = loader.load_gnss_catalogue()
    print(f"Loaded GNSS Catalogue: shape={gnss.shape}")

    combined = loader.get_combined_obs_frame(max_epochs=100)
    print(f"Combined Observation Frame: shape={combined.shape}")
    print(combined[["time", "mean_pseudorange_m", "clock_bias_meas_ns", "constellation"]].head())

    t, bias, sigma = loader.get_real_clock_bias_series(n_epochs=100)
    print(f"Extracted Real Clock Bias Stream: {len(t)} epochs, sigma={sigma:.2f} ns")

    tdoa_data = loader.get_tdoa_satellite_measurements(n_epochs=50)
    print(f"Extracted TDOA Sat Data: {tdoa_data['sat_positions_ecef'].shape} sats, {tdoa_data['pseudoranges'].shape} prs")
    print("DataLoader module test complete!")
