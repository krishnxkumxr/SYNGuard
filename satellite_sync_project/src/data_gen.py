"""
data_gen.py

Generates synthetic "ground truth" clock bias data and simulated
GNSS / PTP measurements of it, for testing the EKF pipeline before
plugging in real IGS station data.

This mirrors the base paper's own validation approach:
  - GNSS measurement = true bias + white noise (sigma_gnss)
  - PTP measurement  = true bias + colored (AR(1)) noise (sigma_ptp, rho)
    to represent multi-hop synchronization noise over the ISL network.
"""

import numpy as np


def generate_ground_truth(n_epochs=1000, drift_rate=0.0002, walk_std=5.0, seed=42):
    """
    Simple synthetic clock bias: a linear drift plus a random-walk-like
    wobble, in nanoseconds. This stands in for real precise clock product
    data (e.g. IGS .clk files) during early development.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_epochs)
    true_bias = drift_rate * t + rng.normal(0, walk_std, n_epochs)
    return t, true_bias


def generate_gnss_measurement(true_bias, sigma_gnss=30.0, seed=1):
    """White-noise GNSS measurement of the true clock bias."""
    rng = np.random.default_rng(seed)
    return true_bias + rng.normal(0, sigma_gnss, len(true_bias))


def generate_ptp_measurement(true_bias, sigma_ptp=500.0, rho=0.9, seed=2):
    """
    Colored (AR(1)) noise PTP measurement, matching the base paper's
    multi-hop ISL synchronization noise model:
        n_k = rho * n_{k-1} + sqrt(1-rho^2) * sigma_ptp * w_k,  w_k ~ N(0,1)
    """
    rng = np.random.default_rng(seed)
    n = len(true_bias)
    noise = np.zeros(n)
    w = rng.normal(0, 1, n)
    noise[0] = sigma_ptp * w[0]
    for k in range(1, n):
        noise[k] = rho * noise[k - 1] + np.sqrt(1 - rho ** 2) * sigma_ptp * w[k]
    return true_bias + noise
