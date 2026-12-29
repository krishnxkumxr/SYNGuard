"""
attacks.py

Cyber-attack simulators for the GNSS measurement stream, matching the
attack model used in the base paper (Section IV).

Each function takes a clean measurement array and an attack window
[start, end) and returns a *new* corrupted array (input is never modified
in place).
"""

import numpy as np


def simulate_dos(measurement, start, end):
    """
    Denial of Service / GNSS blockage.
    All measurements during the window become unavailable (NaN).
    The EKF must treat NaN as "no GNSS measurement this epoch".
    """
    attacked = measurement.copy().astype(float)
    attacked[start:end] = np.nan
    return attacked


def simulate_jamming(measurement, start, end, extra_std=1000.0, rng=None):
    """
    Jamming: reduces GNSS receiver accuracy by adding extra broadband noise
    on top of the normal measurement noise, only during the attack window.
    """
    rng = rng or np.random.default_rng()
    attacked = measurement.copy().astype(float)
    window_len = end - start
    jam_noise = rng.normal(0.0, extra_std, window_len)
    attacked[start:end] = attacked[start:end] + jam_noise
    return attacked


def simulate_spoofing_step(measurement, start, end, offset=1000.0):
    """
    Spoofing (abrupt): injects a constant fake offset into the GNSS clock
    bias measurement during the attack window (simulates a sudden fake
    signal takeover).
    """
    attacked = measurement.copy().astype(float)
    attacked[start:end] = attacked[start:end] + offset
    return attacked


def simulate_spoofing_ramp(measurement, start, end, slope=10.0):
    """
    Spoofing (slow-changing): injects a linearly increasing fake bias
    during the attack window (simulates a stealthy, gradually drifting
    spoofed signal that is harder to detect than a step).
    """
    attacked = measurement.copy().astype(float)
    window_len = end - start
    ramp = slope * np.arange(window_len)
    attacked[start:end] = attacked[start:end] + ramp
    return attacked

def simulate_replay(measurement, start, end, replay_delay=100, rng=None):
    """
    Replay attack: replays an earlier segment of the GNSS signal.
    During [start, end) the attacker transmits a recording made
    `replay_delay` epochs earlier, so the victim sees stale clock data.
    Adds small replay noise (std=10 ns) to simulate recording imperfection.
    """
    rng = rng or np.random.default_rng()
    attacked = measurement.copy().astype(float)
    
    source_start = max(0, start - replay_delay)
    source_end = source_start + (end - start)
    if source_end > len(measurement):
        source_end = len(measurement)
        
    length = min(end - start, source_end - source_start)
    noise = rng.normal(0.0, 10.0, length)
    attacked[start:start+length] = measurement[source_start:source_start+length] + noise
    return attacked


def simulate_coordinated_spoofing(measurement, start, end, n_satellites=4, seed=42):
    """
    Coordinated multi-satellite spoofing: simultaneously shifts
    measurements from multiple simulated satellites by correlated offsets
    that grow linearly (ramp) but with per-satellite phase jitter,
    making it harder to detect via single-satellite checks.
    Returns a dict: {sat_id: corrupted_array} for sat_id in range(n_satellites)
    Also returns the combined (mean across satellites) measurement as a 1-D array.
    Signature: (measurement, start, end, n_satellites=4, seed=42)
              -> (combined_array, per_sat_dict)
    """
    rng = np.random.default_rng(seed)
    per_sat_dict = {}
    combined_array = np.zeros_like(measurement, dtype=float)
    
    window_len = end - start
    ramp = 10.0 * np.arange(window_len)
    
    for i in range(n_satellites):
        attacked = measurement.copy().astype(float)
        jitter = rng.normal(0.0, 5.0, window_len)
        attacked[start:end] = attacked[start:end] + ramp + jitter
        per_sat_dict[i] = attacked
        combined_array += attacked
        
    combined_array /= n_satellites
    return combined_array, per_sat_dict

ATTACK_REGISTRY = {
    "none": lambda m, s, e: m.copy(),
    "dos": simulate_dos,
    "jamming": simulate_jamming,
    "spoofing_step": simulate_spoofing_step,
    "spoofing_ramp": simulate_spoofing_ramp,
    "replay": simulate_replay,
    "coordinated_spoofing": simulate_coordinated_spoofing,
}
