"""
leo_sim.py

LEO Satellite Constellation Simulator
Simulates a small LEO constellation for time-difference-of-arrival positioning.
"""

import numpy as np

EARTH_RADIUS_KM = 6371.0
SPEED_OF_LIGHT_KM_S = 299792.458
GM = 398600.4418 # km^3/s^2
OMEGA_EARTH = 7.2921150e-5 # rad/s


def latlon_to_ecef(lat_deg: float, lon_deg: float, alt_km: float = 0.0) -> np.ndarray:
    """Convert geodetic latitude, longitude (degrees), and altitude (km) to ECEF (km)."""
    lat_rad = np.radians(lat_deg)
    lon_rad = np.radians(lon_deg)
    r = EARTH_RADIUS_KM + alt_km
    x = r * np.cos(lat_rad) * np.cos(lon_rad)
    y = r * np.cos(lat_rad) * np.sin(lon_rad)
    z = r * np.sin(lat_rad)
    return np.array([x, y, z])

class LEOSatellite:
    """
    Single LEO satellite with circular orbit.
    Provides ECEF position at any epoch and simulated range measurement
    to a target on the ground.
    """
    def __init__(self, sat_id: int, altitude_km=550.0,
                 inclination_deg=53.0, raan_deg=0.0,
                 true_anomaly_deg=0.0, clock_bias_ns=0.0,
                 clock_drift_ns_s=0.0):
        self.sat_id = sat_id
        self.altitude_km = altitude_km
        self.inclination_deg = inclination_deg
        self.raan_deg = raan_deg
        self.true_anomaly_deg = true_anomaly_deg
        self.clock_bias_ns = clock_bias_ns
        self.clock_drift_ns_s = clock_drift_ns_s
        
        self.r = EARTH_RADIUS_KM + altitude_km
        self.n = np.sqrt(GM / (self.r**3)) # mean motion rad/s

    def position_ecef(self, t_s: float) -> np.ndarray:
        """Calculate ECEF position in km at time t_s."""
        # Mean anomaly = true anomaly for circular orbit
        M = np.radians(self.true_anomaly_deg) + self.n * t_s
        
        # Position in orbital plane
        x_orb = self.r * np.cos(M)
        y_orb = self.r * np.sin(M)
        
        # Rotate by inclination
        i = np.radians(self.inclination_deg)
        x_node = x_orb
        y_node = y_orb * np.cos(i)
        z_node = y_orb * np.sin(i)
        
        # Rotate by RAAN and Earth rotation
        omega = np.radians(self.raan_deg) - OMEGA_EARTH * t_s
        
        x_ecef = x_node * np.cos(omega) - y_node * np.sin(omega)
        y_ecef = x_node * np.sin(omega) + y_node * np.cos(omega)
        z_ecef = z_node
        
        return np.array([x_ecef, y_ecef, z_ecef])

    def range_to(self, target_ecef_km: np.ndarray, t_s: float) -> float:
        """True geometric range to target in km."""
        pos = self.position_ecef(t_s)
        return np.linalg.norm(pos - target_ecef_km)

    def pseudorange_measurement(self, target_ecef_km, t_s,
                                 noise_std_m=3.0, rng=None) -> float:
        """Simulate pseudorange measurement in meters."""
        if rng is None:
            rng = np.random.default_rng()
            
        true_range_km = self.range_to(target_ecef_km, t_s)
        
        # Add clock bias effects
        dt_s = (self.clock_bias_ns + self.clock_drift_ns_s * t_s) * 1e-9
        
        # Pseudorange in meters
        pr_m = true_range_km * 1000.0 + dt_s * SPEED_OF_LIGHT_KM_S * 1000.0
        
        # Add noise
        pr_m += rng.normal(0, noise_std_m)
        return pr_m

class LEOConstellation:
    """
    A constellation of N LEO satellites evenly spread in RAAN.
    Provides multi-satellite range measurements to a ground target.
    """
    def __init__(self, n_sats=6, altitude_km=550.0, inclination_deg=53.0,
                 clock_bias_ns=0.0, seed=None):
        self.n_sats = n_sats
        self.sats = []
        
        rng = np.random.default_rng(seed)
        
        for i in range(n_sats):
            raan = (360.0 / n_sats) * i
            true_anom = rng.uniform(0, 360)
            bias = clock_bias_ns + rng.normal(0, 10.0)
            
            sat = LEOSatellite(sat_id=i, altitude_km=altitude_km,
                               inclination_deg=inclination_deg,
                               raan_deg=raan, true_anomaly_deg=true_anom,
                               clock_bias_ns=bias)
            self.sats.append(sat)

    def positions_ecef(self, t_s: float) -> np.ndarray:
        """Get (N, 3) ECEF positions in km."""
        return np.array([sat.position_ecef(t_s) for sat in self.sats])

    def pseudoranges(self, target_ecef_km, t_s, noise_std_m=3.0) -> np.ndarray:
        """Get (N,) pseudoranges in meters."""
        rng = np.random.default_rng(int(t_s * 1000) % (2**32 - 1)) # deterministic but changing
        return np.array([sat.pseudorange_measurement(target_ecef_km, t_s, noise_std_m, rng)
                         for sat in self.sats])

    def visible_satellites(self, target_ecef_km, t_s,
                            min_elevation_deg=5.0) -> list[int]:
        """Indices of satellites visible from target above min elevation."""
        visible = []
        target_norm = np.linalg.norm(target_ecef_km)
        if target_norm == 0:
            return list(range(self.n_sats))
            
        up_vec = target_ecef_km / target_norm
        
        for i, sat in enumerate(self.sats):
            sat_pos = sat.position_ecef(t_s)
            sat_vec = sat_pos - target_ecef_km
            sat_norm = np.linalg.norm(sat_vec)
            
            if sat_norm == 0:
                continue
                
            sat_vec_dir = sat_vec / sat_norm
            sin_el = np.dot(up_vec, sat_vec_dir)
            elevation_deg = np.degrees(np.arcsin(sin_el))
            
            if elevation_deg >= min_elevation_deg:
                visible.append(i)
                
        return visible

if __name__ == '__main__':
    print("Testing leo_sim.py")
    target = np.array([EARTH_RADIUS_KM, 0.0, 0.0])
    const = LEOConstellation(n_sats=6, seed=42)
    t = 0.0
    pos = const.positions_ecef(t)
    pr = const.pseudoranges(target, t)
    vis = const.visible_satellites(target, t)
    print(f"Positions shape: {pos.shape}")
    print(f"Pseudoranges shape: {pr.shape}")
    print(f"Visible sats: {vis}")
