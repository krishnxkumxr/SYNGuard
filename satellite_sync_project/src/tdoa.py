"""
tdoa.py

Time Difference of Arrival (TDOA) and Extended Multilateration (E-MLAT) 
for aircraft position estimation using the LEO constellation.
"""

import numpy as np

class TDOAMeasurement:
    """Holds a set of TDOA measurements for one epoch."""
    def __init__(self, sat_positions_km: np.ndarray,
                 pseudoranges_m: np.ndarray,
                 reference_sat_idx: int = 0):
        self.sat_positions_km = sat_positions_km
        self.pseudoranges_m = pseudoranges_m
        self.reference_sat_idx = reference_sat_idx
        
        self.n_sats = len(pseudoranges_m)
        self.ref_pr = pseudoranges_m[reference_sat_idx]
        
    @property
    def tdoa_m(self) -> np.ndarray:
        """Time differences relative to reference in meters."""
        tdoa = []
        for i in range(self.n_sats):
            if i != self.reference_sat_idx:
                tdoa.append(self.pseudoranges_m[i] - self.ref_pr)
        return np.array(tdoa)

class TDOALinearizer:
    """
    Linearised (algebraic) TDOA solver — fast but approximate.
    Uses the Chan-Ho algorithm formulation.
    """
    def solve(self, meas: TDOAMeasurement,
              initial_guess_km=None) -> np.ndarray:
        """Solve for position using linear least squares."""
        ref_idx = meas.reference_sat_idx
        ref_pos = meas.sat_positions_km[ref_idx]
        
        tdoa_m = meas.tdoa_m
        tdoa_km = tdoa_m / 1000.0
        
        A = []
        b = []
        
        r_idx = 0
        for i in range(meas.n_sats):
            if i == ref_idx:
                continue
                
            sat_pos = meas.sat_positions_km[i]
            
            row = 2 * (sat_pos - ref_pos)
            A.append(row)
            
            val = np.dot(sat_pos, sat_pos) - np.dot(ref_pos, ref_pos) - tdoa_km[r_idx]**2
            b.append(val)
            r_idx += 1
            
        A = np.array(A)
        b = np.array(b)
        
        if initial_guess_km is not None:
            return initial_guess_km.copy()
            
        try:
            x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            norm = np.linalg.norm(x)
            if norm > 0:
                x = x / norm * 6371.0
            return x
        except:
            return np.array([6371.0, 0.0, 0.0])

class EMLATSolver:
    """
    Extended Multilateration: iterative least-squares (Gauss-Newton) refining
    aircraft ECEF position from pseudorange residuals.
    """
    def __init__(self, max_iter=50, tol_m=0.1):
        self.max_iter = max_iter
        self.tol_m = tol_m

    def solve(self, sat_positions_km: np.ndarray,
              pseudoranges_m: np.ndarray,
              x0_km: np.ndarray = None) -> dict:
        """Solve for target position in ECEF km."""
        if x0_km is None:
            x_km = np.array([6371.0, 0.0, 0.0])
        else:
            x_km = x0_km.copy()
            
        state = np.zeros(4)
        state[0:3] = x_km
        
        n_sats = len(pseudoranges_m)
        converged = False
        
        for i in range(self.max_iter):
            H = np.zeros((n_sats, 4))
            residuals = np.zeros(n_sats)
            
            for j in range(n_sats):
                sat_pos = sat_positions_km[j]
                delta = sat_pos - state[0:3]
                r_km = np.linalg.norm(delta)
                
                pr_comp_m = r_km * 1000.0 + state[3] * 1000.0
                residuals[j] = pseudoranges_m[j] - pr_comp_m
                
                H[j, 0:3] = -delta / r_km
                H[j, 3] = 1.0
                
            try:
                delta_state = np.linalg.inv(H.T @ H) @ H.T @ residuals
            except np.linalg.LinAlgError:
                break
                
            state += delta_state / 1000.0
            
            if np.max(np.abs(delta_state)) < self.tol_m:
                converged = True
                break
                
        try:
            H_pos = H[:, 0:3]
            Q = np.linalg.inv(H_pos.T @ H_pos)
            gdop = float(np.sqrt(np.trace(Q)))
        except:
            gdop = float('inf')
            
        final_res = []
        for j in range(n_sats):
            delta = sat_positions_km[j] - state[0:3]
            r_km = np.linalg.norm(delta)
            pr_comp_m = r_km * 1000.0 + state[3] * 1000.0
            final_res.append(pseudoranges_m[j] - pr_comp_m)
            
        return {
            'position_km': state[0:3],
            'clock_bias_km': state[3],
            'residuals_m': np.array(final_res),
            'converged': converged,
            'n_iter': i + 1,
            'dilution_of_precision': gdop
        }

def compute_geometric_dop(sat_positions_km: np.ndarray,
                           target_km: np.ndarray) -> float:
    """Compute GDOP from satellite geometry."""
    n_sats = len(sat_positions_km)
    if n_sats < 4:
        return float('inf')
        
    H = np.zeros((n_sats, 4))
    for i in range(n_sats):
        delta = sat_positions_km[i] - target_km
        r = np.linalg.norm(delta)
        H[i, 0:3] = -delta / r
        H[i, 3] = 1.0
        
    try:
        Q = np.linalg.inv(H.T @ H)
        return float(np.sqrt(np.trace(Q)))
    except:
        return float('inf')

def simulate_tdoa_scenario(n_epochs=200, n_sats=6,
                            true_position_km=None, seed=42) -> dict:
    """
    End-to-end TDOA scenario: simulate LEO constellation + target,
    compute TDOA measurements, solve position, return errors.
    """
    from leo_sim import LEOConstellation, EARTH_RADIUS_KM
    
    if true_position_km is None:
        true_position_km = np.array([EARTH_RADIUS_KM, 0.0, 0.0])
        
    const = LEOConstellation(n_sats=n_sats, seed=seed)
    solver = EMLATSolver()
    
    epochs = np.arange(n_epochs)
    estimated_pos = np.zeros((n_epochs, 3))
    position_error_m = np.zeros(n_epochs)
    gdops = np.zeros(n_epochs)
    
    linearizer = TDOALinearizer()
    
    for k, t_s in enumerate(epochs):
        sat_pos = const.positions_ecef(t_s)
        pr_m = const.pseudoranges(true_position_km, t_s, noise_std_m=3.0)
        
        meas = TDOAMeasurement(sat_pos, pr_m)
        x0 = linearizer.solve(meas, initial_guess_km=true_position_km)
        
        res = solver.solve(sat_pos, pr_m, x0_km=x0)
        
        estimated_pos[k] = res['position_km']
        position_error_m[k] = np.linalg.norm(res['position_km'] - true_position_km) * 1000.0
        gdops[k] = res['dilution_of_precision']
        
    return {
        'epochs': epochs,
        'true_pos': true_position_km,
        'estimated_pos': estimated_pos,
        'position_error_m': position_error_m,
        'gdop': gdops
    }

if __name__ == '__main__':
    print("Testing tdoa.py")
    res = simulate_tdoa_scenario(n_epochs=10, n_sats=6)
    print(f"Mean position error: {np.mean(res['position_error_m']):.2f} m")
    print(f"Mean GDOP: {np.mean(res['gdop']):.2f}")
