import numpy as np
from clock_model import ClockModel
from ekf import SyncEKF

class SyncUKF:
    """
    Unscented Kalman Filter for satellite clock synchronization.
    Complement to SyncEKF using the Merwe scaled sigma-point algorithm.
    """
    def __init__(self, clock_model, sigma_gnss=30.0, sigma_ptp=500.0,
                 k_G=2.5, k_N=2.5, k_c=2.5, integrity_enabled=True,
                 alpha=1e-3, beta=2.0, kappa=0.0):
        """
        Initialize the UKF.
        """
        self.cm = clock_model
        self.R_gnss = sigma_gnss ** 2
        self.R_ptp = sigma_ptp ** 2
        self.k_G = k_G
        self.k_N = k_N
        self.k_c = k_c
        self.integrity_enabled = integrity_enabled
        
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa
        
        self.x = np.array([0.0, 0.0])
        self.P = np.eye(2) * 1e6
        self.alarm_log = []
        
        n = 2
        self.lambda_ = alpha**2 * (n + kappa) - n
        self.Wm = np.zeros(2*n + 1)
        self.Wc = np.zeros(2*n + 1)
        
        self.Wm[0] = self.lambda_ / (n + self.lambda_)
        self.Wc[0] = self.lambda_ / (n + self.lambda_) + (1 - alpha**2 + beta)
        for i in range(1, 2*n + 1):
            val = 1.0 / (2 * (n + self.lambda_))
            self.Wm[i] = val
            self.Wc[i] = val

    def _get_sigma_points(self, x, P):
        """Generate sigma points."""
        n = len(x)
        # Add a small epsilon to diagonal for numerical stability if needed
        U = np.linalg.cholesky((n + self.lambda_) * P + np.eye(n)*1e-8)
        sigmas = np.zeros((2*n + 1, n))
        sigmas[0] = x
        for k in range(n):
            sigmas[k + 1] = x + U[k]
            sigmas[n + k + 1] = x - U[k]
        return sigmas

    def step(self, z_gnss, z_ptp) -> tuple[float, float, dict]:
        """
        Run one full predict+update cycle of the UKF.
        """
        # --- Prediction ---
        sigmas = self._get_sigma_points(self.x, self.P)
        sigmas_pred = np.zeros_like(sigmas)
        for i in range(len(sigmas)):
            # x_pred = F x + B_tau m
            x_p, _ = self.cm.predict(sigmas[i], np.zeros((2,2)))
            sigmas_pred[i] = x_p
            
        x_pred = np.zeros(2)
        for i in range(len(sigmas)):
            x_pred += self.Wm[i] * sigmas_pred[i]
            
        P_pred = np.zeros((2, 2))
        for i in range(len(sigmas)):
            y = sigmas_pred[i] - x_pred
            P_pred += self.Wc[i] * np.outer(y, y)
        P_pred += self.cm.Q()
        
        # --- Integrity Checks ---
        gnss_available = not np.isnan(z_gnss)
        ptp_available = not np.isnan(z_ptp)
        
        alarms = {"gnss_fail": False, "ptp_fail": False, "conformance_fail": False}
        
        innov_gnss = z_gnss - x_pred[0] if gnss_available else None
        innov_ptp = z_ptp - x_pred[0] if ptp_available else None
        
        S_gnss = P_pred[0, 0] + self.R_gnss
        S_ptp = P_pred[0, 0] + self.R_ptp
        
        gnss_pass = gnss_available
        ptp_pass = ptp_available
        
        if self.integrity_enabled:
            if gnss_available and abs(innov_gnss) >= self.k_G * np.sqrt(S_gnss):
                alarms["gnss_fail"] = True
                gnss_pass = False
            if ptp_available and abs(innov_ptp) >= self.k_N * np.sqrt(S_ptp):
                alarms["ptp_fail"] = True
                ptp_pass = False
            if gnss_available and ptp_available:
                if abs(z_gnss - z_ptp) >= self.k_c * np.sqrt(self.R_gnss + self.R_ptp):
                    alarms["conformance_fail"] = True
                    
        # --- Validated Measurement Set ---
        rows_H = []
        rows_z = []
        rows_R = []
        if gnss_pass:
            rows_H.append([1.0, 0.0])
            rows_z.append(z_gnss)
            rows_R.append(self.R_gnss)
        if ptp_pass:
            rows_H.append([1.0, 0.0])
            rows_z.append(z_ptp)
            rows_R.append(self.R_ptp)
            
        if len(rows_z) == 0:
            self.x, self.P = x_pred, P_pred
            self.alarm_log.append(alarms)
            return self.x[0], self.x[1], alarms
            
        H = np.array(rows_H)
        z = np.array(rows_z)
        R = np.diag(rows_R)
        
        # --- Update ---
        sigmas_z = np.zeros((len(sigmas), len(rows_z)))
        for i in range(len(sigmas)):
            sigmas_z[i] = H @ sigmas_pred[i]
            
        z_pred = np.zeros(len(rows_z))
        for i in range(len(sigmas)):
            z_pred += self.Wm[i] * sigmas_z[i]
            
        S = np.zeros((len(rows_z), len(rows_z)))
        for i in range(len(sigmas)):
            y = sigmas_z[i] - z_pred
            S += self.Wc[i] * np.outer(y, y)
        S += R
        
        Pxz = np.zeros((2, len(rows_z)))
        for i in range(len(sigmas)):
            dx = sigmas_pred[i] - x_pred
            dz = sigmas_z[i] - z_pred
            Pxz += self.Wc[i] * np.outer(dx, dz)
            
        K = Pxz @ np.linalg.inv(S)
        self.x = x_pred + K @ (z - z_pred)
        self.P = P_pred - K @ S @ K.T
        
        self.alarm_log.append(alarms)
        return self.x[0], self.x[1], alarms

def compare_ekf_ukf(z_gnss_series, z_ptp_series, clock_model, **kwargs) -> dict:
    """
    Compare EKF and UKF performance over a series of measurements.
    """
    ekf = SyncEKF(clock_model, **kwargs)
    ukf = SyncUKF(clock_model, **kwargs)
    
    ekf_bias = []
    ukf_bias = []
    ekf_drift = []
    ukf_drift = []
    ekf_alarms = []
    ukf_alarms = []
    
    for z_g, z_p in zip(z_gnss_series, z_ptp_series):
        eb, ed, ea = ekf.step(z_g, z_p)
        ub, ud, ua = ukf.step(z_g, z_p)
        
        ekf_bias.append(eb)
        ukf_bias.append(ub)
        ekf_drift.append(ed)
        ukf_drift.append(ud)
        ekf_alarms.append(ea)
        ukf_alarms.append(ua)
        
    return {
        "ekf_bias": np.array(ekf_bias),
        "ukf_bias": np.array(ukf_bias),
        "ekf_drift": np.array(ekf_drift),
        "ukf_drift": np.array(ukf_drift),
        "ekf_alarms": ekf_alarms,
        "ukf_alarms": ukf_alarms
    }

if __name__ == '__main__':
    # Smoke test
    cm = ClockModel()
    z_gnss = np.random.randn(10) * 30.0
    z_ptp = np.random.randn(10) * 500.0
    
    res = compare_ekf_ukf(z_gnss, z_ptp, cm)
    print("EKF Bias:", res["ekf_bias"][-1])
    print("UKF Bias:", res["ukf_bias"][-1])
    print("Smoke test passed.")
