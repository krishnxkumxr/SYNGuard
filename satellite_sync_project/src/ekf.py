"""
ekf.py

Extended Kalman Filter for satellite clock synchronization, fusing GNSS
and PTP measurements, with the three integrity checks from Algorithm 1
of the base paper:

    a) GNSS Check          -> exclude GNSS measurement if it fails
    b) PTP/Integrity Check -> exclude PTP measurement if it fails
    c) Conformance Check   -> flag mismatch if GNSS and PTP disagree

Measurement model:
    z_GNSS = x1 + noise_GNSS      (GNSS measures clock bias directly)
    z_PTP  = x1 + noise_PTP       (PTP measures clock bias via ISL)

    H = [[1, 0],
         [1, 0]]   (both measurements observe the bias state x1)
"""

import numpy as np
from clock_model import ClockModel


class SyncEKF:
    def __init__(self, clock_model: ClockModel,
                 sigma_gnss=30.0, sigma_ptp=500.0,
                 k_G=2.5, k_N=2.5, k_c=2.5,
                 integrity_enabled=True):
        """
        clock_model : ClockModel instance (provides F, Q, prediction)
        sigma_gnss  : GNSS measurement noise std dev (ns)
        sigma_ptp   : PTP/ISL measurement noise std dev (ns)
        k_G, k_N, k_c : detection thresholds (in units of sigma) for the
                        GNSS check, PTP check, and conformance check
        integrity_enabled : if False, all checks are skipped (baseline
                        EKF with no attack detection -- useful for
                        before/after comparison)
        """
        self.cm = clock_model
        self.R_gnss = sigma_gnss ** 2
        self.R_ptp = sigma_ptp ** 2
        self.k_G = k_G
        self.k_N = k_N
        self.k_c = k_c
        self.integrity_enabled = integrity_enabled

        # state: [bias, drift]
        self.x = np.array([0.0, 0.0])
        self.P = np.eye(2) * 1e6  # start with large uncertainty

        # log of alarms raised, for later analysis / plotting
        self.alarm_log = []

    def step(self, z_gnss, z_ptp):
        """
        Run one full predict+update cycle.

        z_gnss, z_ptp : scalar measurements for this epoch, or np.nan if
                        that measurement is unavailable (e.g. during DoS).

        Returns: (bias_estimate, drift_estimate, alarms_dict)
        """
        # ---------- 1. Prediction ----------
        x_pred, P_pred = self.cm.predict(self.x, self.P)

        # ---------- build measurement vector/model for available data ----------
        rows_H = []
        rows_z = []
        rows_R = []
        used_labels = []

        gnss_available = not np.isnan(z_gnss)
        ptp_available = not np.isnan(z_ptp)

        alarms = {"gnss_fail": False, "ptp_fail": False, "conformance_fail": False}

        # Precompute innovations for checks (only if the raw measurement exists)
        innov_gnss = z_gnss - x_pred[0] if gnss_available else None
        innov_ptp = z_ptp - x_pred[0] if ptp_available else None

        # S for each individual measurement (H P H^T + R), used for thresholding
        S_gnss = P_pred[0, 0] + self.R_gnss
        S_ptp = P_pred[0, 0] + self.R_ptp

        gnss_pass = gnss_available
        ptp_pass = ptp_available

        if self.integrity_enabled:
            # a) GNSS Innovation Check
            if gnss_available and abs(innov_gnss) >= self.k_G * np.sqrt(S_gnss):
                alarms["gnss_fail"] = True
                gnss_pass = False

            # b) PTP Innovation Check
            if ptp_available and abs(innov_ptp) >= self.k_N * np.sqrt(S_ptp):
                alarms["ptp_fail"] = True
                ptp_pass = False

            # c) Conformance Check (only meaningful if both are available)
            if gnss_available and ptp_available:
                if abs(z_gnss - z_ptp) >= self.k_c * np.sqrt(self.R_gnss + self.R_ptp):
                    alarms["conformance_fail"] = True
                    # Conformance failure alone doesn't force exclusion in the
                    # base algorithm (a/b already handle exclusion) -- it is
                    # logged as an extra red flag for monitoring/analysis.

        # ---------- assemble validated measurement set ----------
        if gnss_pass:
            rows_H.append([1.0, 0.0])
            rows_z.append(z_gnss)
            rows_R.append(self.R_gnss)
            used_labels.append("gnss")
        if ptp_pass:
            rows_H.append([1.0, 0.0])
            rows_z.append(z_ptp)
            rows_R.append(self.R_ptp)
            used_labels.append("ptp")

        if len(rows_z) == 0:
            # No trustworthy measurement this epoch -> pure prediction (coast)
            self.x, self.P = x_pred, P_pred
            self.alarm_log.append(alarms)
            return self.x[0], self.x[1], alarms

        H = np.array(rows_H)
        z = np.array(rows_z)
        R = np.diag(rows_R)

        # ---------- 2. Innovation & covariance (multi-measurement) ----------
        y = z - H @ x_pred                       # innovation vector
        S = H @ P_pred @ H.T + R                 # innovation covariance

        # ---------- 3. Update (Kalman gain) ----------
        K = P_pred @ H.T @ np.linalg.inv(S)
        x_upd = x_pred + K @ y
        P_upd = (np.eye(2) - K @ H) @ P_pred

        self.x, self.P = x_upd, P_upd
        self.alarm_log.append(alarms)
        return self.x[0], self.x[1], alarms
