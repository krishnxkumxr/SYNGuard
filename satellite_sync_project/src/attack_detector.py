"""
attack_detector.py

A standalone attack detection module with multiple detection algorithms
for the satellite sync project.
"""

import numpy as np

class GLRTDetector:
    """
    Generalized Likelihood Ratio Test detector.
    Maintains a sliding window of EKF innovations and tests for a
    mean shift (indicative of spoofing/jamming).
    """
    def __init__(self, window=20, threshold=15.0):
        self.window = window
        self.threshold = threshold
        self.innovations = []

    def update(self, innovation: float) -> dict:
        self.innovations.append(innovation)
        if len(self.innovations) > self.window:
            self.innovations.pop(0)

        statistic = 0.0
        detected = False
        if len(self.innovations) == self.window:
            mean_innov = np.mean(self.innovations)
            std_innov = np.std(self.innovations)
            if std_innov > 1e-9:
                statistic = abs(mean_innov) / std_innov * np.sqrt(self.window)
                if statistic > self.threshold:
                    detected = True

        return {"detected": detected, "statistic": statistic}

class CUSUMDetector:
    """
    Cumulative Sum (CUSUM) change-point detector on EKF innovations.
    Detects persistent bias in the innovation sequence.
    """
    def __init__(self, k=5.0, h=20.0):
        self.k = k
        self.h = h
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0

    def update(self, innovation: float) -> dict:
        self.cusum_pos = max(0, self.cusum_pos + innovation - self.k)
        self.cusum_neg = max(0, self.cusum_neg - innovation - self.k)

        detected = (self.cusum_pos > self.h) or (self.cusum_neg > self.h)
        return {
            "detected": detected, 
            "cusum_pos": self.cusum_pos, 
            "cusum_neg": self.cusum_neg
        }

    def reset(self):
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0

class ConsistencyChecker:
    """
    Cross-checks EKF bias estimate against raw GNSS and PTP measurements.
    Flags if the discrepancy pattern is consistent with a known attack signature.
    """
    def __init__(self, sigma_gnss=30.0, sigma_ptp=500.0, n_sigma=3.0):
        self.sigma_gnss = sigma_gnss
        self.sigma_ptp = sigma_ptp
        self.n_sigma = n_sigma

    def check(self, bias_est, z_gnss, z_ptp) -> dict:
        gnss_outlier = False
        ptp_outlier = False
        conformance_fail = False
        suspected_attack_type = 'none'

        if not np.isnan(z_gnss):
            gnss_diff = abs(z_gnss - bias_est)
            if gnss_diff > self.n_sigma * self.sigma_gnss:
                gnss_outlier = True

        if not np.isnan(z_ptp):
            ptp_diff = abs(z_ptp - bias_est)
            if ptp_diff > self.n_sigma * self.sigma_ptp:
                ptp_outlier = True

        if not np.isnan(z_gnss) and not np.isnan(z_ptp):
            if abs(z_gnss - z_ptp) > self.n_sigma * np.sqrt(self.sigma_gnss**2 + self.sigma_ptp**2):
                conformance_fail = True

        if np.isnan(z_gnss):
            suspected_attack_type = 'dos'
        elif gnss_outlier and conformance_fail:
            suspected_attack_type = 'spoofing'
        # Could distinguish replay or jamming based on statistics, but keeping simple.

        return {
            "gnss_outlier": gnss_outlier,
            "ptp_outlier": ptp_outlier,
            "conformance_fail": conformance_fail,
            "suspected_attack_type": suspected_attack_type
        }

class AttackDetectionPipeline:
    """
    Combines GLRT + CUSUM + ConsistencyChecker into one unified pipeline.
    Call .step(bias_est, innovation_gnss, z_gnss, z_ptp) each epoch.
    Returns a consolidated detection report dict.
    """
    def __init__(self, glrt_window=20, glrt_thresh=15.0, cusum_k=5.0, cusum_h=20.0, sigma_gnss=30.0, sigma_ptp=500.0):
        self.glrt = GLRTDetector(window=glrt_window, threshold=glrt_thresh)
        self.cusum = CUSUMDetector(k=cusum_k, h=cusum_h)
        self.consistency = ConsistencyChecker(sigma_gnss=sigma_gnss, sigma_ptp=sigma_ptp)
        self.alarms_raised = 0
        self.total_steps = 0
        
    def step(self, bias_est, innovation_gnss, z_gnss, z_ptp) -> dict:
        self.total_steps += 1
        report = {}
        
        # Run GLRT and CUSUM if there's a valid innovation
        if innovation_gnss is not None and not np.isnan(innovation_gnss):
            glrt_res = self.glrt.update(innovation_gnss)
            cusum_res = self.cusum.update(innovation_gnss)
        else:
            glrt_res = {"detected": False, "statistic": 0.0}
            cusum_res = {"detected": False, "cusum_pos": 0.0, "cusum_neg": 0.0}
            
        consist_res = self.consistency.check(bias_est, z_gnss, z_ptp)
        
        is_attack = (glrt_res["detected"] or 
                     cusum_res["detected"] or 
                     consist_res["suspected_attack_type"] not in ['none', 'dos']) # Treat dos specifically if needed, but here count as attack if raised
                     
        if is_attack or consist_res["suspected_attack_type"] == 'dos':
            self.alarms_raised += 1
            
        report.update(glrt_res)
        report.update(cusum_res)
        report.update(consist_res)
        report["attack_detected"] = is_attack or consist_res["suspected_attack_type"] == 'dos'
        
        return report
        
    def summary(self) -> dict:
        detection_rate = self.alarms_raised / max(1, self.total_steps)
        return {
            "total_alarms": self.alarms_raised,
            "detection_rate": detection_rate,
            "false_alarm_rate_estimate": detection_rate
        }

if __name__ == '__main__':
    from data_gen import generate_ground_truth, generate_gnss_measurement, generate_ptp_measurement
    from attacks import ATTACK_REGISTRY
    from ekf import SyncEKF
    from clock_model import ClockModel

    n_epochs = 300
    t, true_bias = generate_ground_truth(n_epochs=n_epochs)
    z_gnss_clean = generate_gnss_measurement(true_bias)
    z_ptp_clean = generate_ptp_measurement(true_bias)

    attack_types = ['none', 'dos', 'jamming', 'spoofing_step', 'spoofing_ramp', 'replay', 'coordinated_spoofing']
    start_attack = 100
    end_attack = 200

    for atype in attack_types:
        print(f"\\n--- Testing Attack: {atype} ---")
        
        # Attack simulation
        attack_func = ATTACK_REGISTRY[atype]
        if atype == 'coordinated_spoofing':
            combined, per_sat = attack_func(z_gnss_clean, start_attack, end_attack)
            z_gnss_attacked = combined
        else:
            z_gnss_attacked = attack_func(z_gnss_clean, start_attack, end_attack)

        z_ptp_attacked = z_ptp_clean.copy()

        # EKF and Detection Pipeline
        cm = ClockModel()
        ekf = SyncEKF(clock_model=cm, integrity_enabled=False)
        pipeline = AttackDetectionPipeline()
        
        for k in range(n_epochs):
            # We predict manually to get innovation for pipeline, though SyncEKF.step does it internally.
            x_pred, P_pred = ekf.cm.predict(ekf.x, ekf.P)
            z_g = z_gnss_attacked[k]
            z_p = z_ptp_attacked[k]
            
            innov_g = z_g - x_pred[0] if not np.isnan(z_g) else None
            bias_est, drift_est, alarms = ekf.step(z_g, z_p)
            
            report = pipeline.step(bias_est, innov_g, z_g, z_p)

        summary = pipeline.summary()
        print(f"Summary: Alarms={summary['total_alarms']}, Rate={summary['detection_rate']:.3f}")
