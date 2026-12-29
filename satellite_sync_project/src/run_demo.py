"""
run_demo.py

End-to-end demo: generates synthetic clock data, simulates an attack,
runs the EKF twice (integrity checks OFF vs ON), and plots + prints
RMS error comparison. This validates the whole pipeline before moving
to real IGS station data.

Run with:  python run_demo.py
"""

import numpy as np
import matplotlib.pyplot as plt

from clock_model import ClockModel
from ekf import SyncEKF
from data_gen import generate_ground_truth, generate_gnss_measurement, generate_ptp_measurement
from attacks import ATTACK_REGISTRY

RESULTS_DIR = "../results"


def run_ekf_over_series(z_gnss_series, z_ptp_series, integrity_enabled):
    cm = ClockModel(tau=1.0, sigma1=2e-13, sigma2=1e-12)
    ekf = SyncEKF(cm, sigma_gnss=30.0, sigma_ptp=500.0,
                  k_G=2.5, k_N=2.5, k_c=2.5,
                  integrity_enabled=integrity_enabled)

    bias_estimates = np.zeros(len(z_gnss_series))
    for k in range(len(z_gnss_series)):
        b, d, alarms = ekf.step(z_gnss_series[k], z_ptp_series[k])
        bias_estimates[k] = b
    return bias_estimates, ekf.alarm_log


def rms_error(estimate, truth, start=None, end=None):
    if start is not None:
        estimate = estimate[start:end]
        truth = truth[start:end]
    return np.sqrt(np.mean((estimate - truth) ** 2))


def main(attack_name="spoofing_ramp", attack_kwargs=None, attack_start=500, attack_end=600):
    attack_kwargs = attack_kwargs or {}

    # ---- 1. synthetic ground truth + clean measurements ----
    t, true_bias = generate_ground_truth(n_epochs=1000)
    z_gnss_clean = generate_gnss_measurement(true_bias, sigma_gnss=30.0)
    z_ptp = generate_ptp_measurement(true_bias, sigma_ptp=500.0, rho=0.9)

    # ---- 2. apply the chosen attack to the GNSS stream only ----
    attack_fn = ATTACK_REGISTRY[attack_name]
    z_gnss_attacked = attack_fn(z_gnss_clean, attack_start, attack_end, **attack_kwargs)

    # ---- 3. run EKF WITHOUT integrity checks (vulnerable baseline) ----
    est_no_integrity, _ = run_ekf_over_series(z_gnss_attacked, z_ptp, integrity_enabled=False)

    # ---- 4. run EKF WITH integrity checks (protected) ----
    est_with_integrity, alarm_log = run_ekf_over_series(z_gnss_attacked, z_ptp, integrity_enabled=True)

    # ---- 5. metrics ----
    rms_nominal = rms_error(est_with_integrity, true_bias, 0, attack_start)
    rms_attack_no_integrity = rms_error(est_no_integrity, true_bias, attack_start, attack_end)
    rms_attack_with_integrity = rms_error(est_with_integrity, true_bias, attack_start, attack_end)
    rms_recovery_no_integrity = rms_error(est_no_integrity, true_bias, attack_end, attack_end + 100)
    rms_recovery_with_integrity = rms_error(est_with_integrity, true_bias, attack_end, attack_end + 100)

    n_alarms = sum(1 for a in alarm_log[attack_start:attack_end] if a["gnss_fail"])

    print(f"--- Attack: {attack_name} {attack_kwargs} ---")
    print(f"Nominal RMS (pre-attack, with integrity):        {rms_nominal:8.2f} ns")
    print(f"During-attack RMS, NO integrity checks:          {rms_attack_no_integrity:8.2f} ns")
    print(f"During-attack RMS, WITH integrity checks:        {rms_attack_with_integrity:8.2f} ns")
    print(f"Post-attack RMS, NO integrity checks:             {rms_recovery_no_integrity:8.2f} ns")
    print(f"Post-attack RMS, WITH integrity checks:           {rms_recovery_with_integrity:8.2f} ns")
    print(f"GNSS alarms raised during attack window:         {n_alarms} / {attack_end - attack_start} epochs")

    # ---- 6. plot ----
    plt.figure(figsize=(11, 5))
    plt.plot(t, true_bias, label="Ground truth clock bias", color="black", linewidth=1)
    plt.plot(t, est_no_integrity, label="EKF estimate (integrity checks OFF)", color="red", alpha=0.8)
    plt.plot(t, est_with_integrity, label="EKF estimate (integrity checks ON)", color="green", alpha=0.8)
    plt.axvspan(attack_start, attack_end, color="orange", alpha=0.15, label="Attack window")
    plt.title(f"EKF Clock Bias Estimate under {attack_name.replace('_', ' ').title()} Attack")
    plt.xlabel("Epoch")
    plt.ylabel("Clock bias (ns)")
    plt.legend()
    plt.tight_layout()
    fname = f"{RESULTS_DIR}/demo_{attack_name}.png"
    plt.savefig(fname, dpi=120)
    plt.close()
    print(f"Saved plot: {fname}\n")


if __name__ == "__main__":
    # Run the demo across all four attack types
    main("dos", {}, 500, 600)
    main("jamming", {"extra_std": 1000.0}, 500, 600)
    main("spoofing_step", {"offset": 1000.0}, 500, 600)
    main("spoofing_ramp", {"slope": 10.0}, 500, 600)
