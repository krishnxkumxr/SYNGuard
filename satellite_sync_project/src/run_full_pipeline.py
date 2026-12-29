"""
run_full_pipeline.py

Master end-to-end pipeline for the Satellite Clock Synchronisation &
Aircraft-Position-Error study.

Stages
------
1.  Synthetic data generation (ground-truth clock bias + GNSS/PTP measurements)
2.  PTP network simulation (multi-hop ISL, packet loss)
3.  Clock model + EKF and UKF estimation (with/without integrity checks)
4.  Attack simulation (DoS, jamming, spoofing_step, spoofing_ramp,
                       replay, coordinated_spoofing)
5.  Attack detection pipeline (GLRT + CUSUM + ConsistencyChecker)
6.  LEO constellation simulation
7.  TDOA / E-MLAT aircraft-position estimation
8.  Final synchronisation error & position error tables + plots

Run:
    python -X utf8 run_full_pipeline.py
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
SRC_DIR     = Path(__file__).resolve().parent
RESULTS_DIR = SRC_DIR.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(SRC_DIR))

# ---------------------------------------------------------------------------
# Imports (each module is written by its own subagent — soft-import with
# friendly error messages so partial runs still work)
# ---------------------------------------------------------------------------
def _try_import(module_name):
    try:
        mod = __import__(module_name)
        return mod
    except ImportError as e:
        print(f"  [WARN] Could not import '{module_name}': {e}")
        return None

from clock_model import ClockModel
from data_gen    import (generate_ground_truth,
                         generate_gnss_measurement,
                         generate_ptp_measurement)
from ekf         import SyncEKF
from attacks     import ATTACK_REGISTRY

ukf_mod        = _try_import("ukf")
ptp_mod        = _try_import("ptp_sim")
detector_mod   = _try_import("attack_detector")
leo_mod        = _try_import("leo_sim")
tdoa_mod       = _try_import("tdoa")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N_EPOCHS     = 1000
ATTACK_START = 500
ATTACK_END   = 600
TAU          = 1.0        # 1-second sampling interval
SIGMA_GNSS   = 30.0       # ns
SIGMA_PTP    = 500.0      # ns
RHO_PTP      = 0.9
SEED         = 42

ATTACK_CONFIGS = {
    "dos":                   {},
    "jamming":               {"extra_std": 1000.0},
    "spoofing_step":         {"offset": 1000.0},
    "spoofing_ramp":         {"slope": 10.0},
    "replay":                {"replay_delay": 100},
    "coordinated_spoofing":  {"n_satellites": 4, "seed": SEED},
}


data_loader_mod = _try_import("data_loader")

# ===========================================================================
# Stage 1 – Data generation / Real dataset loading
# ===========================================================================
def stage1_generate_data(use_real_data: bool = False):
    if use_real_data and data_loader_mod is not None:
        print("\n=== Stage 1: Loading empirical preprocessed dataset ===")
        t, true_bias, sigma = data_loader_mod.get_real_clock_bias_stream(n_epochs=N_EPOCHS)
        z_gnss_clean = generate_gnss_measurement(true_bias, sigma_gnss=sigma, seed=1)
        z_ptp_basic  = generate_ptp_measurement(true_bias, sigma_ptp=SIGMA_PTP,
                                                rho=RHO_PTP, seed=2)
        print(f"  Loaded {len(t)} preprocessed epochs  |  "
              f"bias range: [{true_bias.min():.1f}, {true_bias.max():.1f}] ns | sigma_gnss={sigma:.2f} ns")
        return t, true_bias, z_gnss_clean, z_ptp_basic

    print("\n=== Stage 1: Synthetic data generation ===")
    t, true_bias = generate_ground_truth(n_epochs=N_EPOCHS, seed=SEED)
    z_gnss_clean = generate_gnss_measurement(true_bias, sigma_gnss=SIGMA_GNSS, seed=1)
    z_ptp_basic  = generate_ptp_measurement(true_bias, sigma_ptp=SIGMA_PTP,
                                            rho=RHO_PTP, seed=2)
    print(f"  Generated {N_EPOCHS} epochs  |  "
          f"bias range: [{true_bias.min():.1f}, {true_bias.max():.1f}] ns")
    return t, true_bias, z_gnss_clean, z_ptp_basic


# ===========================================================================
# Stage 2 – PTP network simulation
# ===========================================================================
def stage2_ptp(true_bias):
    print("\n=== Stage 2: PTP network simulation ===")
    if ptp_mod is None:
        print("  [SKIP] ptp_sim not available — using basic PTP measurement")
        return generate_ptp_measurement(true_bias, sigma_ptp=SIGMA_PTP,
                                        rho=RHO_PTP, seed=2)
    chain = ptp_mod.PTPChain(n_hops=3, prop_delay_ns=1e6,
                              jitter_std_ns=50.0, rho=RHO_PTP, seed=SEED)
    loss  = ptp_mod.PTPPacketLoss(p_loss=0.02, seed=SEED+1)
    z_ptp = chain.measure_series(true_bias)
    z_ptp = np.array([loss.apply(v) for v in z_ptp])
    n_lost = np.isnan(z_ptp).sum()
    print(f"  3-hop PTP chain simulated  |  packet loss: {n_lost}/{N_EPOCHS} epochs")
    return z_ptp


# ===========================================================================
# Stage 3 – EKF & UKF estimation
# ===========================================================================
def _run_filter(filter_obj, z_gnss, z_ptp):
    bias_est  = np.zeros(len(z_gnss))
    drift_est = np.zeros(len(z_gnss))
    alarms    = []
    for k in range(len(z_gnss)):
        b, d, al = filter_obj.step(
            float(z_gnss[k]) if not np.isnan(z_gnss[k]) else np.nan,
            float(z_ptp[k])  if not np.isnan(z_ptp[k])  else np.nan,
        )
        bias_est[k]  = b
        drift_est[k] = d
        alarms.append(al)
    return bias_est, drift_est, alarms


def stage3_filters(z_gnss, z_ptp):
    print("\n=== Stage 3: EKF & UKF (clean measurements) ===")
    cm = ClockModel(tau=TAU)

    ekf_on  = SyncEKF(cm, SIGMA_GNSS, SIGMA_PTP, integrity_enabled=True)
    ekf_off = SyncEKF(cm, SIGMA_GNSS, SIGMA_PTP, integrity_enabled=False)

    b_ekf_on,  d_ekf_on,  al_on  = _run_filter(ekf_on,  z_gnss, z_ptp)
    b_ekf_off, d_ekf_off, al_off = _run_filter(ekf_off, z_gnss, z_ptp)

    results = {
        "ekf_on":  {"bias": b_ekf_on,  "drift": d_ekf_on,  "alarms": al_on},
        "ekf_off": {"bias": b_ekf_off, "drift": d_ekf_off, "alarms": al_off},
    }

    if ukf_mod is not None:
        ukf_on  = ukf_mod.SyncUKF(cm, SIGMA_GNSS, SIGMA_PTP, integrity_enabled=True)
        ukf_off = ukf_mod.SyncUKF(cm, SIGMA_GNSS, SIGMA_PTP, integrity_enabled=False)
        b_ukf_on,  d_ukf_on,  _  = _run_filter(ukf_on,  z_gnss, z_ptp)
        b_ukf_off, d_ukf_off, _  = _run_filter(ukf_off, z_gnss, z_ptp)
        results["ukf_on"]  = {"bias": b_ukf_on,  "drift": d_ukf_on}
        results["ukf_off"] = {"bias": b_ukf_off, "drift": d_ukf_off}
        print("  EKF + UKF both run (with and without integrity checks)")
    else:
        print("  EKF run (UKF not available)")

    return results


# ===========================================================================
# Stage 4 – Attack simulation
# ===========================================================================
def stage4_attacks(z_gnss_clean, z_ptp, true_bias):
    print("\n=== Stage 4: Attack simulation ===")
    attack_results = {}
    cm = ClockModel(tau=TAU)

    for attack_name, kwargs in ATTACK_CONFIGS.items():
        if attack_name not in ATTACK_REGISTRY:
            print(f"  [SKIP] '{attack_name}' not in ATTACK_REGISTRY")
            continue

        attack_fn = ATTACK_REGISTRY[attack_name]

        # coordinated_spoofing returns (combined_array, per_sat_dict)
        raw = attack_fn(z_gnss_clean, ATTACK_START, ATTACK_END, **kwargs)
        if isinstance(raw, tuple):
            z_attacked = raw[0]
        else:
            z_attacked = raw

        ekf_vuln  = SyncEKF(cm, SIGMA_GNSS, SIGMA_PTP, integrity_enabled=False)
        ekf_prot  = SyncEKF(cm, SIGMA_GNSS, SIGMA_PTP, integrity_enabled=True)

        b_vuln, _, _  = _run_filter(ekf_vuln, z_attacked, z_ptp)
        b_prot, _, al = _run_filter(ekf_prot, z_attacked, z_ptp)

        rms_vuln = np.sqrt(np.mean((b_vuln[ATTACK_START:ATTACK_END]
                                    - true_bias[ATTACK_START:ATTACK_END])**2))
        rms_prot = np.sqrt(np.mean((b_prot[ATTACK_START:ATTACK_END]
                                    - true_bias[ATTACK_START:ATTACK_END])**2))
        n_alarms = sum(1 for a in al[ATTACK_START:ATTACK_END] if a["gnss_fail"])

        attack_results[attack_name] = {
            "z_attacked":   z_attacked,
            "bias_vuln":    b_vuln,
            "bias_prot":    b_prot,
            "rms_vuln_ns":  rms_vuln,
            "rms_prot_ns":  rms_prot,
            "n_alarms":     n_alarms,
            "alarms":       al,
        }
        print(f"  {attack_name:<25}  RMS vuln={rms_vuln:8.1f} ns  "
              f"RMS prot={rms_prot:7.1f} ns  alarms={n_alarms}/{ATTACK_END-ATTACK_START}")

    return attack_results


# ===========================================================================
# Stage 5 – Attack detection
# ===========================================================================
def stage5_detection(attack_results, z_ptp, true_bias):
    print("\n=== Stage 5: Attack detection pipeline ===")
    if detector_mod is None:
        print("  [SKIP] attack_detector not available")
        return {}

    cm = ClockModel(tau=TAU)
    detection_summary = {}

    for attack_name, res in attack_results.items():
        pipeline = detector_mod.AttackDetectionPipeline(
            sigma_gnss=SIGMA_GNSS, sigma_ptp=SIGMA_PTP
        )
        z_attacked = res["z_attacked"]
        ekf = SyncEKF(cm, SIGMA_GNSS, SIGMA_PTP, integrity_enabled=False)

        for k in range(N_EPOCHS):
            zg = float(z_attacked[k]) if not np.isnan(z_attacked[k]) else np.nan
            zp = float(z_ptp[k])      if not np.isnan(z_ptp[k])      else np.nan
            b, _, _ = ekf.step(zg, zp)
            innov = (zg - b) if not np.isnan(zg) else 0.0
            pipeline.step(b, innov, zg, zp)

        summ = pipeline.summary()
        detection_summary[attack_name] = summ
        dr = summ.get("detection_rate_attack_window", 0.0)
        print(f"  {attack_name:<25}  detection_rate={dr:.1%}  "
              f"total_alarms={summ.get('total_alarms', '?')}")

    return detection_summary


# ===========================================================================
# Stage 6 – LEO constellation
# ===========================================================================
def stage6_leo():
    print("\n=== Stage 6: LEO constellation simulation ===")
    if leo_mod is None:
        print("  [SKIP] leo_sim not available")
        return None

    const = leo_mod.LEOConstellation(n_sats=6, altitude_km=550.0, seed=SEED)
    # Target: somewhere over Europe
    target_ecef = leo_mod.latlon_to_ecef(48.0, 11.0, 0.0)   # Munich

    t_check = 0.0
    pos  = const.positions_ecef(t_check)
    prs  = const.pseudoranges(target_ecef, t_check)
    vis  = const.visible_satellites(target_ecef, t_check)

    print(f"  6 LEO satellites at t=0  |  visible: {len(vis)}/6  |  "
          f"pseudoranges (m): [{prs.min():.0f}, {prs.max():.0f}]")
    return const, target_ecef


# ===========================================================================
# Stage 7 – TDOA / E-MLAT positioning
# ===========================================================================
def stage7_tdoa(leo_result):
    print("\n=== Stage 7: TDOA / E-MLAT positioning ===")
    if tdoa_mod is None:
        print("  [SKIP] tdoa not available")
        return None
    if leo_result is None:
        print("  [SKIP] LEO constellation not available")
        return None

    scenario = tdoa_mod.simulate_tdoa_scenario(
        n_epochs=200, n_sats=6, seed=SEED
    )
    errs = np.array(scenario["position_error_m"])
    print(f"  200 epochs  |  mean pos error: {errs.mean():.1f} m  |  "
          f"max: {errs.max():.1f} m  |  GDOP mean: {np.mean(scenario['gdop']):.2f}")
    return scenario


# ===========================================================================
# Stage 8 – Final errors + summary plots
# ===========================================================================
def stage8_errors_and_plots(t, true_bias, z_gnss_clean, filter_results,
                             attack_results, detection_summary, tdoa_scenario):
    print("\n=== Stage 8: Final error analysis & plots ===")

    # ---- 8a. Clock bias RMS summary table ----
    print("\n  Clock Bias RMS (clean measurements):")
    print(f"  {'Filter':<20}  {'RMS (ns)':>10}")
    print("  " + "-"*35)
    for name, res in filter_results.items():
        rms = np.sqrt(np.mean((res["bias"] - true_bias)**2))
        print(f"  {name:<20}  {rms:>10.3f}")

    # ---- 8b. Attack RMS comparison table ----
    print("\n  Attack RMS Comparison (during attack window):")
    print(f"  {'Attack':<25}  {'Vuln RMS (ns)':>13}  {'Prot RMS (ns)':>13}  "
          f"{'Alarms':>8}  {'Det Rate':>10}")
    print("  " + "-"*75)
    for atk, res in attack_results.items():
        dr = detection_summary.get(atk, {}).get("detection_rate_attack_window", float("nan"))
        dr_str = f"{dr:.1%}" if not np.isnan(dr) else "N/A"
        print(f"  {atk:<25}  {res['rms_vuln_ns']:>13.1f}  {res['rms_prot_ns']:>13.1f}  "
              f"{res['n_alarms']:>8}  {dr_str:>10}")

    # ---- 8c. TDOA position error ----
    if tdoa_scenario is not None:
        errs = np.array(tdoa_scenario["position_error_m"])
        print(f"\n  TDOA Position Error:  mean={errs.mean():.1f} m  "
              f"median={np.median(errs):.1f} m  95th pct={np.percentile(errs,95):.1f} m")

    # ---- 8d. Plots ----
    _plot_filter_comparison(t, true_bias, filter_results)
    _plot_attack_grid(t, true_bias, attack_results)
    if tdoa_scenario is not None:
        _plot_tdoa_errors(tdoa_scenario)

    print(f"\n  Plots saved to: {RESULTS_DIR}")


def _plot_filter_comparison(t, true_bias, filter_results):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    colors = {"ekf_on": "green", "ekf_off": "red",
              "ukf_on": "blue",  "ukf_off": "orange"}
    for name, res in filter_results.items():
        lbl = name.replace("_", " ").upper()
        axes[0].plot(t, res["bias"],  alpha=0.7, label=lbl, color=colors.get(name))
        axes[1].plot(t, res["drift"], alpha=0.7, label=lbl, color=colors.get(name))

    axes[0].plot(t, true_bias, "k--", lw=1.5, label="True bias")
    axes[0].set_ylabel("Clock Bias (ns)")
    axes[0].set_title("Clock Bias Estimate: EKF vs UKF (clean data)")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Clock Drift (ns/s)")
    axes[1].set_xlabel("Epoch (s)")
    axes[1].set_title("Clock Drift Estimate")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    out = RESULTS_DIR / "filter_comparison.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  Saved: {out}")


def _plot_attack_grid(t, true_bias, attack_results):
    n = len(attack_results)
    if n == 0:
        return
    cols = 2
    rows = (n + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows), sharex=True)
    axes_flat = axes.flatten() if n > 1 else [axes]

    for ax, (atk, res) in zip(axes_flat, attack_results.items()):
        ax.plot(t, true_bias, "k--", lw=1, label="True bias")
        ax.plot(t, res["bias_vuln"], "r-", alpha=0.7, label="Vuln EKF")
        ax.plot(t, res["bias_prot"], "g-", alpha=0.7, label="Prot EKF")
        ax.axvspan(ATTACK_START, ATTACK_END, alpha=0.15, color="orange",
                   label="Attack window")
        ax.set_title(atk.replace("_", " ").title())
        ax.set_ylabel("Bias (ns)")
        ax.legend(fontsize=7)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    for ax in axes_flat[max(0, n - cols):n]:
        ax.set_xlabel("Epoch (s)")

    fig.suptitle("EKF Clock Bias Under All Attack Types", fontsize=13)
    fig.tight_layout()
    out = RESULTS_DIR / "attack_comparison_grid.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  Saved: {out}")


def _plot_tdoa_errors(scenario):
    errs = np.array(scenario["position_error_m"])
    gdop = np.array(scenario["gdop"])
    epochs = np.arange(len(errs))

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(epochs, errs, color="steelblue")
    axes[0].axhline(errs.mean(), color="red", ls="--", label=f"Mean {errs.mean():.1f} m")
    axes[0].set_ylabel("3-D Position Error (m)")
    axes[0].set_title("TDOA / E-MLAT Aircraft Position Error")
    axes[0].legend()

    axes[1].plot(epochs, gdop, color="darkorange")
    axes[1].set_ylabel("GDOP")
    axes[1].set_xlabel("Epoch")
    axes[1].set_title("Geometric Dilution of Precision")

    fig.tight_layout()
    out = RESULTS_DIR / "tdoa_position_error.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  Saved: {out}")


# ===========================================================================
# Main
# ===========================================================================
def main():
    use_real = "--real" in sys.argv or "-r" in sys.argv
    print("=" * 68)
    print(f"SATELLITE SYNC — FULL PIPELINE ({'EMPIRICAL PREPROCESSED DATA' if use_real else 'SYNTHETIC DATA'})")
    print("=" * 68)

    t, true_bias, z_gnss_clean, z_ptp_basic = stage1_generate_data(use_real_data=use_real)
    z_ptp         = stage2_ptp(true_bias)
    filter_results = stage3_filters(z_gnss_clean, z_ptp)
    attack_results = stage4_attacks(z_gnss_clean, z_ptp, true_bias)
    detect_summary = stage5_detection(attack_results, z_ptp, true_bias)
    leo_result     = stage6_leo()
    tdoa_scenario  = stage7_tdoa(leo_result)
    stage8_errors_and_plots(t, true_bias, z_gnss_clean,
                             filter_results, attack_results,
                             detect_summary, tdoa_scenario)

    print("\n" + "=" * 68)
    print("PIPELINE COMPLETE")
    print("=" * 68)


if __name__ == "__main__":
    main()
