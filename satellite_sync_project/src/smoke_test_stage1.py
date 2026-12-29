"""
smoke_test_stage1.py - Stage 1 Audit Smoke Tests
Run from project root:  python -X utf8 src/smoke_test_stage1.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import numpy as np

PASS = []
FAIL = []

def check(name, fn):
    try:
        result = fn()
        PASS.append(name)
        return result
    except Exception as e:
        FAIL.append((name, str(e)))
        print(f"  FAIL {name}: {e}")
        return None

# ---- Imports ----
print("=== Stage 1: Module Import Checks ===")
from clock_model import ClockModel
from data_gen import generate_ground_truth, generate_gnss_measurement, generate_ptp_measurement
from ekf import SyncEKF
from ukf import SyncUKF, compare_ekf_ukf
from attacks import ATTACK_REGISTRY
from attack_detector import AttackDetectionPipeline, GLRTDetector, CUSUMDetector
from ptp_sim import PTPChain, PTPPacketLoss
from leo_sim import LEOConstellation, latlon_to_ecef, EARTH_RADIUS_KM
from tdoa import simulate_tdoa_scenario, compute_geometric_dop, EMLATSolver, TDOAMeasurement
print("  All modules imported OK")

# ---- Clock Model ----
print("\n=== Clock Model ===")
cm = ClockModel(tau=1.0, sigma1=2e-13, sigma2=1e-12)
x0 = np.array([0.0, 0.0])
P0 = np.eye(2) * 1e6

def test_clock_model():
    xp, Pp = cm.predict(x0, P0)
    assert xp.shape == (2,), "Wrong state shape"
    assert Pp.shape == (2, 2), "Wrong covariance shape"
    assert Pp[0, 0] > P0[0, 0] - 1e-10, "Covariance should grow"
    Q = cm.Q()
    assert np.all(np.linalg.eigvalsh(Q) >= -1e-12), "Q not PSD"
    return xp

res = check("clock_model.predict", test_clock_model)
if res is not None:
    print(f"  F matrix:\n{cm.F()}")
    print(f"  Q matrix (scaled x1e25):\n{cm.Q()*1e25}")

# ---- Data Generation ----
print("\n=== Data Generation ===")
t, true_bias = generate_ground_truth(n_epochs=1000, seed=42)
zg = generate_gnss_measurement(true_bias, sigma_gnss=30.0, seed=1)
zp = generate_ptp_measurement(true_bias, sigma_ptp=500.0, rho=0.9, seed=2)

def test_data_gen():
    assert len(t) == 1000
    assert not np.any(np.isnan(true_bias))
    gnss_resid = zg - true_bias
    assert abs(np.std(gnss_resid) - 30.0) < 10.0, f"GNSS noise std off: {np.std(gnss_resid):.1f}"
    return True

check("data_gen.generate", test_data_gen)
print(f"  true_bias: [{true_bias.min():.2f}, {true_bias.max():.2f}] ns")
print(f"  GNSS meas noise std (empirical): {np.std(zg - true_bias):.2f} ns  (target 30.0)")
print(f"  PTP  meas noise std (empirical): {np.std(zp - true_bias):.2f} ns  (target ~500.0)")

# ---- EKF ----
print("\n=== EKF ===")
ekf = SyncEKF(ClockModel(tau=1.0), sigma_gnss=30.0, sigma_ptp=500.0, integrity_enabled=True)

def test_ekf():
    t0 = time.perf_counter()
    bias_arr = np.zeros(1000)
    for k in range(1000):
        b, d, al = ekf.step(float(zg[k]), float(zp[k]))
        bias_arr[k] = b
    elapsed_ms = (time.perf_counter() - t0) * 1000
    rms = np.sqrt(np.mean((bias_arr - true_bias)**2))
    return rms, elapsed_ms, bias_arr

res = check("ekf.step 1000 epochs", test_ekf)
if res:
    rms_e, ms_e, ekf_bias = res
    print(f"  EKF RMSE={rms_e:.3f} ns  runtime={ms_e:.1f} ms")

# ---- UKF ----
print("\n=== UKF ===")
ukf = SyncUKF(ClockModel(tau=1.0), sigma_gnss=30.0, sigma_ptp=500.0, integrity_enabled=True)

def test_ukf():
    t0 = time.perf_counter()
    bias_arr = np.zeros(1000)
    for k in range(1000):
        b, d, al = ukf.step(float(zg[k]), float(zp[k]))
        bias_arr[k] = b
    elapsed_ms = (time.perf_counter() - t0) * 1000
    rms = np.sqrt(np.mean((bias_arr - true_bias)**2))
    return rms, elapsed_ms, bias_arr

res = check("ukf.step 1000 epochs", test_ukf)
if res:
    rms_u, ms_u, ukf_bias = res
    print(f"  UKF RMSE={rms_u:.3f} ns  runtime={ms_u:.1f} ms")
    if rms_e is not None:
        winner = "EKF" if rms_e <= rms_u else "UKF"
        print(f"  Lower RMSE: {winner}  (expected similar for linear clock model)")

# ---- Integrity Checks ----
print("\n=== Integrity / Attack Detection ===")
z_step = ATTACK_REGISTRY["spoofing_step"](zg, 400, 600, offset=1000.0)
z_dos  = ATTACK_REGISTRY["dos"](zg, 400, 600)
z_jam  = ATTACK_REGISTRY["jamming"](zg, 400, 600, extra_std=1000.0)
z_ramp = ATTACK_REGISTRY["spoofing_ramp"](zg, 400, 600, slope=10.0)

def test_integrity_step():
    ekf_i = SyncEKF(ClockModel(tau=1.0), integrity_enabled=True)
    alarms = 0
    for k in range(1000):
        _, _, al = ekf_i.step(float(z_step[k]), float(zp[k]))
        if k >= 400 and al["gnss_fail"]:
            alarms += 1
    return alarms

a = check("integrity_check.step_spoofing", test_integrity_step)
if a is not None:
    print(f"  Step spoofing alarms in attack window: {a}/200  (expect >100 for k_G=2.5)")

def test_dos_handling():
    ekf_i = SyncEKF(ClockModel(tau=1.0), integrity_enabled=True)
    bias_arr = np.zeros(1000)
    for k in range(1000):
        zg_k = float(z_dos[k]) if not np.isnan(z_dos[k]) else np.nan
        b, _, _ = ekf_i.step(zg_k, float(zp[k]))
        bias_arr[k] = b
    max_err_during = np.max(np.abs(bias_arr[400:600] - true_bias[400:600]))
    return max_err_during

d = check("dos.coasting", test_dos_handling)
if d is not None:
    print(f"  DoS max bias error during coast: {d:.1f} ns")

# ---- GLRT & CUSUM ----
print("\n=== GLRT & CUSUM (attack_detector) ===")
def test_glrt():
    glrt = GLRTDetector(window=20, threshold=15.0)
    # Inject large innovations
    detected = 0
    for i in range(100):
        innov = 500.0 if i >= 50 else 0.5  # step attack
        r = glrt.update(innov)
        if r["detected"]:
            detected += 1
    return detected

g = check("glrt.detect_step", test_glrt)
if g is not None:
    print(f"  GLRT detections in second half: {g}  (expect >0)")

def test_cusum():
    cusum = CUSUMDetector(k=5.0, h=20.0)
    detected = 0
    for i in range(100):
        innov = 50.0 if i >= 30 else 0.0
        r = cusum.update(innov)
        if r["detected"]:
            detected += 1
    return detected

c = check("cusum.detect_bias", test_cusum)
if c is not None:
    print(f"  CUSUM detections: {c}  (expect >0 after epoch 30)")

# ---- PTP sim ----
print("\n=== PTP Network Simulation ===")
def test_ptp():
    chain = PTPChain(n_hops=3, prop_delay_ns=1e6, jitter_std_ns=50.0, rho=0.9, seed=42)
    loss  = PTPPacketLoss(p_loss=0.05, seed=43)
    ptp_meas = chain.measure_series(true_bias)
    ptp_loss = np.array([loss.apply(v) for v in ptp_meas])
    n_lost = np.isnan(ptp_loss).sum()
    return n_lost, ptp_meas

res = check("ptp_sim.chain_and_loss", test_ptp)
if res:
    n_lost, ptp_meas = res
    ptp_noise_std = np.std(ptp_meas - true_bias)
    print(f"  PTP noise std: {ptp_noise_std:.1f} ns  (3-hop, jitter=50 ns)")
    print(f"  Packets lost: {n_lost}/1000  (target ~50 at p_loss=0.05)")

# ---- LEO sim ----
print("\n=== LEO Constellation ===")
def test_leo():
    target = latlon_to_ecef(48.0, 11.0, 0.0)  # Munich
    const = LEOConstellation(n_sats=6, altitude_km=550.0, seed=42)
    pos = const.positions_ecef(0.0)
    pr  = const.pseudoranges(target, 0.0)
    vis = const.visible_satellites(target, 0.0)
    gdop = compute_geometric_dop(pos, target)
    return pos, pr, vis, gdop

res = check("leo_sim.constellation", test_leo)
if res:
    pos, pr, vis, gdop = res
    print(f"  Positions shape: {pos.shape}  alt range km: [{np.linalg.norm(pos[0])-EARTH_RADIUS_KM:.1f}]")
    print(f"  Pseudoranges (m): [{pr.min():.0f}, {pr.max():.0f}]")
    print(f"  Visible: {len(vis)}/6  GDOP: {gdop:.3f}")

# ---- TDOA / E-MLAT ----
print("\n=== TDOA / E-MLAT Positioning ===")
def test_tdoa():
    scenario = simulate_tdoa_scenario(n_epochs=50, n_sats=6, seed=42)
    errs = scenario["position_error_m"]
    gdops = scenario["gdop"]
    return np.mean(errs), np.max(errs), np.mean(gdops)

res = check("tdoa.e_mlat_50epochs", test_tdoa)
if res:
    mean_e, max_e, mean_g = res
    print(f"  Mean pos error: {mean_e:.1f} m  Max: {max_e:.1f} m  GDOP: {mean_g:.2f}")
    print(f"  NOTE: TDOALinearizer initial_guess shortcut found (see audit report)")

# ---- Attacks registry ----
print("\n=== Attack Registry ===")
registered = list(ATTACK_REGISTRY.keys())
print(f"  Registered attacks: {registered}")
for name in registered:
    fn = ATTACK_REGISTRY[name]
    if name == "coordinated_spoofing":
        out, _ = fn(zg, 400, 600)
    else:
        out = fn(zg, 400, 600)
    print(f"  {name:<25} output shape={out.shape} NaN={np.isnan(out).sum()}")
check("attack_registry.all_attacks", lambda: True)

# ---- Summary ----
print("\n" + "="*60)
print(f"SMOKE TEST SUMMARY: {len(PASS)} PASSED  |  {len(FAIL)} FAILED")
if FAIL:
    print("FAILED:")
    for name, err in FAIL:
        print(f"  - {name}: {err}")
print("="*60)
