# Secure GNSS-PTP Synchronization for LEO Satellites — Simulation Core

This is the working software core of the project, built step-by-step to
match the base paper's Algorithm 1 (EKF with dual integrity checks).
Everything currently runs on **synthetic data** so the algorithm logic
can be validated before plugging in real GNSS station data.

## Status: Phase 1-4 baseline complete (see project roadmap)

What works right now:
- Clock model (F, B_tau, Q) exactly matching the paper's equations
- EKF fusing simulated GNSS + PTP measurements
- All three integrity checks (GNSS innovation, PTP innovation, conformance)
- Four attack simulators (DoS, jamming, spoofing step, spoofing ramp)
- End-to-end demo comparing EKF performance WITH vs WITHOUT integrity
  checks under each attack type

## Folder structure

```
src/
  clock_model.py   -> F, B_tau, Q matrices + prediction step
  ekf.py           -> SyncEKF class: predict/update + 3 integrity checks
  attacks.py       -> DoS, jamming, spoofing (step & ramp) simulators
  data_gen.py      -> synthetic ground-truth clock + GNSS/PTP measurements
  run_demo.py      -> main script: runs all 4 attacks, saves comparison plots

data/              -> (empty for now) put real IGS RINEX/.clk files here later
results/           -> output plots from run_demo.py land here
notebooks/         -> for your own exploration/tinkering
```

## How to run

```bash
cd src
python3 run_demo.py
```

This regenerates all 4 attack comparison plots in `../results/` and prints
an RMS error summary table to the console for each attack type.

## What each result plot shows

Each plot overlays three lines:
- **Black**: ground truth clock bias
- **Red**: EKF estimate with integrity checks turned OFF (vulnerable baseline)
- **Green**: EKF estimate with integrity checks turned ON (protected)

with the attack window shaded in orange. The gap between red and green
during/after the attack window is the direct, visual proof that the
integrity checks work.

## Next steps (in priority order)

1. **Swap synthetic data for real IGS data.**
   Download RINEX + precise clock (.clk) files from https://igs.org for a
   station (e.g. NOT100ITA, BRST00FRA, MAT100ITA — the same ones the base
   paper uses), parse with `georinex`, and feed real clock bias into
   `data_gen.py` in place of the synthetic generator.

2. **Add the UKF.**
   Reuse `clock_model.py` unchanged. Add a new `ukf.py` implementing the
   same predict/update interface as `SyncEKF` (sigma points instead of
   the linear Kalman equations), so `run_demo.py` can run both filters
   through the identical test matrix for a fair comparison. Consider
   using `filterpy.kalman.UnscentedKalmanFilter` to save time.

3. **Add new attack types.**
   - Replay attack: feed in a time-shifted copy of earlier real data.
   - Coordinated multi-satellite spoofing: run the same pipeline across
     2-3 simulated "satellites" (station data streams) and inject
     correlated spoofing offsets across all of them simultaneously.

4. **Add detection latency / recovery time metrics.**
   Currently `run_demo.py` reports RMS only. Add: "how many epochs after
   attack_start until the first alarm fires" (detection latency) and
   "how many epochs after attack_end until RMS returns below nominal
   threshold" (recovery time) — these are the metrics your novelty
   slide promises to report for the EKF vs UKF comparison.

5. **Tune thresholds properly.**
   k_G, k_N, k_c are currently fixed at 2.5 (matching the paper). Once
   real data is in, verify this keeps false alarm rate below ~5% under
   nominal (no-attack) conditions, as the paper specifies, and adjust
   if your real noise characteristics differ from the synthetic model.

## Notes on the current synthetic data

`data_gen.py` generates a simple linear-drift-plus-random-walk clock and
adds independent Gaussian noise for GNSS, and correlated AR(1) noise for
PTP (matching the paper's sigma=500ns, rho=0.9 multi-hop model). This is
intentionally simple so you can verify the EKF math is correct in
isolation. Real GNSS clock data will have more complex structure
(orbital effects, ionospheric residuals, etc.) but the EKF/attack/
integrity-check code itself does not need to change to handle it —
only `data_gen.py` gets replaced by a real-data loader.
