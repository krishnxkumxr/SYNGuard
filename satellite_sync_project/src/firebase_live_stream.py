"""
firebase_live_stream.py

Python module to stream real-time satellite clock bias estimates, EKF/UKF filter results,
and TDOA aircraft positioning metrics directly into Firebase Firestore Database.

Prerequisites:
  pip install firebase-admin
"""

import sys
import time
import random
from pathlib import Path
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

try:
    import firebase_admin
    from firebase_admin import credentials, firestore
    FIREBASE_AVAILABLE = True
except ImportError:
    FIREBASE_AVAILABLE = False


class FirebaseLiveStreamer:
    """Streams live satellite sync predictions and alerts to Firebase Firestore."""

    def __init__(self, key_path: str = "serviceAccountKey.json"):
        self.db = None
        self.is_connected = False

        if not FIREBASE_AVAILABLE:
            print("  [WARN] 'firebase-admin' package not installed. Run: pip install firebase-admin")
            return

        key_file = Path(key_path)
        if not key_file.exists():
            # Check parent or project root
            key_file = SRC_DIR.parent / "serviceAccountKey.json"

        if key_file.exists():
            try:
                cred = credentials.Certificate(str(key_file))
                firebase_admin.initialize_app(cred)
                self.db = firestore.client()
                self.is_connected = True
                print("  [SUCCESS] Connected to Firebase Firestore Database!")
            except Exception as e:
                print(f"  [WARN] Could not connect to Firebase: {e}")
        else:
            print("  [INFO] Simulation mode (serviceAccountKey.json not found).")
            print("         To connect Python to Firebase Firestore:")
            print("         1. Go to Firebase Console -> Project Settings -> Service Accounts")
            print("         2. Click 'Generate new private key'")
            print("         3. Save file as 'serviceAccountKey.json' in satellite_sync_project/\n")

    def stream_live_epoch(self, epoch: int, true_bias_ns: float, ekf_bias_ns: float,
                          ukf_bias_ns: float, is_attack: bool = False,
                          attack_type: str = "none", pos_error_m: float = 13.2):
        """Send a single live epoch reading to Firebase Firestore 'live_stream' collection."""
        payload = {
            "epoch": epoch,
            "timestamp": firestore.SERVER_TIMESTAMP if self.is_connected else time.strftime("%Y-%m-%d %H:%M:%S"),
            "true_bias_ns": round(float(true_bias_ns), 2),
            "ekf_bias_ns": round(float(ekf_bias_ns), 2),
            "ukf_bias_ns": round(float(ukf_bias_ns), 2),
            "is_attack": is_attack,
            "attack_type": attack_type,
            "position_error_m": round(float(pos_error_m), 2),
        }

        if self.is_connected and self.db:
            try:
                self.db.collection("live_stream").add(payload)
                print(f"  [Firebase Pushed] Epoch {epoch:3d} | EKF: {ekf_bias_ns:7.1f} ns | Attack: {attack_type}")
            except Exception as e:
                print(f"  [ERROR] Push failed: {e}")
        else:
            print(f"  [Simulated Live Stream] Epoch {epoch:3d} | EKF: {ekf_bias_ns:7.1f} ns | Pos Error: {pos_error_m:.1f} m")


def start_live_demo_stream(n_epochs: int = 50, delay_sec: float = 0.5):
    """Run a live loop streaming real-time satellite predictions."""
    print("=" * 65)
    print("STARTING LIVE SATELLITE SYNC FIREBASE STREAM")
    print("=" * 65)

    streamer = FirebaseLiveStreamer()
    t = np.arange(n_epochs)

    for epoch in range(n_epochs):
        true_b = 0.1 * epoch + np.sin(epoch / 5.0) * 15.0
        is_attack = (15 <= epoch <= 25)
        attack_type = "spoofing_step" if is_attack else "none"

        ekf_b = true_b + (1000.0 if is_attack else np.random.normal(0, 3.0))
        ukf_b = true_b + (1000.0 if is_attack else np.random.normal(0, 4.0))
        pos_err = 13.2 + np.random.normal(0, 2.0)

        streamer.stream_live_epoch(
            epoch=epoch,
            true_bias_ns=true_b,
            ekf_bias_ns=ekf_b,
            ukf_bias_ns=ukf_b,
            is_attack=is_attack,
            attack_type=attack_type,
            pos_error_m=pos_err
        )
        time.sleep(delay_sec)

    print("\n" + "=" * 65)
    print("LIVE STREAM COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    start_live_demo_stream(n_epochs=20, delay_sec=0.2)
