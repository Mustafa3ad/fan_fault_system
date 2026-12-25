import time
import numpy as np
import pandas as pd
import requests

SERVER_BASE = "http://127.0.0.1:5000"


def check_health():
    r = requests.get(f"{SERVER_BASE}/health", timeout=5)
    print("Health:", r.status_code, r.json())


def send_synthetic_window(label_hint, freq_hz, amp, noise_std, n_samples=200, fs=100.0):
    t = np.arange(n_samples) / fs
    signal = amp * np.sin(2 * np.pi * freq_hz * t) + np.random.normal(0, noise_std, size=n_samples)
    resp = requests.post(
        f"{SERVER_BASE}/predict",
        json={"device_id": f"sim_{label_hint}", "samples": signal.tolist()},
        timeout=5,
    )
    print(f"[{label_hint}] -> HTTP {resp.status_code}: {resp.json()}")


if __name__ == "__main__":
    check_health()
    send_synthetic_window("Ideal_like", freq_hz=15.0, amp=0.15, noise_std=0.02)
    time.sleep(1)
    send_synthetic_window("OffsetPulley_like", freq_hz=25.0, amp=0.60, noise_std=0.08)
    time.sleep(1)
    send_synthetic_window("Wear_like", freq_hz=40.0, amp=0.35, noise_std=0.15)

    if pd.io.common.file_exists("results_log.csv"):
        print("\nLast rows in results_log.csv:")
        print(pd.read_csv("results_log.csv").tail(5).to_string(index=False))