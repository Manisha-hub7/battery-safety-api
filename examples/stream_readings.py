"""Simulate a battery monitor (like an ESP32) streaming readings to the API.

The cell starts healthy, then heats up as if heading toward thermal runaway.
Start the API first, then run:
    python examples/stream_readings.py
"""

from __future__ import annotations

import json
import time
import urllib.request

API = "http://127.0.0.1:8000/predict"


def reading_at(step: int) -> dict:
    # Steps 0-9 normal, 10-17 heating up, 18+ runaway precursor.
    heat = max(0, step - 9)
    return {
        "voltage_v": round(3.8 - 0.03 * heat, 2),
        "current_a": 3.0,
        "temperature_c": round(32 + 4.5 * heat + 0.6 * heat**1.5, 1),
        "ambient_temp_c": 28.0,
        "temp_rise_rate_c_per_min": round(0.1 + 0.35 * heat, 2),
        "internal_resistance_mohm": round(31 + 2.5 * heat, 1),
        "gas_ppm": round(6 + 1.5 * heat**2, 1),
    }


def main() -> None:
    for step in range(24):
        reading = reading_at(step)
        req = urllib.request.Request(
            API, data=json.dumps(reading).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            result = json.loads(resp.read())
        rate = reading["temp_rise_rate_c_per_min"]
        print(
            f"t={step:2d}s  T={reading['temperature_c']:5.1f}C  dT/dt={rate:4.2f}"
            f"  gas={reading['gas_ppm']:6.1f}ppm  ->  {result['safety_level']:8s} "
            f"({result['confidence']:.0%})"
        )
        if result["safety_level"] == "CRITICAL":
            print(f"\n!! {result['recommended_action']}")
            break
        time.sleep(0.2)


if __name__ == "__main__":
    main()
