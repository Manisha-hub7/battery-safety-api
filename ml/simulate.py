"""Simulated lithium-ion cell telemetry for battery safety classification.

Each row is one sensor reading from a single cell, similar to what an
ESP32-based monitor (like the ABSL project) would stream over Wi-Fi.

Labels:
    0 = SAFE      normal charge/discharge
    1 = WARNING   overcharge, high temperature, aged cell, or very high current
    2 = CRITICAL  early signs of thermal runaway (fast temperature rise, venting gas)

The scenarios use rough thresholds commonly cited for Li-ion cells
(about 4.2 V max charge voltage, cell temperature above ~60 C as a warning,
rapid temperature rise as a runaway precursor). The data is simulated
and is NOT validated against real cell measurements.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "voltage_v",
    "current_a",
    "temperature_c",
    "ambient_temp_c",
    "temp_rise_rate_c_per_min",
    "internal_resistance_mohm",
    "gas_ppm",
]

LABELS = {0: "SAFE", 1: "WARNING", 2: "CRITICAL"}

# Share of each class in the generated data (imbalanced, like real logs:
# dangerous events are rare).
CLASS_SHARE = {0: 0.70, 1: 0.20, 2: 0.10}


def _safe(rng: np.random.Generator, n: int) -> pd.DataFrame:
    ambient = rng.uniform(15, 40, n)
    current = rng.uniform(-5, 5, n)
    return pd.DataFrame(
        {
            "voltage_v": np.clip(rng.normal(3.7, 0.22, n), 3.0, 4.2),
            "current_a": current,
            "temperature_c": ambient + np.abs(current) * rng.uniform(0.8, 2.0, n) + rng.normal(0, 2.5, n),
            "ambient_temp_c": ambient,
            "temp_rise_rate_c_per_min": rng.normal(0.1, 0.25, n),
            "internal_resistance_mohm": rng.normal(32, 7, n),
            "gas_ppm": np.abs(rng.normal(8, 6, n)),
        }
    )


def _warning(rng: np.random.Generator, n: int) -> pd.DataFrame:
    df = _safe(rng, n)
    scenario = rng.integers(0, 4, n)

    over = scenario == 0  # overcharge
    df.loc[over, "voltage_v"] = rng.normal(4.27, 0.06, over.sum())
    df.loc[over, "temp_rise_rate_c_per_min"] = rng.normal(0.7, 0.4, over.sum())

    hot = scenario == 1  # high cell temperature
    df.loc[hot, "temperature_c"] = rng.normal(56, 6, hot.sum())
    df.loc[hot, "temp_rise_rate_c_per_min"] = rng.normal(0.8, 0.5, hot.sum())

    aged = scenario == 2  # aged / damaged cell
    df.loc[aged, "internal_resistance_mohm"] = rng.normal(62, 10, aged.sum())
    df.loc[aged, "temperature_c"] += rng.normal(8, 4, aged.sum())

    fast = scenario == 3  # very high charge/discharge current
    df.loc[fast, "current_a"] = rng.choice([-1, 1], fast.sum()) * rng.uniform(7, 12, fast.sum())
    df.loc[fast, "temperature_c"] += rng.normal(14, 5, fast.sum())
    df.loc[fast, "temp_rise_rate_c_per_min"] = rng.normal(0.9, 0.5, fast.sum())

    df["gas_ppm"] = np.abs(rng.normal(25, 15, n))
    return df


def _critical(rng: np.random.Generator, n: int) -> pd.DataFrame:
    ambient = rng.uniform(15, 45, n)
    return pd.DataFrame(
        {
            # an internal short often pulls voltage down
            "voltage_v": np.clip(rng.normal(3.5, 0.45, n), 2.0, 4.5),
            "current_a": rng.uniform(-10, 10, n),
            "temperature_c": rng.normal(74, 12, n),
            "ambient_temp_c": ambient,
            "temp_rise_rate_c_per_min": np.abs(rng.normal(3.5, 2.0, n)),
            "internal_resistance_mohm": rng.normal(55, 18, n),
            # electrolyte venting releases gas
            "gas_ppm": np.abs(rng.normal(120, 70, n)),
        }
    )


def generate(n_samples: int = 20_000, seed: int = 42) -> pd.DataFrame:
    """Return a shuffled DataFrame with FEATURES plus a `label` column."""
    rng = np.random.default_rng(seed)
    parts = []
    for label, maker in ((0, _safe), (1, _warning), (2, _critical)):
        n = int(n_samples * CLASS_SHARE[label])
        part = maker(rng, n)
        part["label"] = label
        parts.append(part)

    df = pd.concat(parts, ignore_index=True)

    # Sensor noise and a small share of mislabelled rows, so the problem
    # is not trivially separable (real labels are never perfect).
    flip = rng.random(len(df)) < 0.02
    df.loc[flip, "label"] = rng.integers(0, 3, flip.sum())

    return df.sample(frac=1, random_state=seed).reset_index(drop=True)[FEATURES + ["label"]]


if __name__ == "__main__":
    data = generate()
    print(data.head())
    print(data["label"].map(LABELS).value_counts())
