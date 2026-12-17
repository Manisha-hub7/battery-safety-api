"""Feature engineering shared by training and the API."""

from __future__ import annotations

import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add physically meaningful derived features.

    - temp_above_ambient: self-heating of the cell, independent of the weather
    - power_w: electrical power through the cell (|V * I|)
    """
    out = df.copy()
    out["temp_above_ambient"] = out["temperature_c"] - out["ambient_temp_c"]
    out["power_w"] = (out["voltage_v"] * out["current_a"]).abs()
    return out
