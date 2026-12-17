import os

import pytest
from fastapi.testclient import TestClient

from ml.train import MODEL_FILE, train


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    """Train a small model once for the whole test session."""
    out = tmp_path_factory.mktemp("models")
    train(n_samples=4000, seed=7, out_dir=out, verbose=False)
    return out


@pytest.fixture(scope="session")
def client(model_dir):
    os.environ["MODEL_PATH"] = str(model_dir / MODEL_FILE)
    from app.main import app

    with TestClient(app) as c:  # "with" runs the startup code that loads the model
        yield c


SAFE_READING = {
    "voltage_v": 3.72,
    "current_a": 2.1,
    "temperature_c": 31.5,
    "ambient_temp_c": 28.0,
    "temp_rise_rate_c_per_min": 0.1,
    "internal_resistance_mohm": 30.0,
    "gas_ppm": 6.0,
}

CRITICAL_READING = {
    "voltage_v": 3.3,
    "current_a": 5.0,
    "temperature_c": 92.0,
    "ambient_temp_c": 30.0,
    "temp_rise_rate_c_per_min": 6.0,
    "internal_resistance_mohm": 70.0,
    "gas_ppm": 300.0,
}

WARNING_READING = {
    "voltage_v": 4.32,
    "current_a": 3.0,
    "temperature_c": 42.0,
    "ambient_temp_c": 30.0,
    "temp_rise_rate_c_per_min": 0.9,
    "internal_resistance_mohm": 33.0,
    "gas_ppm": 30.0,
}
