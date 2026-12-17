# Battery Safety Prediction API

![CI](https://github.com/Manisha-hub7/battery-safety-api/actions/workflows/ci.yml/badge.svg)

A machine learning service that classifies lithium-ion battery telemetry as **SAFE**, **WARNING** or **CRITICAL**, giving early warning of thermal runaway.

It extends my hardware project **ABSL (Abstract Battery Safety Level Monitoring System)**, where an ESP32 streams voltage, temperature and gas readings over Wi-Fi. This project adds the software side: a trained classifier, a REST API that a device can call, automated tests, a Docker image, and a CI pipeline.

## Architecture

```mermaid
flowchart LR
    A[Battery monitor<br/>ESP32 / simulator] -->|JSON over HTTP| B[FastAPI service]
    B --> C[Input validation<br/>Pydantic]
    C --> D[Feature engineering]
    D --> E[Random Forest model]
    E --> F[SAFE / WARNING / CRITICAL<br/>+ recommended action]
    G[ml/train.py] -->|trains and saves| E
```

| Part | What it does |
|---|---|
| `ml/simulate.py` | Generates realistic cell telemetry for normal use, overcharge, overheating, aged cells, high current and thermal-runaway precursors |
| `ml/features.py` | Adds derived features: self-heating above ambient and electrical power |
| `ml/train.py` | Trains a Logistic Regression baseline and a Random Forest, evaluates both on a held-out test set, and saves the best one |
| `app/` | FastAPI service: validation, model loading at startup, prediction endpoints, request logging |
| `tests/` | 18 pytest tests covering data, features, model quality and every API endpoint |
| `Dockerfile` | Builds a container that trains the model at build time and runs as a non-root user |
| `.github/workflows/ci.yml` | On every push: lint, run tests, build the Docker image, and smoke-test the running container |

## Results

Test set: 4,000 readings (20% held out, stratified).

| Model | Accuracy | Macro F1 | CRITICAL recall |
|---|---|---|---|
| Logistic Regression (baseline) | 94.3% | 0.931 | 94.2% |
| **Random Forest (selected)** | **98.0%** | **0.969** | **94.2%** |

Confusion matrix for the Random Forest (rows are the true class):

|  | Pred SAFE | Pred WARNING | Pred CRITICAL |
|---|---|---|---|
| **SAFE** | 2747 | 24 | 2 |
| **WARNING** | 25 | 780 | 7 |
| **CRITICAL** | 14 | 10 | 391 |

**Why CRITICAL recall matters most:** missing a real thermal-runaway event is far more costly than a false alarm, so recall on CRITICAL is tracked separately. The test suite fails if it drops below 88%. Part of the remaining error comes from the 2% of training labels that are deliberately flipped to imitate imperfect real-world labels.

> **Data note:** the training data is simulated. The scenarios follow commonly cited Li-ion behaviour (about 4.2 V maximum charge voltage, rising temperature and gas release before thermal runaway), but the model has not been validated on real cell measurements.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m ml.train
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000/docs> for the interactive API page, where you can try every endpoint in the browser.

On macOS or Linux, activate with `source .venv/bin/activate` instead.

## Run with Docker

```bash
docker build -t battery-safety-api .
docker run -p 8000:8000 battery-safety-api
```

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service status and whether the model is loaded |
| GET | `/model/info` | Model version, features and test metrics |
| POST | `/predict` | Classify one reading |
| POST | `/predict/batch` | Classify up to 1,000 readings, with a summary count |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"voltage_v": 3.3, "current_a": 5, "temperature_c": 92, "ambient_temp_c": 30,
       "temp_rise_rate_c_per_min": 6, "internal_resistance_mohm": 70, "gas_ppm": 300}'
```

Response:

```json
{
  "safety_level": "CRITICAL",
  "confidence": 1.0,
  "probabilities": {"SAFE": 0.0, "WARNING": 0.0, "CRITICAL": 1.0},
  "recommended_action": "Disconnect charger and load, activate cooling, and isolate the cell immediately."
}
```

Physically impossible readings (for example, 12 V on a single cell) are rejected with HTTP 422.

### Streaming demo

With the API running, simulate a cell heating toward thermal runaway:

```bash
python examples/stream_readings.py
```

```
t=10s  T= 37.1C  dT/dt=0.45  gas=   7.5ppm  ->  SAFE     (98%)
t=11s  T= 42.7C  dT/dt=0.80  gas=  12.0ppm  ->  WARNING  (88%)
t=14s  T= 61.2C  dT/dt=1.85  gas=  43.5ppm  ->  WARNING  (54%)
t=15s  T= 67.8C  dT/dt=2.20  gas=  60.0ppm  ->  CRITICAL (96%)

!! Disconnect charger and load, activate cooling, and isolate the cell immediately.
```

## Testing and code quality

```bash
pytest -v           # 18 tests
ruff check .        # lint
ruff format .       # format
```

## Features used

| Feature | Unit | Why it matters |
|---|---|---|
| `voltage_v` | V | Overcharge (above ~4.2 V) or a sudden drop from an internal short |
| `current_a` | A | Very high charge or discharge current causes heating |
| `temperature_c` | °C | Cell surface temperature |
| `ambient_temp_c` | °C | Separates self-heating from hot weather |
| `temp_rise_rate_c_per_min` | °C/min | A fast rise is the clearest precursor of thermal runaway |
| `internal_resistance_mohm` | mΩ | Rises as cells age or get damaged |
| `gas_ppm` | ppm | Electrolyte venting releases gas before failure |

## Next steps

- Train on real cell data, for example from my ABSL hardware
- Deploy to a cloud service (AWS or GCP)
- Run on Kubernetes with several replicas
- Receive readings through MQTT, the protocol most IoT devices use
- Add drift monitoring to catch real data moving away from the training data

## Project structure

```
battery-safety-api/
├── app/
│   ├── main.py          # FastAPI app and endpoints
│   ├── model.py         # model loading and prediction
│   └── schemas.py       # request/response validation
├── ml/
│   ├── simulate.py      # telemetry simulator
│   ├── features.py      # feature engineering
│   └── train.py         # training and evaluation
├── tests/               # pytest suite
├── examples/
│   └── stream_readings.py
├── .github/workflows/ci.yml
├── Dockerfile
├── requirements.txt
└── requirements-dev.txt
```
