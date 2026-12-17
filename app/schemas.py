"""Request and response models. Field limits reject physically impossible readings."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class BatteryReading(BaseModel):
    """One telemetry reading from a single Li-ion cell."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "voltage_v": 3.72,
                "current_a": 2.1,
                "temperature_c": 31.5,
                "ambient_temp_c": 28.0,
                "temp_rise_rate_c_per_min": 0.1,
                "internal_resistance_mohm": 30.0,
                "gas_ppm": 6.0,
            }
        }
    )

    voltage_v: float = Field(..., ge=0, le=5, description="Cell voltage (V)")
    current_a: float = Field(..., ge=-50, le=50, description="Current (A); positive = charging")
    temperature_c: float = Field(..., ge=-40, le=200, description="Cell surface temperature (C)")
    ambient_temp_c: float = Field(..., ge=-40, le=70, description="Ambient temperature (C)")
    temp_rise_rate_c_per_min: float = Field(
        ..., ge=-20, le=60, description="Rate of temperature change (C/min)"
    )
    internal_resistance_mohm: float = Field(..., ge=0, le=500, description="Internal resistance (milliohm)")
    gas_ppm: float = Field(..., ge=0, le=5000, description="VOC / vent gas concentration (ppm)")


class SafetyLevel(StrEnum):
    SAFE = "SAFE"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class Prediction(BaseModel):
    safety_level: SafetyLevel
    confidence: float = Field(..., description="Probability of the predicted class")
    probabilities: dict[SafetyLevel, float]
    recommended_action: str


class BatchRequest(BaseModel):
    readings: list[BatteryReading] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    summary: dict[SafetyLevel, int]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None


class ModelInfo(BaseModel):
    model_version: str
    selected_model: str
    features: list[str]
    labels: list[SafetyLevel]
    test_metrics: dict[str, float]
