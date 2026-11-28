"""Configuration settings for SafeRoute AI."""
from pydantic import BaseModel, Field
from typing import Optional
import os


class HazardDetectionSettings(BaseModel):
    """Settings for road hazard detection."""
    confidence_threshold: float = Field(default=0.5, description="Minimum confidence for detections")
    nms_threshold: float = Field(default=0.4, description="Non-maximum suppression threshold")
    input_size: tuple = Field(default=(416, 416), description="Model input size")

    # Hazard severity mapping (class -> base severity 0-100)
    hazard_severity: dict = Field(default_factory=lambda: {
        "person": 85,
        "bicycle": 60,
        "motorcycle": 70,
        "car": 50,
        "bus": 55,
        "truck": 60,
        "traffic light": 30,
        "stop sign": 40,
        "pothole": 75,
        "debris": 65,
        "construction": 55,
    })


class TelemetrySettings(BaseModel):
    """Settings for vehicle telemetry."""
    max_speed_kmh: float = Field(default=120.0, description="Maximum expected speed")
    safe_speed_urban_kmh: float = Field(default=50.0, description="Safe urban speed limit")
    safe_speed_highway_kmh: float = Field(default=80.0, description="Safe highway speed limit")

    # Acceleration thresholds (m/s^2)
    hard_braking_threshold: float = Field(default=-4.0, description="Hard braking threshold")
    hard_acceleration_threshold: float = Field(default=3.5, description="Hard acceleration threshold")
    sharp_turn_threshold: float = Field(default=2.5, description="Sharp turn lateral acceleration threshold")

    # Simulator defaults
    sim_update_interval_ms: int = Field(default=100, description="Simulation update interval")
    sim_default_speed_kmh: float = Field(default=40.0, description="Default simulation speed")


class RiskEngineSettings(BaseModel):
    """Settings for the predictive risk engine."""
    # Default weights (must sum to 1.0)
    weight_vehicle_behavior: float = Field(default=0.40, description="Weight for vehicle behavior risk")
    weight_road_hazard: float = Field(default=0.40, description="Weight for road hazard risk")
    weight_traffic_env: float = Field(default=0.20, description="Weight for traffic/environmental risk")

    # Risk level thresholds
    risk_low_max: int = Field(default=24, description="Maximum score for Low risk")
    risk_moderate_max: int = Field(default=49, description="Maximum score for Moderate risk")
    risk_high_max: int = Field(default=74, description="Maximum score for High risk")
    # 75-100 = Critical

    # Score calculation
    min_confidence_for_weight: float = Field(default=0.3, description="Minimum confidence to include signal")
    score_smoothing_alpha: float = Field(default=0.3, description="EMA smoothing factor for risk score")


class AlertSettings(BaseModel):
    """Settings for safety alerts."""
    cooldown_seconds: dict = Field(default_factory=lambda: {
        "hard_braking": 8,
        "speeding": 10,
        "hazard": 12,
        "high_risk": 15,
        "route": 30,
    })

    # Audio settings
    enable_audio: bool = Field(default=True, description="Enable audio alerts")
    audio_volume: float = Field(default=0.7, description="Audio volume (0-1)")


class RouteSettings(BaseModel):
    """Settings for route planning."""
    # Route safety scoring weights
    weight_distance: float = Field(default=0.20, description="Weight for distance")
    weight_time: float = Field(default=0.15, description="Weight for travel time")
    weight_hazard_exposure: float = Field(default=0.35, description="Weight for hazard exposure")
    weight_traffic_risk: float = Field(default=0.20, description="Weight for traffic risk")
    weight_driver_safety: float = Field(default=0.10, description="Weight for driver safety factors")

    max_routes_to_compare: int = Field(default=5, description="Maximum routes to compare")


class DatabaseSettings(BaseModel):
    """Settings for database."""
    db_path: str = Field(default="data/saferoute.db", description="SQLite database path")
    backup_interval_hours: int = Field(default=24, description="Backup interval")


class AppSettings(BaseModel):
    """Main application settings."""
    app_name: str = Field(default="SafeRoute AI", description="Application name")
    version: str = Field(default="1.0.0", description="Application version")
    debug: bool = Field(default=False, description="Debug mode")

    # Sub-settings
    hazard_detection: HazardDetectionSettings = Field(default_factory=HazardDetectionSettings)
    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)
    risk_engine: RiskEngineSettings = Field(default_factory=RiskEngineSettings)
    alerts: AlertSettings = Field(default_factory=AlertSettings)
    routes: RouteSettings = Field(default_factory=RouteSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)

    # UI settings
    theme: str = Field(default="dark", description="UI theme")
    demo_mode: bool = Field(default=True, description="Enable demo scenario")

    # Paths
    model_dir: str = Field(default="models", description="Directory for ML models")
    assets_dir: str = Field(default="assets", description="Directory for assets")
    data_dir: str = Field(default="data", description="Directory for data files")


# Global settings instance
_settings: Optional[AppSettings] = None


def get_settings() -> AppSettings:
    """Get the global settings instance (singleton)."""
    global _settings
    if _settings is None:
        _settings = AppSettings()
    return _settings


def reload_settings() -> AppSettings:
    """Reload settings from environment/config."""
    global _settings
    _settings = AppSettings()
    return _settings