"""Pydantic models for cross-module data contracts in SafeRoute AI."""
from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any, Literal
from datetime import datetime
from enum import Enum


class RiskLevel(str, Enum):
    """Risk level classification."""
    LOW = "Low"
    MODERATE = "Moderate"
    HIGH = "High"
    CRITICAL = "Critical"


class AlertSeverity(str, Enum):
    """Alert severity levels (map 1:1 to risk levels)."""
    INFO = "Info"          # Low
    WARNING = "Warning"    # Moderate
    DANGER = "Danger"      # High
    CRITICAL = "Critical"  # Critical


class HazardType(str, Enum):
    """Types of road hazards."""
    PERSON = "person"
    BICYCLE = "bicycle"
    MOTORCYCLE = "motorcycle"
    CAR = "car"
    BUS = "bus"
    TRUCK = "truck"
    TRAFFIC_LIGHT = "traffic_light"
    STOP_SIGN = "stop_sign"
    POTHOLE = "pothole"
    DEBRIS = "debris"
    CONSTRUCTION = "construction"
    UNKNOWN = "unknown"


class SignalSource(str, Enum):
    """Source of a signal."""
    HAZARD_DETECTOR = "hazard_detector"
    TELEMETRY = "telemetry"
    ENVIRONMENT = "environment"
    SIMULATED = "simulated"


class BoundingBox(BaseModel):
    """Bounding box for detected objects."""
    x: float = Field(ge=0, le=1, description="Normalized x center (0-1)")
    y: float = Field(ge=0, le=1, description="Normalized y center (0-1)")
    width: float = Field(ge=0, le=1, description="Normalized width (0-1)")
    height: float = Field(ge=0, le=1, description="Normalized height (0-1)")
    confidence: float = Field(ge=0, le=1, description="Detection confidence")

    @property
    def x1(self) -> float:
        return self.x - self.width / 2

    @property
    def y1(self) -> float:
        return self.y - self.height / 2

    @property
    def x2(self) -> float:
        return self.x + self.width / 2

    @property
    def y2(self) -> float:
        return self.y + self.height / 2


class VehicleSignal(BaseModel):
    """Vehicle telemetry signal."""
    speed_kmh: float = Field(ge=0, description="Vehicle speed in km/h")
    acceleration_ms2: float = Field(default=0.0, description="Longitudinal acceleration in m/s²")
    braking_intensity: float = Field(ge=0, le=1, description="Braking intensity (0-1)")
    steering_intensity: float = Field(ge=0, le=1, description="Steering/turning intensity (0-1)")
    lateral_accel_ms2: float = Field(default=0.0, description="Lateral acceleration in m/s²")
    gps_lat: Optional[float] = Field(default=None, description="GPS latitude")
    gps_lon: Optional[float] = Field(default=None, description="GPS longitude")
    gps_accuracy: Optional[float] = Field(default=None, description="GPS accuracy in meters")
    heading_deg: Optional[float] = Field(default=None, description="Vehicle heading in degrees")
    timestamp: datetime = Field(default_factory=datetime.now)
    source: SignalSource = SignalSource.TELEMETRY
    confidence: float = Field(default=1.0, ge=0, le=1, description="Signal confidence")

    # Derived risk indicators
    is_speeding: bool = Field(default=False, description="Exceeds safe speed for context")
    is_hard_braking: bool = Field(default=False, description="Hard braking detected")
    is_hard_acceleration: bool = Field(default=False, description="Hard acceleration detected")
    is_sharp_turn: bool = Field(default=False, description="Sharp turn detected")


class HazardSignal(BaseModel):
    """Road hazard detection signal."""
    hazard_type: HazardType = Field(description="Type of hazard detected")
    severity: float = Field(ge=0, le=100, description="Hazard severity (0-100)")
    confidence: float = Field(ge=0, le=1, description="Detection confidence")
    bbox: Optional[BoundingBox] = Field(default=None, description="Bounding box in normalized coordinates")
    distance_estimate_m: Optional[float] = Field(default=None, description="Estimated distance in meters")
    relative_velocity_kmh: Optional[float] = Field(default=None, description="Relative velocity in km/h")
    timestamp: datetime = Field(default_factory=datetime.now)
    source: SignalSource = SignalSource.HAZARD_DETECTOR
    simulated: bool = Field(default=False, description="Whether this is a simulated hazard")

    # Context
    is_vulnerable_road_user: bool = Field(default=False, description="Is pedestrian/cyclist/motorcyclist")
    is_static: bool = Field(default=False, description="Is static hazard (pothole, debris)")
    time_to_collision_s: Optional[float] = Field(default=None, description="Estimated time to collision")


class EnvironmentSignal(BaseModel):
    """Environmental/traffic signal."""
    traffic_density: float = Field(ge=0, le=1, description="Traffic density (0-1)")
    weather_visibility: float = Field(ge=0, le=1, description="Visibility (0-1, 1=clear)")
    road_condition: float = Field(ge=0, le=1, description="Road condition (0-1, 1=good)")
    ambient_light: float = Field(ge=0, le=1, description="Ambient light level (0-1)")
    timestamp: datetime = Field(default_factory=datetime.now)
    source: SignalSource = SignalSource.ENVIRONMENT
    confidence: float = Field(default=0.8, ge=0, le=1)


class ContributingFactor(BaseModel):
    """A factor contributing to risk score."""
    name: str = Field(description="Human-readable factor name")
    signal_source: SignalSource = Field(description="Which module produced this")
    raw_value: float = Field(description="Raw signal value (0-100)")
    weight: float = Field(ge=0, le=1, description="Weight applied to this factor")
    contribution: float = Field(description="Weighted contribution to overall score")
    confidence: float = Field(ge=0, le=1, description="Confidence in this factor")
    description: str = Field(description="Human-readable explanation")


class RiskResult(BaseModel):
    """Result of risk engine calculation."""
    overall_score: float = Field(ge=0, le=100, description="Overall risk score (0-100)")
    risk_level: RiskLevel = Field(description="Risk level classification")
    contributing_factors: List[ContributingFactor] = Field(default_factory=list)
    signals_available: int = Field(default=0, description="Number of signals available")
    signals_expected: int = Field(default=3, description="Number of signals expected")
    confidence: float = Field(ge=0, le=1, description="Overall confidence/completeness")
    explanation: str = Field(description="Natural language risk explanation")
    timestamp: datetime = Field(default_factory=datetime.now)

    # Component scores (for debugging/transparency)
    vehicle_behavior_score: float = Field(default=0, ge=0, le=100)
    road_hazard_score: float = Field(default=0, ge=0, le=100)
    traffic_env_score: float = Field(default=0, ge=0, le=100)

    @property
    def completeness(self) -> float:
        """Data completeness ratio."""
        if self.signals_expected == 0:
            return 1.0
        return min(1.0, self.signals_available / self.signals_expected)


class Alert(BaseModel):
    """Safety alert."""
    id: str = Field(description="Unique alert identifier")
    severity: AlertSeverity = Field(description="Alert severity")
    category: str = Field(description="Alert category (braking, speeding, hazard, collision, etc.)")
    message: str = Field(description="Human-readable alert message")
    reason: str = Field(description="Technical reason for the alert")
    corrective_action: Optional[str] = Field(default=None, description="Recommended corrective intervention for the driver")
    timestamp: datetime = Field(default_factory=datetime.now)
    source_signal: SignalSource = Field(description="Which signal triggered this")
    cooldown_until: Optional[datetime] = Field(default=None, description="Cooldown expiry")
    acknowledged: bool = Field(default=False, description="Whether user acknowledged")
    dismissed: bool = Field(default=False, description="Whether user dismissed")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional context")


class RouteOption(BaseModel):
    """A route option for comparison."""
    route_id: str = Field(description="Unique route identifier")
    name: str = Field(description="Route name/description")
    distance_km: float = Field(ge=0, description="Distance in kilometers")
    duration_min: float = Field(ge=0, description="Estimated duration in minutes")
    hazard_count: int = Field(default=0, ge=0, description="Number of hazards on route")
    hazard_exposure_score: float = Field(default=0, ge=0, le=100, description="Hazard exposure (0-100)")
    traffic_risk_score: float = Field(default=0, ge=0, le=100, description="Traffic risk (0-100)")
    driver_safety_score: float = Field(default=50, ge=0, le=100, description="Driver safety factor (0-100)")
    safety_score: float = Field(default=50, ge=0, le=100, description="Overall route safety score (0-100)")
    is_recommended: bool = Field(default=False, description="Whether this is the recommended route")
    simulated: bool = Field(default=True, description="Whether route data is simulated")
    geometry: Optional[List[List[float]]] = Field(default=None, description="Route geometry as [lat, lon] pairs")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RouteComparison(BaseModel):
    """Route comparison result."""
    routes: List[RouteOption] = Field(default_factory=list)
    recommended_route_id: Optional[str] = Field(default=None)
    comparison_timestamp: datetime = Field(default_factory=datetime.now)
    explanation: str = Field(default="", description="Why the recommended route was chosen")


class TripEvent(BaseModel):
    """A single event during a trip."""
    event_id: str = Field(description="Unique event identifier")
    trip_id: str = Field(description="Trip identifier")
    event_type: str = Field(description="Type of event (alert, hazard, telemetry, etc.)")
    severity: AlertSeverity = Field(description="Event severity")
    message: str = Field(description="Event description")
    timestamp: datetime = Field(default_factory=datetime.now)
    data: Dict[str, Any] = Field(default_factory=dict, description="Event-specific data")
    risk_score_at_event: float = Field(default=0, ge=0, le=100)


class TripSummary(BaseModel):
    """Summary of a completed trip."""
    trip_id: str = Field(description="Unique trip identifier")
    start_time: datetime = Field(description="Trip start time")
    end_time: Optional[datetime] = Field(default=None, description="Trip end time")
    duration_seconds: float = Field(default=0, ge=0, description="Trip duration in seconds")
    distance_km: float = Field(default=0, ge=0, description="Total distance in km")
    avg_speed_kmh: float = Field(default=0, ge=0, description="Average speed in km/h")
    max_speed_kmh: float = Field(default=0, ge=0, description="Maximum speed in km/h")
    total_hazards: int = Field(default=0, ge=0, description="Total hazards detected")
    total_alerts: int = Field(default=0, ge=0, description="Total alerts generated")
    overall_safety_score: float = Field(default=50, ge=0, le=100, description="Overall trip safety score")
    risk_trend: List[float] = Field(default_factory=list, description="Risk score over time")
    most_frequent_risk_factors: List[str] = Field(default_factory=list, description="Top risk factors")
    events: List[TripEvent] = Field(default_factory=list, description="All trip events")


class DemoStep(BaseModel):
    """A step in the demonstration scenario."""
    step_number: int = Field(ge=1, description="Step number")
    name: str = Field(description="Step name")
    description: str = Field(description="What happens in this step")
    duration_seconds: float = Field(default=5.0, ge=0, description="How long this step takes")
    expected_risk_level: RiskLevel = Field(description="Expected risk level after this step")
    telemetry_overrides: Dict[str, Any] = Field(default_factory=dict, description="Telemetry values for this step")
    hazard_injection: Optional[HazardSignal] = Field(default=None, description="Hazard to inject")
    driver_state: Optional[Dict[str, Any]] = Field(default=None, description="Driver state for this step")


class DemoScenario(BaseModel):
    """Complete demonstration scenario."""
    scenario_id: str = Field(description="Unique scenario identifier")
    name: str = Field(description="Scenario name")
    description: str = Field(description="Scenario description")
    steps: List[DemoStep] = Field(default_factory=list)
    total_duration_seconds: float = Field(default=0, description="Total scenario duration")
    simulated: bool = Field(default=True, description="Always true for demo scenarios")