"""Database models for SafeRoute AI using SQLAlchemy."""
from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Text, Boolean,
    ForeignKey, Index, JSON
)
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime
import json

Base = declarative_base()


class Trip(Base):
    """Trip record."""
    __tablename__ = "trips"

    id = Column(String(36), primary_key=True)  # UUID
    start_time = Column(DateTime, nullable=False, default=datetime.utcnow)
    end_time = Column(DateTime, nullable=True)
    duration_seconds = Column(Float, default=0)
    distance_km = Column(Float, default=0)
    avg_speed_kmh = Column(Float, default=0)
    max_speed_kmh = Column(Float, default=0)
    total_hazards = Column(Integer, default=0)
    total_alerts = Column(Integer, default=0)
    overall_safety_score = Column(Float, default=50)
    risk_trend_json = Column(Text, nullable=True)  # JSON array of risk scores
    top_risk_factors_json = Column(Text, nullable=True)  # JSON array of strings
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    events = relationship("TripEvent", back_populates="trip", cascade="all, delete-orphan")

    def set_risk_trend(self, trend: list):
        self.risk_trend_json = json.dumps(trend)

    def get_risk_trend(self) -> list:
        if self.risk_trend_json:
            return json.loads(self.risk_trend_json)
        return []

    def set_top_risk_factors(self, factors: list):
        self.top_risk_factors_json = json.dumps(factors)

    def get_top_risk_factors(self) -> list:
        if self.top_risk_factors_json:
            return json.loads(self.top_risk_factors_json)
        return []


class TripEvent(Base):
    """Individual event during a trip."""
    __tablename__ = "trip_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    trip_id = Column(String(36), ForeignKey("trips.id"), nullable=False, index=True)
    event_type = Column(String(50), nullable=False)
    severity = Column(String(20), nullable=False)
    message = Column(Text, nullable=False)
    timestamp = Column(DateTime, nullable=False, default=datetime.utcnow)
    risk_score_at_event = Column(Float, default=0)
    data_json = Column(Text, nullable=True)  # Additional event data as JSON

    # Relationship
    trip = relationship("Trip", back_populates="events")

    def set_data(self, data: dict):
        self.data_json = json.dumps(data)

    def get_data(self) -> dict:
        if self.data_json:
            return json.loads(self.data_json)
        return {}


class HazardDetection(Base):
    """Logged hazard detections."""
    __tablename__ = "hazard_detections"

    id = Column(Integer, primary_key=True, autoincrement=True)
    trip_id = Column(String(36), ForeignKey("trips.id"), nullable=True, index=True)
    hazard_type = Column(String(50), nullable=False)
    severity = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False)
    distance_m = Column(Float, nullable=True)
    relative_velocity_kmh = Column(Float, nullable=True)
    simulated = Column(Boolean, default=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    bbox_json = Column(Text, nullable=True)  # Bounding box as JSON

    def set_bbox(self, bbox: dict):
        self.bbox_json = json.dumps(bbox)

    def get_bbox(self) -> dict:
        if self.bbox_json:
            return json.loads(self.bbox_json)
        return {}


class DriverEvent(Base):
    """Logged driver monitoring events."""
    __tablename__ = "driver_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    trip_id = Column(String(36), ForeignKey("trips.id"), nullable=True, index=True)
    event_type = Column(String(50), nullable=False)  # drowsiness, distraction, etc.
    fatigue_score = Column(Float, nullable=True)
    distraction_score = Column(Float, nullable=True)
    ear_value = Column(Float, nullable=True)
    gaze_deviation = Column(Float, nullable=True)
    head_pitch = Column(Float, nullable=True)
    head_yaw = Column(Float, nullable=True)
    head_roll = Column(Float, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)


class TelemetryLog(Base):
    """Logged vehicle telemetry."""
    __tablename__ = "telemetry_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    trip_id = Column(String(36), ForeignKey("trips.id"), nullable=True, index=True)
    speed_kmh = Column(Float, nullable=False)
    acceleration_ms2 = Column(Float, default=0)
    braking_intensity = Column(Float, default=0)
    steering_intensity = Column(Float, default=0)
    lateral_accel_ms2 = Column(Float, default=0)
    gps_lat = Column(Float, nullable=True)
    gps_lon = Column(Float, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)


class RouteComparisonLog(Base):
    """Logged route comparisons."""
    __tablename__ = "route_comparisons"

    id = Column(Integer, primary_key=True, autoincrement=True)
    trip_id = Column(String(36), ForeignKey("trips.id"), nullable=True, index=True)
    recommended_route_id = Column(String(36), nullable=True)
    routes_json = Column(Text, nullable=False)  # Full route data as JSON
    explanation = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)

    def set_routes(self, routes: list):
        self.routes_json = json.dumps(routes)

    def get_routes(self) -> list:
        if self.routes_json:
            return json.loads(self.routes_json)
        return []


# Indexes for common queries
Index("ix_trips_start_time", Trip.start_time)
Index("ix_trip_events_trip_timestamp", TripEvent.trip_id, TripEvent.timestamp)
Index("ix_hazard_detections_trip_timestamp", HazardDetection.trip_id, HazardDetection.timestamp)
Index("ix_driver_events_trip_timestamp", DriverEvent.trip_id, DriverEvent.timestamp)
Index("ix_telemetry_logs_trip_timestamp", TelemetryLog.trip_id, TelemetryLog.timestamp)