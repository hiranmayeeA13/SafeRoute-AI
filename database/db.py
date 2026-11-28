"""Database connection and operations for SafeRoute AI."""
from sqlalchemy import create_engine, desc
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import SQLAlchemyError
from contextlib import contextmanager
from typing import List, Optional, Dict, Any
from datetime import datetime
import os
import uuid

from config.settings import get_settings
from database.models import (
    Base, Trip, TripEvent, HazardDetection, DriverEvent,
    TelemetryLog, RouteComparisonLog
)
from core.schemas import TripSummary, TripEvent as SchemaTripEvent, AlertSeverity


class DatabaseManager:
    """Manages database connections and operations."""

    def __init__(self, db_path: Optional[str] = None):
        settings = get_settings()
        self.db_path = db_path or settings.database.db_path

        # Ensure data directory exists
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        # Create engine
        self.engine = create_engine(
            f"sqlite:///{self.db_path}",
            echo=False,
            connect_args={"check_same_thread": False}  # Allow multi-thread access
        )

        # Create session factory
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

        # Create tables
        self.init_db()

    def init_db(self) -> None:
        """Initialize database tables."""
        Base.metadata.create_all(self.engine)

    @contextmanager
    def get_session(self) -> Session:
        """Get a database session (context manager)."""
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    # --- Trip Operations ---

    def create_trip(self) -> Trip:
        """Create a new trip record."""
        trip = Trip(
            id=str(uuid.uuid4()),
            start_time=datetime.utcnow(),
        )
        with self.get_session() as session:
            session.add(trip)
            session.flush()
            # Detach from session for return
            session.expunge(trip)
        return trip

    def end_trip(self, trip_id: str, summary: TripSummary) -> bool:
        """Finalize a trip with summary data."""
        with self.get_session() as session:
            trip = session.query(Trip).filter(Trip.id == trip_id).first()
            if not trip:
                return False

            trip.end_time = summary.end_time
            trip.duration_seconds = summary.duration_seconds
            trip.distance_km = summary.distance_km
            trip.avg_speed_kmh = summary.avg_speed_kmh
            trip.max_speed_kmh = summary.max_speed_kmh
            trip.total_hazards = summary.total_hazards
            trip.total_alerts = summary.total_alerts
            trip.overall_safety_score = summary.overall_safety_score
            trip.set_risk_trend(summary.risk_trend)
            trip.set_top_risk_factors(summary.most_frequent_risk_factors)
            trip.updated_at = datetime.utcnow()
            return True

    def get_trip(self, trip_id: str) -> Optional[Trip]:
        """Get a trip by ID."""
        with self.get_session() as session:
            trip = session.query(Trip).filter(Trip.id == trip_id).first()
            if trip:
                session.expunge(trip)
            return trip

    def get_all_trips(self, limit: int = 100, offset: int = 0) -> List[Trip]:
        """Get all trips, most recent first."""
        with self.get_session() as session:
            trips = session.query(Trip).order_by(desc(Trip.start_time)).offset(offset).limit(limit).all()
            for trip in trips:
                session.expunge(trip)
            return trips

    def get_trip_count(self) -> int:
        """Get total number of trips."""
        with self.get_session() as session:
            return session.query(Trip).count()

    def delete_trip(self, trip_id: str) -> bool:
        """Delete a trip and all associated data."""
        with self.get_session() as session:
            trip = session.query(Trip).filter(Trip.id == trip_id).first()
            if trip:
                session.delete(trip)
                return True
            return False

    # --- Trip Event Operations ---

    def add_trip_event(
        self,
        trip_id: str,
        event_type: str,
        severity: AlertSeverity,
        message: str,
        risk_score: float = 0,
        data: Optional[Dict[str, Any]] = None,
    ) -> Optional[TripEvent]:
        """Add an event to a trip."""
        with self.get_session() as session:
            trip = session.query(Trip).filter(Trip.id == trip_id).first()
            if not trip:
                return None

            event = TripEvent(
                trip_id=trip_id,
                event_type=event_type,
                severity=severity.value,
                message=message,
                timestamp=datetime.utcnow(),
                risk_score_at_event=risk_score,
            )
            if data:
                event.set_data(data)

            session.add(event)
            session.flush()
            session.expunge(event)
            return event

    def get_trip_events(self, trip_id: str) -> List[TripEvent]:
        """Get all events for a trip."""
        with self.get_session() as session:
            events = session.query(TripEvent).filter(
                TripEvent.trip_id == trip_id
            ).order_by(TripEvent.timestamp).all()
            for event in events:
                session.expunge(event)
            return events

    # --- Hazard Detection Operations ---

    def log_hazard_detection(
        self,
        hazard_type: str,
        severity: float,
        confidence: float,
        trip_id: Optional[str] = None,
        distance_m: Optional[float] = None,
        relative_velocity_kmh: Optional[float] = None,
        simulated: bool = False,
        bbox: Optional[Dict[str, Any]] = None,
    ) -> HazardDetection:
        """Log a hazard detection."""
        with self.get_session() as session:
            detection = HazardDetection(
                trip_id=trip_id,
                hazard_type=hazard_type,
                severity=severity,
                confidence=confidence,
                distance_m=distance_m,
                relative_velocity_kmh=relative_velocity_kmh,
                simulated=simulated,
                timestamp=datetime.utcnow(),
            )
            if bbox:
                detection.set_bbox(bbox)

            session.add(detection)
            session.flush()
            session.expunge(detection)
            return detection

    def get_hazard_detections(self, trip_id: str) -> List[HazardDetection]:
        """Get all hazard detections for a trip."""
        with self.get_session() as session:
            detections = session.query(HazardDetection).filter(
                HazardDetection.trip_id == trip_id
            ).order_by(HazardDetection.timestamp).all()
            for d in detections:
                session.expunge(d)
            return detections

    # --- Driver Event Operations ---

    def log_driver_event(
        self,
        event_type: str,
        trip_id: Optional[str] = None,
        fatigue_score: Optional[float] = None,
        distraction_score: Optional[float] = None,
        ear_value: Optional[float] = None,
        gaze_deviation: Optional[float] = None,
        head_pitch: Optional[float] = None,
        head_yaw: Optional[float] = None,
        head_roll: Optional[float] = None,
    ) -> DriverEvent:
        """Log a driver monitoring event."""
        with self.get_session() as session:
            event = DriverEvent(
                trip_id=trip_id,
                event_type=event_type,
                fatigue_score=fatigue_score,
                distraction_score=distraction_score,
                ear_value=ear_value,
                gaze_deviation=gaze_deviation,
                head_pitch=head_pitch,
                head_yaw=head_yaw,
                head_roll=head_roll,
                timestamp=datetime.utcnow(),
            )
            session.add(event)
            session.flush()
            session.expunge(event)
            return event

    # --- Telemetry Operations ---

    def log_telemetry(
        self,
        speed_kmh: float,
        trip_id: Optional[str] = None,
        acceleration_ms2: float = 0,
        braking_intensity: float = 0,
        steering_intensity: float = 0,
        lateral_accel_ms2: float = 0,
        gps_lat: Optional[float] = None,
        gps_lon: Optional[float] = None,
    ) -> TelemetryLog:
        """Log vehicle telemetry."""
        with self.get_session() as session:
            log = TelemetryLog(
                trip_id=trip_id,
                speed_kmh=speed_kmh,
                acceleration_ms2=acceleration_ms2,
                braking_intensity=braking_intensity,
                steering_intensity=steering_intensity,
                lateral_accel_ms2=lateral_accel_ms2,
                gps_lat=gps_lat,
                gps_lon=gps_lon,
                timestamp=datetime.utcnow(),
            )
            session.add(log)
            session.flush()
            session.expunge(log)
            return log

    def get_telemetry_logs(self, trip_id: str, limit: int = 1000) -> List[TelemetryLog]:
        """Get telemetry logs for a trip."""
        with self.get_session() as session:
            logs = session.query(TelemetryLog).filter(
                TelemetryLog.trip_id == trip_id
            ).order_by(TelemetryLog.timestamp).limit(limit).all()
            for log in logs:
                session.expunge(log)
            return logs

    # --- Route Comparison Operations ---

    def log_route_comparison(
        self,
        routes: List[Dict[str, Any]],
        recommended_route_id: Optional[str],
        explanation: str,
        trip_id: Optional[str] = None,
    ) -> RouteComparisonLog:
        """Log a route comparison."""
        with self.get_session() as session:
            log = RouteComparisonLog(
                trip_id=trip_id,
                recommended_route_id=recommended_route_id,
                explanation=explanation,
                timestamp=datetime.utcnow(),
            )
            log.set_routes(routes)
            session.add(log)
            session.flush()
            session.expunge(log)
            return log

    # --- Analytics / Export ---

    def get_trip_summary_data(self, trip_id: str) -> Optional[Dict[str, Any]]:
        """Get complete trip data for export."""
        with self.get_session() as session:
            trip = session.query(Trip).filter(Trip.id == trip_id).first()
            if not trip:
                return None

            events = session.query(TripEvent).filter(
                TripEvent.trip_id == trip_id
            ).order_by(TripEvent.timestamp).all()

            hazards = session.query(HazardDetection).filter(
                HazardDetection.trip_id == trip_id
            ).order_by(HazardDetection.timestamp).all()

            driver_events = session.query(DriverEvent).filter(
                DriverEvent.trip_id == trip_id
            ).order_by(DriverEvent.timestamp).all()

            telemetry = session.query(TelemetryLog).filter(
                TelemetryLog.trip_id == trip_id
            ).order_by(TelemetryLog.timestamp).all()

            route_comparisons = session.query(RouteComparisonLog).filter(
                RouteComparisonLog.trip_id == trip_id
            ).order_by(RouteComparisonLog.timestamp).all()

            return {
                "trip": {
                    "id": trip.id,
                    "start_time": trip.start_time.isoformat() if trip.start_time else None,
                    "end_time": trip.end_time.isoformat() if trip.end_time else None,
                    "duration_seconds": trip.duration_seconds,
                    "distance_km": trip.distance_km,
                    "avg_speed_kmh": trip.avg_speed_kmh,
                    "max_speed_kmh": trip.max_speed_kmh,
                    "total_hazards": trip.total_hazards,
                    "total_alerts": trip.total_alerts,
                    "overall_safety_score": trip.overall_safety_score,
                    "risk_trend": trip.get_risk_trend(),
                    "top_risk_factors": trip.get_top_risk_factors(),
                },
                "events": [
                    {
                        "event_type": e.event_type,
                        "severity": e.severity,
                        "message": e.message,
                        "timestamp": e.timestamp.isoformat(),
                        "risk_score_at_event": e.risk_score_at_event,
                        "data": e.get_data(),
                    }
                    for e in events
                ],
                "hazards": [
                    {
                        "hazard_type": h.hazard_type,
                        "severity": h.severity,
                        "confidence": h.confidence,
                        "distance_m": h.distance_m,
                        "relative_velocity_kmh": h.relative_velocity_kmh,
                        "simulated": h.simulated,
                        "timestamp": h.timestamp.isoformat(),
                        "bbox": h.get_bbox(),
                    }
                    for h in hazards
                ],
                "driver_events": [
                    {
                        "event_type": d.event_type,
                        "fatigue_score": d.fatigue_score,
                        "distraction_score": d.distraction_score,
                        "ear_value": d.ear_value,
                        "gaze_deviation": d.gaze_deviation,
                        "head_pitch": d.head_pitch,
                        "head_yaw": d.head_yaw,
                        "head_roll": d.head_roll,
                        "timestamp": d.timestamp.isoformat(),
                    }
                    for d in driver_events
                ],
                "telemetry": [
                    {
                        "speed_kmh": t.speed_kmh,
                        "acceleration_ms2": t.acceleration_ms2,
                        "braking_intensity": t.braking_intensity,
                        "steering_intensity": t.steering_intensity,
                        "lateral_accel_ms2": t.lateral_accel_ms2,
                        "gps_lat": t.gps_lat,
                        "gps_lon": t.gps_lon,
                        "timestamp": t.timestamp.isoformat(),
                    }
                    for t in telemetry
                ],
                "route_comparisons": [
                    {
                        "recommended_route_id": r.recommended_route_id,
                        "explanation": r.explanation,
                        "timestamp": r.timestamp.isoformat(),
                        "routes": r.get_routes(),
                    }
                    for r in route_comparisons
                ],
            }


# Global database manager instance
_db_manager: Optional[DatabaseManager] = None


def get_db_manager() -> DatabaseManager:
    """Get the global database manager instance."""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager


def init_database(db_path: Optional[str] = None) -> DatabaseManager:
    """Initialize the database with a specific path."""
    global _db_manager
    _db_manager = DatabaseManager(db_path)
    return _db_manager