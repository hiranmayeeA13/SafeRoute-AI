"""Unit tests for the Risk Engine."""
import pytest
from datetime import datetime
from core.schemas import (
    VehicleSignal, HazardSignal, EnvironmentSignal,
    RiskLevel, SignalSource, HazardType, BoundingBox
)
from core.risk_engine import RiskEngine
from core.route_engine import RouteEngine, RouteOption


class TestRiskEngine:
    """Test cases for RiskEngine."""

    @pytest.fixture
    def engine(self):
        return RiskEngine()

    @pytest.fixture
    def sample_vehicle_signal(self):
        return VehicleSignal(
            speed_kmh=50.0,
            acceleration_ms2=0.5,
            braking_intensity=0.1,
            steering_intensity=0.1,
            lateral_accel_ms2=0.5,
            timestamp=datetime.now(),
            source=SignalSource.TELEMETRY,
            confidence=1.0,
            is_speeding=False,
            is_hard_braking=False,
            is_hard_acceleration=False,
            is_sharp_turn=False,
        )

    @pytest.fixture
    def sample_hazard_signals(self):
        return [
            HazardSignal(
                hazard_type=HazardType.PERSON,
                severity=80.0,
                confidence=0.9,
                bbox=BoundingBox(x=0.5, y=0.5, width=0.2, height=0.3, confidence=0.9),
                distance_estimate_m=15.0,
                simulated=False,
                is_vulnerable_road_user=True,
            )
        ]

    @pytest.fixture
    def sample_environment_signal(self):
        return EnvironmentSignal(
            traffic_density=0.3,
            weather_visibility=0.9,
            road_condition=0.8,
            ambient_light=0.8,
            timestamp=datetime.now(),
            source=SignalSource.ENVIRONMENT,
            confidence=0.8,
        )

    def test_all_signals_present(self, engine, sample_vehicle_signal,
                                  sample_hazard_signals, sample_environment_signal):
        result = engine.calculate_risk(
            vehicle_signal=sample_vehicle_signal,
            hazard_signals=sample_hazard_signals,
            environment_signal=sample_environment_signal,
        )

        assert result is not None
        assert 0 <= result.overall_score <= 100
        assert result.risk_level in RiskLevel
        assert len(result.contributing_factors) == 3
        assert result.signals_available == 3
        assert result.confidence > 0

    def test_missing_signals_renormalization(self, engine, sample_vehicle_signal):
        result = engine.calculate_risk(vehicle_signal=sample_vehicle_signal)
        assert result.signals_available == 1
        assert 0 <= result.overall_score <= 100

    def test_all_zero_signals(self, engine):
        vehicle = VehicleSignal(
            speed_kmh=30, acceleration_ms2=0, braking_intensity=0,
            steering_intensity=0, lateral_accel_ms2=0,
            timestamp=datetime.now(), source=SignalSource.TELEMETRY,
            confidence=1.0
        )

        result = engine.calculate_risk(vehicle_signal=vehicle)
        assert result.overall_score == 0
        assert result.risk_level == RiskLevel.LOW

    def test_all_max_signals(self, engine):
        vehicle = VehicleSignal(
            speed_kmh=120, acceleration_ms2=5, braking_intensity=1,
            steering_intensity=1, lateral_accel_ms2=5,
            timestamp=datetime.now(), source=SignalSource.TELEMETRY,
            confidence=1.0, is_speeding=True, is_hard_braking=True,
            is_hard_acceleration=True, is_sharp_turn=True
        )
        hazards = [
            HazardSignal(
                hazard_type=HazardType.PERSON, severity=100, confidence=1.0,
                distance_estimate_m=5, simulated=False, is_vulnerable_road_user=True
            )
        ]
        env = EnvironmentSignal(
            traffic_density=1.0, weather_visibility=0.0, road_condition=0.0, ambient_light=0.0,
            timestamp=datetime.now(), source=SignalSource.ENVIRONMENT, confidence=1.0
        )

        result = engine.calculate_risk(
            vehicle_signal=vehicle, hazard_signals=hazards, environment_signal=env
        )
        assert result.overall_score == 100
        assert result.risk_level == RiskLevel.CRITICAL

    def test_explanation_generation(self, engine, sample_vehicle_signal,
                                     sample_hazard_signals, sample_environment_signal):
        result = engine.calculate_risk(
            vehicle_signal=sample_vehicle_signal,
            hazard_signals=sample_hazard_signals,
            environment_signal=sample_environment_signal,
        )
        assert result.explanation
        assert len(result.explanation) > 10
        explanation_lower = result.explanation.lower()
        assert any(keyword in explanation_lower for keyword in
                   ['vehicle', 'hazard', 'traffic', 'environment', 'person'])

    def test_factor_contributions_sum(self, engine, sample_vehicle_signal,
                                       sample_hazard_signals, sample_environment_signal):
        result = engine.calculate_risk(
            vehicle_signal=sample_vehicle_signal,
            hazard_signals=sample_hazard_signals,
            environment_signal=sample_environment_signal,
        )
        for factor in result.contributing_factors:
            assert factor.contribution >= 0
            assert factor.weight > 0

    def test_temporal_smoothing(self, engine, sample_vehicle_signal):
        result1 = engine.calculate_risk(vehicle_signal=sample_vehicle_signal)
        result2 = engine.calculate_risk(vehicle_signal=sample_vehicle_signal)
        assert result1.overall_score == result2.overall_score

    def test_confidence_calculation(self, engine, sample_vehicle_signal, sample_hazard_signals):
        result = engine.calculate_risk(
            vehicle_signal=sample_vehicle_signal,
            hazard_signals=sample_hazard_signals,
        )
        assert 0.5 < result.confidence < 0.75

    def test_vehicle_risk_calculation(self, engine):
        vehicle = VehicleSignal(
            speed_kmh=90, acceleration_ms2=0, braking_intensity=0,
            steering_intensity=0, lateral_accel_ms2=0,
            timestamp=datetime.now(), source=SignalSource.TELEMETRY,
            confidence=1.0, is_speeding=True
        )
        result = engine.calculate_risk(vehicle_signal=vehicle)
        assert result.vehicle_behavior_score > 20

    def test_hazard_risk_calculation(self, engine):
        hazards = [
            HazardSignal(hazard_type=HazardType.PERSON, severity=80, confidence=0.9,
                         distance_estimate_m=10, simulated=False, is_vulnerable_road_user=True),
            HazardSignal(hazard_type=HazardType.CAR, severity=50, confidence=0.8,
                         distance_estimate_m=30, simulated=False),
        ]
        result = engine.calculate_risk(hazard_signals=hazards)
        assert result.road_hazard_score > 0
        assert len(result.contributing_factors) >= 1

    def test_empty_hazard_list(self, engine):
        result = engine.calculate_risk(hazard_signals=[])
        assert result.road_hazard_score == 0


class TestRouteEngine:
    """Test cases for RouteEngine."""

    @pytest.fixture
    def route_engine(self):
        return RouteEngine()

    def test_safest_route_recommended(self, route_engine):
        routes = [
            RouteOption(route_id="r1", name="Short but risky", distance_km=10, duration_min=15,
                        hazard_count=5, hazard_exposure_score=80, traffic_risk_score=70,
                        driver_safety_score=40, simulated=True),
            RouteOption(route_id="r2", name="Longer but safe", distance_km=15, duration_min=25,
                        hazard_count=0, hazard_exposure_score=10, traffic_risk_score=15,
                        driver_safety_score=80, simulated=True),
        ]
        comparison = route_engine.compare_routes(routes)
        assert comparison.recommended_route_id == "r2"
        assert comparison.routes[0].route_id == "r2"

    def test_route_safety_scoring(self, route_engine):
        route = RouteOption(
            route_id="test", name="Test", distance_km=10, duration_min=20,
            hazard_count=0, hazard_exposure_score=10, traffic_risk_score=10,
            driver_safety_score=90, simulated=True
        )
        comparison = route_engine.compare_routes([route])
        assert comparison.routes[0].safety_score > 80

    def test_explanation_generation(self, route_engine):
        routes = [
            RouteOption(route_id="r1", name="Route A", distance_km=10, duration_min=15,
                        hazard_count=3, hazard_exposure_score=60, traffic_risk_score=50,
                        driver_safety_score=50, simulated=True),
            RouteOption(route_id="r2", name="Route B", distance_km=12, duration_min=18,
                        hazard_count=1, hazard_exposure_score=20, traffic_risk_score=20,
                        driver_safety_score=70, simulated=True),
        ]
        comparison = route_engine.compare_routes(routes)
        assert comparison.explanation
        assert "Route B" in comparison.explanation or "Route A" in comparison.explanation


class TestSafetyScorer:
    """Test cases for SafetyScorer."""

    @pytest.fixture
    def scorer(self):
        from core.safety_scoring import SafetyScorer
        return SafetyScorer()

    def test_trip_safety_score_calculation(self, scorer):
        from core.schemas import TripSummary, TripEvent, AlertSeverity
        trip = TripSummary(
            trip_id="test", start_time=datetime.now(), end_time=datetime.now(),
            duration_seconds=3600, distance_km=50, avg_speed_kmh=50, max_speed_kmh=80,
            total_hazards=2, total_alerts=3,
            risk_trend=[20, 25, 30, 35, 40, 30, 25, 20],
            most_frequent_risk_factors=["Speeding", "Traffic"],
            events=[
                TripEvent(event_id="1", trip_id="test", event_type="speeding", severity=AlertSeverity.WARNING,
                          message="Speeding", timestamp=datetime.now(), risk_score_at_event=30),
            ]
        )
        score = scorer.calculate_trip_safety_score(trip)
        assert 0 <= score <= 100

    def test_risk_trend_stats(self, scorer):
        trend = [10, 20, 30, 40, 50, 60, 70, 80]
        stats = scorer.calculate_risk_trend_stats(trend)
        assert stats['mean'] == 45.0
        assert stats['min'] == 10
        assert stats['max'] == 80
        assert stats['trend'] == 'increasing'

    def test_risk_level_distribution(self, scorer):
        trend = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        dist = scorer.get_risk_level_distribution(trend)
        assert dist['Low'] == 2
        assert dist['Moderate'] == 2
        assert dist['High'] == 3
        assert dist['Critical'] == 2
