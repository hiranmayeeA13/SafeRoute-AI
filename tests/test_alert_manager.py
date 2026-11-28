"""Unit tests for the Alert Manager."""
import pytest
from datetime import datetime, timedelta
from core.schemas import (
    Alert, AlertSeverity, RiskResult, RiskLevel, VehicleSignal,
    HazardSignal, SignalSource, HazardType
)
from core.alert_manager import AlertManager


class TestAlertManager:
    """Test cases for AlertManager."""

    @pytest.fixture
    def alert_manager(self):
        return AlertManager()

    @pytest.fixture
    def sample_risk_result(self):
        return RiskResult(
            overall_score=50, risk_level=RiskLevel.HIGH,
            contributing_factors=[], signals_available=2, signals_expected=3,
            confidence=0.8, explanation="Test risk",
            vehicle_behavior_score=40, road_hazard_score=50, traffic_env_score=10
        )

    def test_hard_braking_alert(self, alert_manager, sample_risk_result):
        """Test hard braking alert from vehicle signal."""
        vehicle = VehicleSignal(
            speed_kmh=60, acceleration_ms2=-5.0, braking_intensity=0.9,
            steering_intensity=0.1, lateral_accel_ms2=0.5,
            timestamp=datetime.now(), source=SignalSource.TELEMETRY,
            confidence=1.0, is_hard_braking=True
        )

        alerts = alert_manager.check_and_generate_alerts(
            sample_risk_result, vehicle_signal=vehicle
        )

        brake_alerts = [a for a in alerts if a.category == 'hard_braking']
        assert len(brake_alerts) == 1
        assert brake_alerts[0].severity == AlertSeverity.WARNING

    def test_speeding_alert(self, alert_manager, sample_risk_result):
        """Test speeding alert from vehicle signal."""
        vehicle = VehicleSignal(
            speed_kmh=85, acceleration_ms2=1.0, braking_intensity=0.0,
            steering_intensity=0.1, lateral_accel_ms2=0.5,
            timestamp=datetime.now(), source=SignalSource.TELEMETRY,
            confidence=1.0, is_speeding=True
        )

        alerts = alert_manager.check_and_generate_alerts(
            sample_risk_result, vehicle_signal=vehicle
        )

        speed_alerts = [a for a in alerts if a.category == 'speeding']
        assert len(speed_alerts) == 1
        assert speed_alerts[0].severity == AlertSeverity.WARNING

    def test_hazard_alert_generation(self, alert_manager, sample_risk_result):
        """Test hazard alert generation."""
        hazards = [
            HazardSignal(
                hazard_type=HazardType.PERSON, severity=85, confidence=0.9,
                distance_estimate_m=10, simulated=False,
                is_vulnerable_road_user=True, time_to_collision_s=2.5
            )
        ]

        alerts = alert_manager.check_and_generate_alerts(
            sample_risk_result, hazard_signals=hazards
        )

        hazard_alerts = [a for a in alerts if a.category.startswith('hazard_')]
        assert len(hazard_alerts) == 1
        assert hazard_alerts[0].severity in (AlertSeverity.DANGER, AlertSeverity.CRITICAL)

    def test_cooldown_prevents_duplicate_alerts(self, alert_manager, sample_risk_result):
        """Test that cooldown prevents duplicate alerts within time window."""
        vehicle = VehicleSignal(
            speed_kmh=60, acceleration_ms2=-5.0, braking_intensity=0.9,
            steering_intensity=0.1, lateral_accel_ms2=0.5,
            timestamp=datetime.now(), source=SignalSource.TELEMETRY,
            confidence=1.0, is_hard_braking=True
        )

        alert_manager.check_and_generate_alerts(sample_risk_result, vehicle_signal=vehicle)
        alert_manager.check_and_generate_alerts(sample_risk_result, vehicle_signal=vehicle)

        braking_in_history = [a for a in alert_manager._alert_history if a.category == 'hard_braking']
        assert len(braking_in_history) == 1

    def test_cooldown_expires(self, alert_manager, sample_risk_result):
        """Test that cooldown expires after configured time."""
        vehicle = VehicleSignal(
            speed_kmh=60, acceleration_ms2=-5.0, braking_intensity=0.9,
            steering_intensity=0.1, lateral_accel_ms2=0.5,
            timestamp=datetime.now(), source=SignalSource.TELEMETRY,
            confidence=1.0, is_hard_braking=True
        )

        alert_manager.check_and_generate_alerts(sample_risk_result, vehicle_signal=vehicle)
        alert_manager._last_alert_time['hard_braking'] = datetime.now() - timedelta(seconds=20)

        alerts = alert_manager.check_and_generate_alerts(sample_risk_result, vehicle_signal=vehicle)
        braking_alerts = [a for a in alerts if a.category == 'hard_braking']
        assert len(braking_alerts) == 1

    def test_high_risk_alert_levels(self, alert_manager):
        """Test high risk alert severity matches risk level."""
        for risk_level, expected_severity in [
            (RiskLevel.LOW, None),
            (RiskLevel.MODERATE, None),
            (RiskLevel.HIGH, AlertSeverity.DANGER),
            (RiskLevel.CRITICAL, AlertSeverity.CRITICAL),
        ]:
            risk_result = RiskResult(
                overall_score=50, risk_level=risk_level,
                contributing_factors=[], signals_available=1, signals_expected=3,
                confidence=0.8, explanation="Test",
                vehicle_behavior_score=0, road_hazard_score=0, traffic_env_score=0
            )

            alerts = alert_manager.check_and_generate_alerts(risk_result)
            high_risk_alerts = [a for a in alerts if a.category == 'high_risk']

            if expected_severity is None:
                assert len(high_risk_alerts) == 0
            else:
                assert len(high_risk_alerts) == 1
                assert high_risk_alerts[0].severity == expected_severity

    def test_alert_acknowledge_and_dismiss(self, alert_manager, sample_risk_result):
        """Test alert acknowledgment and dismissal."""
        vehicle = VehicleSignal(
            speed_kmh=60, acceleration_ms2=-5.0, braking_intensity=0.9,
            steering_intensity=0.1, lateral_accel_ms2=0.5,
            timestamp=datetime.now(), source=SignalSource.TELEMETRY,
            confidence=1.0, is_hard_braking=True
        )

        alerts = alert_manager.check_and_generate_alerts(sample_risk_result, vehicle_signal=vehicle)
        alert_id = alerts[0].id

        assert alert_manager.acknowledge_alert(alert_id) is True
        assert alerts[0].acknowledged is True

        assert alert_manager.dismiss_alert(alert_id) is True
        assert alerts[0].dismissed is True
        assert alert_id not in [a.id for a in alert_manager._active_alerts]

    def test_alert_history_ordering(self, alert_manager):
        """Test alert history is ordered newest first."""
        vehicle = VehicleSignal(
            speed_kmh=60, acceleration_ms2=-5.0, braking_intensity=0.9,
            steering_intensity=0.1, lateral_accel_ms2=0.5,
            timestamp=datetime.now(), source=SignalSource.TELEMETRY,
            confidence=1.0, is_hard_braking=True
        )

        for i in range(3):
            risk = RiskResult(
                overall_score=50 + i * 10, risk_level=RiskLevel.HIGH,
                contributing_factors=[], signals_available=1, signals_expected=3,
                confidence=0.8, explanation=f"Test {i}",
                vehicle_behavior_score=0, road_hazard_score=0, traffic_env_score=0
            )
            alert_manager.check_and_generate_alerts(risk, vehicle_signal=vehicle)

        history = alert_manager.get_alert_history()
        timestamps = [a.timestamp for a in history]
        assert timestamps == sorted(timestamps, reverse=True)

    def test_active_alerts_cleanup(self, alert_manager, sample_risk_result):
        """Test old active alerts are cleaned up."""
        vehicle = VehicleSignal(
            speed_kmh=60, acceleration_ms2=-5.0, braking_intensity=0.9,
            steering_intensity=0.1, lateral_accel_ms2=0.5,
            timestamp=datetime.now(), source=SignalSource.TELEMETRY,
            confidence=1.0, is_hard_braking=True
        )

        sample_risk_result.risk_level = RiskLevel.MODERATE
        alert_manager.check_and_generate_alerts(sample_risk_result, vehicle_signal=vehicle)
        assert len(alert_manager.get_active_alerts()) == 1

        alert_manager._active_alerts[0].timestamp = datetime.now() - timedelta(seconds=40)
        alert_manager._cleanup_active_alerts(datetime.now(), max_age_seconds=30)

        assert len(alert_manager.get_active_alerts()) == 0
