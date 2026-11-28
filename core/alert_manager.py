"""Alert Manager - Handles safety alert generation, cooldowns, and history."""
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import uuid

from config.settings import get_settings
from core.schemas import (
    Alert, AlertSeverity, RiskResult, RiskLevel, SignalSource,
    VehicleSignal, HazardSignal
)


class AlertManager:
    """Manages safety alerts with cooldowns and deduplication."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings().alerts
        self._alert_history: List[Alert] = []
        self._last_alert_time: Dict[str, datetime] = {}  # category -> last alert time
        self._active_alerts: List[Alert] = []  # Currently displayed alerts

    def check_and_generate_alerts(
        self,
        risk_result: RiskResult,
        vehicle_signal: Optional[VehicleSignal] = None,
        hazard_signals: Optional[List[HazardSignal]] = None,
    ) -> List[Alert]:
        """Check conditions and generate appropriate alerts.

        Args:
            risk_result: Current risk assessment
            vehicle_signal: Vehicle telemetry signal
            hazard_signals: Detected hazards

        Returns:
            List of newly generated alerts (empty if none triggered)
        """
        new_alerts: List[Alert] = []
        now = datetime.now()

        # 1. Overall risk level alerts
        risk_alert = self._check_risk_level_alert(risk_result, now)
        if risk_alert:
            new_alerts.append(risk_alert)

        # 2. Vehicle behavior alerts
        if vehicle_signal:
            self._check_vehicle_alerts(vehicle_signal, new_alerts, now)

        # 3. Hazard & Collision alerts
        if hazard_signals:
            self._check_hazard_alerts(hazard_signals, new_alerts, now)

        # Add new alerts to history and active list
        for alert in new_alerts:
            self._alert_history.append(alert)
            self._active_alerts.append(alert)
            self._last_alert_time[alert.category] = now

        # Clean up old active alerts (older than 30 seconds)
        self._cleanup_active_alerts(now)

        return new_alerts

    def _check_risk_level_alert(self, risk_result: RiskResult, now: datetime) -> Optional[Alert]:
        """Generate alert based on overall risk level."""
        # Only alert on HIGH or CRITICAL, or when risk level increases significantly
        if risk_result.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL):
            return self._check_cooldown_and_create(
                category="high_risk",
                severity=AlertSeverity.CRITICAL if risk_result.risk_level == RiskLevel.CRITICAL else AlertSeverity.DANGER,
                message=f"🚨 {risk_result.risk_level.value} Risk Situation",
                reason=risk_result.explanation,
                source=SignalSource.TELEMETRY,  # Composite source
                now=now,
                metadata={"risk_score": risk_result.overall_score, "risk_level": risk_result.risk_level.value}
            )
        return None

    def _check_vehicle_alerts(
        self, signal: VehicleSignal, alerts: List[Alert], now: datetime
    ) -> None:
        """Check and generate vehicle behavior alerts."""
        settings = get_settings().telemetry

        # Hard braking
        if signal.is_hard_braking or signal.braking_intensity > 0.8:
            alert = self._check_cooldown_and_create(
                category="hard_braking",
                severity=AlertSeverity.WARNING,
                message="🛑 Hard Braking Detected",
                reason=f"Braking intensity: {signal.braking_intensity:.0%}",
                corrective_action="Increase headway buffer to 3+ seconds to anticipate stops smoothly.",
                source=SignalSource.TELEMETRY,
                now=now,
                metadata={"braking_intensity": signal.braking_intensity, "speed_kmh": signal.speed_kmh}
            )
            if alert:
                alerts.append(alert)

        # Speeding
        if signal.is_speeding:
            alert = self._check_cooldown_and_create(
                category="speeding",
                severity=AlertSeverity.WARNING,
                message="⚡ Speeding Warning",
                reason=f"Vehicle speed ({signal.speed_kmh:.0f} km/h) exceeds safe limit",
                corrective_action="Ease off throttle and engage cruise limit to maintain safe road speed.",
                source=SignalSource.TELEMETRY,
                now=now,
                metadata={"speed_kmh": signal.speed_kmh, "safe_limit": settings.safe_speed_urban_kmh}
            )
            if alert:
                alerts.append(alert)

        # Sharp turn
        if signal.is_sharp_turn:
            alert = self._check_cooldown_and_create(
                category="sharp_turn",
                severity=AlertSeverity.WARNING,
                message="🔄 Sharp Turn / Lateral Swerve",
                reason=f"High lateral acceleration: {signal.lateral_accel_ms2:.1f} m/s²",
                corrective_action="Smooth steering radius and brake progressively before entering the turn apex.",
                source=SignalSource.TELEMETRY,
                now=now,
                metadata={"lateral_accel": signal.lateral_accel_ms2, "speed_kmh": signal.speed_kmh}
            )
            if alert:
                alerts.append(alert)

    def _check_hazard_alerts(
        self, hazards: List[HazardSignal], alerts: List[Alert], now: datetime
    ) -> None:
        """Check and generate hazard & forward collision warning alerts."""
        for hazard in hazards:
            # Check for Forward Collision Warning (FCW) based on Time-to-Collision
            if hazard.time_to_collision_s is not None and hazard.time_to_collision_s < 2.5:
                fcw_severity = AlertSeverity.CRITICAL if hazard.time_to_collision_s < 1.2 else AlertSeverity.DANGER
                fcw_alert = self._check_cooldown_and_create(
                    category="collision_risk_fcw",
                    severity=fcw_severity,
                    message="🚨 FORWARD COLLISION WARNING (FCW)",
                    reason=f"Time-To-Collision {hazard.time_to_collision_s:.1f}s with forward {hazard.hazard_type.value}",
                    corrective_action="COLLISION IMMINENT: Apply firm emergency braking immediately and hold lane!",
                    source=SignalSource.HAZARD_DETECTOR,
                    now=now,
                    metadata={"ttc_s": hazard.time_to_collision_s, "distance_m": hazard.distance_estimate_m}
                )
                if fcw_alert:
                    alerts.append(fcw_alert)

            # Only alert on high-severity or close hazards
            should_alert = (
                hazard.severity >= 70 or
                (hazard.distance_estimate_m is not None and hazard.distance_estimate_m < 20) or
                (hazard.time_to_collision_s is not None and hazard.time_to_collision_s < 3)
            )

            if not should_alert:
                continue

            # Determine severity based on hazard properties
            if hazard.severity >= 85 or (hazard.time_to_collision_s is not None and hazard.time_to_collision_s < 2):
                severity = AlertSeverity.CRITICAL
            elif hazard.severity >= 60 or hazard.is_vulnerable_road_user:
                severity = AlertSeverity.DANGER
            else:
                severity = AlertSeverity.WARNING

            hazard_name = hazard.hazard_type.value.replace('_', ' ')
            sim_suffix = " (simulated)" if hazard.simulated else ""

            # Tailor corrective action based on hazard type
            if hazard.is_vulnerable_road_user:
                action = f"Vulnerable road user ({hazard_name}) ahead! Yield right of way and maintain 2m side clearance."
            elif hazard.hazard_type.value in ("pothole", "debris"):
                action = f"Obstacle ({hazard_name}) detected ahead. Firmly hold steering and brake before surface defect."
            else:
                action = f"Hazard ({hazard_name}) in corridor. Ease off accelerator and increase following distance."

            alert = self._check_cooldown_and_create(
                category=f"hazard_{hazard.hazard_type.value}",
                severity=severity,
                message=f"⚠️ Road Hazard: {hazard_name.title()}{sim_suffix}",
                reason=f"{hazard_name} detected at ~{hazard.distance_estimate_m:.0f}m" if hazard.distance_estimate_m else f"{hazard_name} detected",
                corrective_action=action,
                source=SignalSource.HAZARD_DETECTOR,
                now=now,
                metadata={
                    "hazard_type": hazard.hazard_type.value,
                    "severity": hazard.severity,
                    "distance_m": hazard.distance_estimate_m,
                    "ttc_s": hazard.time_to_collision_s,
                    "simulated": hazard.simulated,
                }
            )
            if alert:
                alerts.append(alert)

    def _check_cooldown_and_create(
        self,
        category: str,
        severity: AlertSeverity,
        message: str,
        reason: str,
        source: SignalSource,
        now: datetime,
        metadata: Dict[str, Any],
        corrective_action: Optional[str] = None,
    ) -> Optional[Alert]:
        """Check cooldown and create alert if allowed."""
        cooldown_seconds = self.settings.cooldown_seconds.get(category, 10)
        last_time = self._last_alert_time.get(category)

        if last_time and (now - last_time).total_seconds() < cooldown_seconds:
            # Allow escalation to CRITICAL severity without cooldown
            if severity == AlertSeverity.CRITICAL:
                pass
            else:
                return None  # Still in cooldown

        alert = Alert(
            id=str(uuid.uuid4())[:8],
            severity=severity,
            category=category,
            message=message,
            reason=reason,
            corrective_action=corrective_action,
            timestamp=now,
            source_signal=source,
            cooldown_until=now + timedelta(seconds=cooldown_seconds),
            metadata=metadata,
        )
        return alert

    def _cleanup_active_alerts(self, now: datetime, max_age_seconds: int = 30) -> None:
        """Remove old alerts from active display list."""
        self._active_alerts = [
            a for a in self._active_alerts
            if (now - a.timestamp).total_seconds() < max_age_seconds
        ]

    def get_active_alerts(self) -> List[Alert]:
        """Get currently active alerts for display."""
        now = datetime.now()
        self._cleanup_active_alerts(now)
        # Sort by severity (critical first) then by time (newest first)
        severity_order = {
            AlertSeverity.CRITICAL: 0,
            AlertSeverity.DANGER: 1,
            AlertSeverity.WARNING: 2,
            AlertSeverity.INFO: 3,
        }
        return sorted(
            self._active_alerts,
            key=lambda a: (severity_order.get(a.severity, 4), -a.timestamp.timestamp())
        )

    def get_alert_history(self, limit: Optional[int] = None) -> List[Alert]:
        """Get alert history (most recent first)."""
        history = sorted(self._alert_history, key=lambda a: a.timestamp, reverse=True)
        if limit:
            return history[:limit]
        return history

    def acknowledge_alert(self, alert_id: str) -> bool:
        """Mark an alert as acknowledged."""
        for alert in self._active_alerts:
            if alert.id == alert_id:
                alert.acknowledged = True
                return True
        for alert in self._alert_history:
            if alert.id == alert_id:
                alert.acknowledged = True
                return True
        return False

    def dismiss_alert(self, alert_id: str) -> bool:
        """Dismiss an alert (remove from active)."""
        for alert in self._active_alerts:
            if alert.id == alert_id:
                alert.dismissed = True
                self._active_alerts.remove(alert)
                return True
        return False

    def clear_all_alerts(self) -> None:
        """Clear all active alerts (for testing/reset)."""
        self._active_alerts.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Get alert statistics."""
        now = datetime.now()
        recent_cutoff = now - timedelta(minutes=5)
        recent = [a for a in self._alert_history if a.timestamp > recent_cutoff]

        severity_counts = {}
        for alert in recent:
            severity_counts[alert.severity.value] = severity_counts.get(alert.severity.value, 0) + 1

        return {
            "total_alerts": len(self._alert_history),
            "active_alerts": len(self._active_alerts),
            "recent_5min": len(recent),
            "by_severity": severity_counts,
            "categories": list(self._last_alert_time.keys()),
        }


# Convenience function
def create_alert_manager() -> AlertManager:
    """Create an AlertManager with default settings."""
    return AlertManager()