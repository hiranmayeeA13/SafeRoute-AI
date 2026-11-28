"""Safety Scoring - Trip-level safety assessment and scoring."""
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import statistics

from core.schemas import TripSummary, TripEvent, AlertSeverity, RiskLevel


class SafetyScorer:
    """Calculates trip-level safety scores and metrics."""

    def __init__(self):
        # Weights for trip safety score components
        self.weights = {
            "avg_risk": 0.30,           # Average risk score during trip (inverted)
            "max_risk": 0.15,           # Peak risk score (inverted)
            "risk_variability": 0.10,   # Consistency (lower variability = better)
            "alert_severity": 0.20,     # Weighted alert severity
            "hazard_exposure": 0.15,    # Hazard encounters
            "speed_compliance": 0.10,   # Speed limit adherence
        }

    def calculate_trip_safety_score(self, trip: TripSummary) -> float:
        """Calculate overall trip safety score (0-100, higher = safer)."""
        if not trip.events and trip.duration_seconds == 0:
            return 50.0  # Neutral score for empty trip

        components = {}

        # 1. Average risk (inverted: lower risk = higher score)
        if trip.risk_trend:
            avg_risk = statistics.mean(trip.risk_trend)
            components["avg_risk"] = max(0, 100 - avg_risk)
        else:
            components["avg_risk"] = 50

        # 2. Maximum risk (inverted)
        if trip.risk_trend:
            max_risk = max(trip.risk_trend)
            components["max_risk"] = max(0, 100 - max_risk)
        else:
            components["max_risk"] = 50

        # 3. Risk variability (lower std dev = more consistent = better)
        if len(trip.risk_trend) > 1:
            risk_std = statistics.stdev(trip.risk_trend)
            # Normalize: 0 std = 100, 30 std = 0
            components["risk_variability"] = max(0, 100 - (risk_std / 30) * 100)
        else:
            components["risk_variability"] = 80

        # 4. Alert severity (weighted by severity)
        alert_penalty = 0
        for event in trip.events:
            if event.severity == AlertSeverity.CRITICAL:
                alert_penalty += 15
            elif event.severity == AlertSeverity.DANGER:
                alert_penalty += 10
            elif event.severity == AlertSeverity.WARNING:
                alert_penalty += 5
            elif event.severity == AlertSeverity.INFO:
                alert_penalty += 1
        components["alert_severity"] = max(0, 100 - alert_penalty)

        # 5. Hazard exposure
        hazard_penalty = min(100, trip.total_hazards * 8)  # 8 points per hazard
        components["hazard_exposure"] = max(0, 100 - hazard_penalty)

        # 6. Speed compliance (estimate from max speed)
        # Assume urban limit 50, highway 80
        if trip.max_speed_kmh <= 50:
            components["speed_compliance"] = 100
        elif trip.max_speed_kmh <= 80:
            components["speed_compliance"] = 80
        elif trip.max_speed_kmh <= 100:
            components["speed_compliance"] = 50
        else:
            components["speed_compliance"] = 20

        # Weighted combination
        total_score = sum(
            components[key] * self.weights[key]
            for key in self.weights
        )

        return round(max(0, min(100, total_score)), 1)

    def identify_top_risk_factors(self, trip: TripSummary, top_n: int = 3) -> List[str]:
        """Identify the most frequent risk factors from trip events."""
        factor_counts: Dict[str, int] = {}

        for event in trip.events:
            # Extract factor from event type/message
            factor = self._extract_risk_factor(event)
            if factor:
                factor_counts[factor] = factor_counts.get(factor, 0) + 1

        # Sort by frequency
        sorted_factors = sorted(factor_counts.items(), key=lambda x: x[1], reverse=True)
        return [f for f, _ in sorted_factors[:top_n]]

    def _extract_risk_factor(self, event: TripEvent) -> Optional[str]:
        """Extract a human-readable risk factor from an event."""
        event_type = event.event_type.lower()
        message = event.message.lower()

        if "brak" in event_type or "brak" in message:
            return "Hard Braking"
        if "speed" in event_type or "speed" in message:
            return "Speeding"
        if "turn" in event_type or "turn" in message or "steer" in message:
            return "Sharp Turning"
        if "hazard" in event_type or "hazard" in message:
            # Try to get specific hazard type
            for hazard in ["pedestrian", "person", "bicycle", "motorcycle", "vehicle", "pothole", "debris"]:
                if hazard in message:
                    return f"Road Hazard: {hazard.title()}"
            return "Road Hazards"
        if "traffic" in event_type or "traffic" in message:
            return "Heavy Traffic"
        if "visibility" in message or "weather" in message:
            return "Poor Visibility"

        return event.event_type.replace("_", " ").title()

    def calculate_risk_trend_stats(self, risk_trend: List[float]) -> Dict[str, Any]:
        """Calculate statistics for risk trend visualization."""
        if not risk_trend:
            return {
                "mean": 0,
                "median": 0,
                "std": 0,
                "min": 0,
                "max": 0,
                "trend": "stable",
                "percentile_25": 0,
                "percentile_75": 0,
            }

        sorted_trend = sorted(risk_trend)
        n = len(sorted_trend)

        # Determine trend direction (first half vs second half)
        mid = n // 2
        first_half_avg = statistics.mean(sorted_trend[:mid]) if mid > 0 else sorted_trend[0]
        second_half_avg = statistics.mean(sorted_trend[mid:]) if mid < n else sorted_trend[-1]

        if second_half_avg > first_half_avg + 5:
            trend = "increasing"
        elif second_half_avg < first_half_avg - 5:
            trend = "decreasing"
        else:
            trend = "stable"

        return {
            "mean": round(statistics.mean(risk_trend), 1),
            "median": round(statistics.median(risk_trend), 1),
            "std": round(statistics.stdev(risk_trend), 1) if n > 1 else 0,
            "min": round(min(risk_trend), 1),
            "max": round(max(risk_trend), 1),
            "trend": trend,
            "percentile_25": round(sorted_trend[n // 4], 1) if n >= 4 else sorted_trend[0],
            "percentile_75": round(sorted_trend[3 * n // 4], 1) if n >= 4 else sorted_trend[-1],
        }

    def get_risk_level_distribution(self, risk_trend: List[float]) -> Dict[str, int]:
        """Get count of time spent in each risk level."""
        distribution = {
            RiskLevel.LOW.value: 0,
            RiskLevel.MODERATE.value: 0,
            RiskLevel.HIGH.value: 0,
            RiskLevel.CRITICAL.value: 0,
        }

        for score in risk_trend:
            if score <= 24:
                distribution[RiskLevel.LOW.value] += 1
            elif score <= 49:
                distribution[RiskLevel.MODERATE.value] += 1
            elif score <= 74:
                distribution[RiskLevel.HIGH.value] += 1
            else:
                distribution[RiskLevel.CRITICAL.value] += 1

        return distribution


def create_safety_scorer() -> SafetyScorer:
    """Create a SafetyScorer instance."""
    return SafetyScorer()