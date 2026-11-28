"""Predictive Risk Engine - Central intelligence of SafeRoute AI.

Combines multiple risk signals into an explainable overall risk score.
"""
from typing import List, Optional, Dict, Any
from datetime import datetime
import math

from config.settings import get_settings
from core.schemas import (
    VehicleSignal, HazardSignal, EnvironmentSignal,
    RiskResult, ContributingFactor, RiskLevel, SignalSource
)


class RiskEngine:
    """Predictive risk engine that fuses multiple safety signals."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings().risk_engine
        self._previous_score: Optional[float] = None

    def calculate_risk(
        self,
        vehicle_signal: Optional[VehicleSignal] = None,
        hazard_signals: Optional[List[HazardSignal]] = None,
        environment_signal: Optional[EnvironmentSignal] = None,
    ) -> RiskResult:
        """Calculate overall risk score from available signals.

        Args:
            vehicle_signal: Vehicle telemetry signal
            hazard_signals: List of detected road hazards
            environment_signal: Environmental/traffic conditions

        Returns:
            RiskResult with overall score, level, factors, and explanation
        """
        factors: List[ContributingFactor] = []
        signals_available = 0
        signals_expected = 3  # vehicle, hazard, environment

        # Component scores (initialized to 0)
        vehicle_behavior_score = 0.0
        road_hazard_score = 0.0
        traffic_env_score = 0.0

        # --- 1. Vehicle Behavior Risk ---
        if vehicle_signal and vehicle_signal.confidence >= self.settings.min_confidence_for_weight:
            vehicle_behavior_score = self._calculate_vehicle_risk(vehicle_signal)
            factors.append(ContributingFactor(
                name="Vehicle Behavior",
                signal_source=SignalSource.TELEMETRY,
                raw_value=vehicle_behavior_score,
                weight=self.settings.weight_vehicle_behavior,
                contribution=0.0,
                confidence=vehicle_signal.confidence,
                description=self._describe_vehicle_behavior(vehicle_signal)
            ))
            signals_available += 1

        # --- 4. Road Hazard Risk ---
        if hazard_signals:
            # Use the highest severity hazard, but consider multiple hazards
            road_hazard_score = self._calculate_hazard_risk(hazard_signals)
            if road_hazard_score > 0:
                top_hazard = max(hazard_signals, key=lambda h: h.severity * h.confidence)
                factors.append(ContributingFactor(
                    name=f"Road Hazard: {top_hazard.hazard_type.value}",
                    signal_source=SignalSource.HAZARD_DETECTOR,
                    raw_value=road_hazard_score,
                    weight=self.settings.weight_road_hazard,
                    contribution=0.0,
                    confidence=top_hazard.confidence,
                    description=self._describe_hazard(top_hazard, len(hazard_signals))
                ))
                signals_available += 1

        # --- 5. Traffic/Environmental Risk ---
        if environment_signal and environment_signal.confidence >= self.settings.min_confidence_for_weight:
            traffic_env_score = self._calculate_environment_risk(environment_signal)
            factors.append(ContributingFactor(
                name="Traffic & Environment",
                signal_source=SignalSource.ENVIRONMENT,
                raw_value=traffic_env_score,
                weight=self.settings.weight_traffic_env,
                contribution=0.0,
                confidence=environment_signal.confidence,
                description=self._describe_environment(environment_signal)
            ))
            signals_available += 1

        # --- Calculate weighted score with renormalization for missing signals ---
        overall_score = self._compute_weighted_score(factors)

        # Apply temporal smoothing (EMA)
        if self._previous_score is not None:
            alpha = self.settings.score_smoothing_alpha
            overall_score = alpha * overall_score + (1 - alpha) * self._previous_score

        self._previous_score = overall_score
        overall_score = max(0, min(100, overall_score))  # Clamp

        # Update factor contributions with actual weights used
        factors = self._update_factor_contributions(factors, overall_score)

        # Determine risk level
        risk_level = self._score_to_level(overall_score)

        # Generate explanation
        explanation = self._generate_explanation(factors, risk_level, overall_score)

        # Overall confidence = average of available signal confidences, weighted by signal importance
        confidence = self._calculate_overall_confidence(factors, signals_available, signals_expected)

        return RiskResult(
            overall_score=round(overall_score, 1),
            risk_level=risk_level,
            contributing_factors=factors,
            signals_available=signals_available,
            signals_expected=signals_expected,
            confidence=round(confidence, 2),
            explanation=explanation,
            vehicle_behavior_score=round(vehicle_behavior_score, 1),
            road_hazard_score=round(road_hazard_score, 1),
            traffic_env_score=round(traffic_env_score, 1),
        )

    def _compute_weighted_score(self, factors: List[ContributingFactor]) -> float:
        """Compute weighted score with renormalization for missing signals."""
        if not factors:
            return 0.0

        # Sum of weights for available signals
        total_weight = sum(f.weight for f in factors)

        if total_weight == 0:
            return 0.0

        # Weighted average of raw values
        weighted_sum = sum(f.raw_value * f.weight for f in factors)
        return weighted_sum / total_weight

    def _update_factor_contributions(
        self, factors: List[ContributingFactor], overall_score: float
    ) -> List[ContributingFactor]:
        """Update each factor's contribution based on actual weights used."""
        total_weight = sum(f.weight for f in factors)
        if total_weight == 0:
            return factors

        for factor in factors:
            # Contribution = (factor_weight / total_weight) * factor_raw_value
            # This represents how much this factor pulled the score
            factor.contribution = round(
                (factor.weight / total_weight) * factor.raw_value, 1
            )
        return factors

    def _calculate_vehicle_risk(self, signal: VehicleSignal) -> float:
        """Calculate vehicle behavior risk score (0-100)."""
        score = 0.0

        # Speed risk (0-40 points)
        settings = get_settings().telemetry
        safe_speed = settings.safe_speed_urban_kmh  # Conservative default
        if signal.speed_kmh > safe_speed:
            speed_excess = signal.speed_kmh - safe_speed
            max_excess = settings.max_speed_kmh - safe_speed
            speed_score = min(40, (speed_excess / max_excess) * 40)
            score += speed_score

        # Hard braking risk (0-25 points)
        if signal.is_hard_braking or signal.braking_intensity > 0.7:
            brake_score = min(25, signal.braking_intensity * 30)
            score += brake_score

        # Hard acceleration risk (0-15 points)
        if signal.is_hard_acceleration or signal.acceleration_ms2 > 3.0:
            accel_score = min(15, max(0, signal.acceleration_ms2 / 5.0 * 15))
            score += accel_score

        # Sharp turn risk (0-20 points)
        if signal.is_sharp_turn or signal.steering_intensity > 0.6:
            turn_score = min(20, signal.steering_intensity * 30)
            score += turn_score

        return min(100, score)

    def _calculate_hazard_risk(self, hazards: List[HazardSignal]) -> float:
        """Calculate aggregated road hazard risk score (0-100)."""
        if not hazards:
            return 0.0

        # Weight hazards by severity * confidence * proximity factor
        total_weighted_severity = 0.0
        total_weight = 0.0

        for hazard in hazards:
            # Proximity factor: closer hazards are more dangerous
            proximity_factor = 1.0
            if hazard.distance_estimate_m is not None:
                if hazard.distance_estimate_m < 10:
                    proximity_factor = 1.5
                elif hazard.distance_estimate_m < 30:
                    proximity_factor = 1.2
                elif hazard.distance_estimate_m > 100:
                    proximity_factor = 0.5

            # Vulnerable road user bonus
            vulnerability_factor = 1.3 if hazard.is_vulnerable_road_user else 1.0

            # Time-to-collision urgency
            ttc_factor = 1.0
            if hazard.time_to_collision_s is not None and hazard.time_to_collision_s > 0:
                if hazard.time_to_collision_s < 2:
                    ttc_factor = 2.0
                elif hazard.time_to_collision_s < 5:
                    ttc_factor = 1.5

            weight = hazard.confidence * proximity_factor * vulnerability_factor * ttc_factor
            total_weighted_severity += hazard.severity * weight
            total_weight += weight

        if total_weight == 0:
            return 0.0

        base_score = total_weighted_severity / total_weight

        # Multiple hazard multiplier (capped)
        multi_hazard_factor = min(1.3, 1.0 + 0.05 * (len(hazards) - 1))

        return min(100, base_score * multi_hazard_factor)

    def _calculate_environment_risk(self, signal: EnvironmentSignal) -> float:
        """Calculate traffic/environmental risk score (0-100)."""
        score = 0.0

        # Traffic density (0-40)
        score += signal.traffic_density * 40

        # Poor visibility (0-30)
        score += (1.0 - signal.weather_visibility) * 30

        # Poor road condition (0-20)
        score += (1.0 - signal.road_condition) * 20

        # Low light (0-10)
        score += (1.0 - signal.ambient_light) * 10

        return min(100, score)

    def _score_to_level(self, score: float) -> RiskLevel:
        """Convert numeric score to risk level."""
        if score <= self.settings.risk_low_max:
            return RiskLevel.LOW
        elif score <= self.settings.risk_moderate_max:
            return RiskLevel.MODERATE
        elif score <= self.settings.risk_high_max:
            return RiskLevel.HIGH
        else:
            return RiskLevel.CRITICAL

    def _calculate_overall_confidence(
        self, factors: List[ContributingFactor], available: int, expected: int
    ) -> float:
        """Calculate overall confidence based on signal availability and quality."""
        if not factors:
            return 0.0

        # Base confidence from signal quality
        avg_signal_confidence = sum(f.confidence for f in factors) / len(factors)

        # Completeness factor
        completeness = available / expected if expected > 0 else 1.0

        # Combined confidence
        return avg_signal_confidence * completeness

    def _generate_explanation(
        self, factors: List[ContributingFactor], level: RiskLevel, score: float
    ) -> str:
        """Generate natural language explanation of risk factors."""
        if not factors:
            return "No risk signals available. Unable to assess current risk."

        # Sort factors by contribution (descending)
        sorted_factors = sorted(factors, key=lambda f: f.contribution, reverse=True)

        # Take top 3 contributing factors
        top_factors = sorted_factors[:3]

        # Build explanation parts
        level_descriptions = {
            RiskLevel.LOW: "Risk is low",
            RiskLevel.MODERATE: "Risk is moderate",
            RiskLevel.HIGH: "Risk is high",
            RiskLevel.CRITICAL: "Risk is critical",
        }

        base = level_descriptions[level]

        if len(top_factors) == 1:
            return f"{base}. Primary factor: {top_factors[0].description}."

        factor_descriptions = [f.description for f in top_factors]

        if len(factor_descriptions) == 2:
            return f"{base}. Contributing factors: {factor_descriptions[0]} and {factor_descriptions[1]}."
        else:
            return (
                f"{base}. Key factors: {factor_descriptions[0]}, "
                f"{factor_descriptions[1]}, and {factor_descriptions[2]}."
            )

    # --- Description helpers for individual factors ---

    def _describe_vehicle_behavior(self, signal: VehicleSignal) -> str:
        issues = []
        if signal.is_speeding:
            issues.append(f"speeding ({signal.speed_kmh:.0f} km/h)")
        if signal.is_hard_braking:
            issues.append("hard braking")
        if signal.is_hard_acceleration:
            issues.append("rapid acceleration")
        if signal.is_sharp_turn:
            issues.append("sharp turning")

        if issues:
            return f"Vehicle behavior: {', '.join(issues)}"
        return "Vehicle behavior normal"

    def _describe_hazard(self, hazard: HazardSignal, count: int) -> str:
        hazard_name = hazard.hazard_type.value.replace('_', ' ')
        sim_tag = " (simulated)" if hazard.simulated else ""

        if count == 1:
            return f"{hazard_name} detected ahead{sim_tag}"
        else:
            return f"{count} hazards detected including {hazard_name}{sim_tag}"

    def _describe_environment(self, signal: EnvironmentSignal) -> str:
        issues = []
        if signal.traffic_density > 0.7:
            issues.append("heavy traffic")
        elif signal.traffic_density > 0.4:
            issues.append("moderate traffic")

        if signal.weather_visibility < 0.5:
            issues.append("poor visibility")
        elif signal.weather_visibility < 0.8:
            issues.append("reduced visibility")

        if signal.road_condition < 0.5:
            issues.append("poor road condition")

        if signal.ambient_light < 0.3:
            issues.append("low light conditions")

        if issues:
            return f"Environmental conditions: {', '.join(issues)}"
        return "Environmental conditions favorable"


# Convenience function for direct use
def calculate_risk(
    vehicle_signal: Optional[VehicleSignal] = None,
    hazard_signals: Optional[List[HazardSignal]] = None,
    environment_signal: Optional[EnvironmentSignal] = None,
) -> RiskResult:
    """Convenience function to calculate risk with default engine."""
    engine = RiskEngine()
    return engine.calculate_risk(
        vehicle_signal=vehicle_signal,
        hazard_signals=hazard_signals,
        environment_signal=environment_signal,
    )