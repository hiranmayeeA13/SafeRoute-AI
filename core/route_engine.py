"""Route Engine - Safe route comparison and recommendation."""
from typing import List, Optional, Dict, Any
from datetime import datetime
import random
import uuid

from config.settings import get_settings
from core.schemas import (
    RouteOption, RouteComparison, RiskLevel, HazardType, HazardSignal,
    BoundingBox, SignalSource
)


class RouteEngine:
    """Compares routes and recommends the safest option."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings().routes

    def compare_routes(
        self,
        routes: List[RouteOption],
        current_risk_factors: Optional[Dict[str, float]] = None,
    ) -> RouteComparison:
        """Compare multiple routes and recommend the best one.

        Args:
            routes: List of route options to compare
            current_risk_factors: Current driver/vehicle risk context (optional)

        Returns:
            RouteComparison with scored routes and recommendation
        """
        if not routes:
            return RouteComparison(
                routes=[],
                recommended_route_id=None,
                explanation="No routes to compare."
            )

        # Limit number of routes
        routes = routes[:self.settings.max_routes_to_compare]

        # Calculate safety score for each route
        scored_routes = []
        for route in routes:
            safety_score = self._calculate_route_safety_score(route, current_risk_factors)
            route.safety_score = round(safety_score, 1)
            scored_routes.append(route)

        # Sort by safety score (higher is better/safer)
        scored_routes.sort(key=lambda r: r.safety_score, reverse=True)

        # Mark recommended route
        if scored_routes:
            scored_routes[0].is_recommended = True
            recommended_id = scored_routes[0].route_id
        else:
            recommended_id = None

        # Generate explanation
        explanation = self._generate_comparison_explanation(scored_routes, current_risk_factors)

        return RouteComparison(
            routes=scored_routes,
            recommended_route_id=recommended_id,
            explanation=explanation,
        )

    def _calculate_route_safety_score(
        self,
        route: RouteOption,
        current_risk_factors: Optional[Dict[str, float]] = None,
    ) -> float:
        """Calculate route safety score (0-100, higher = safer).

        Uses weighted scoring similar to risk engine but inverted:
        - Lower hazard exposure = higher score
        - Lower traffic risk = higher score
        - Shorter distance/time = slightly higher score (efficiency)
        - Driver safety factors = higher score
        """
        weights = self.settings

        # Invert hazard exposure (0 hazard = 100 score, 100 hazard = 0 score)
        hazard_safety = 100 - route.hazard_exposure_score

        # Invert traffic risk
        traffic_safety = 100 - route.traffic_risk_score

        # Distance efficiency (shorter is better, but with diminishing returns)
        # Normalize: assume max reasonable route distance is 50km for urban
        max_distance = 50.0
        distance_safety = max(0, 100 - (route.distance_km / max_distance) * 100)

        # Time efficiency
        max_time = 90.0  # minutes
        time_safety = max(0, 100 - (route.duration_min / max_time) * 100)

        # Driver safety factor (already 0-100, higher = safer)
        driver_safety = route.driver_safety_score

        # Weighted combination
        total_weight = (
            weights.weight_hazard_exposure +
            weights.weight_traffic_risk +
            weights.weight_distance +
            weights.weight_time +
            weights.weight_driver_safety
        )

        score = (
            hazard_safety * weights.weight_hazard_exposure +
            traffic_safety * weights.weight_traffic_risk +
            distance_safety * weights.weight_distance +
            time_safety * weights.weight_time +
            driver_safety * weights.weight_driver_safety
        ) / total_weight

        return max(0, min(100, score))

    def _generate_comparison_explanation(
        self,
        routes: List[RouteOption],
        current_risk_factors: Optional[Dict[str, float]] = None,
    ) -> str:
        """Generate human-readable explanation of route recommendation."""
        if not routes:
            return "No routes available for comparison."

        recommended = routes[0]
        others = routes[1:]

        if not others:
            return f"Only one route available: {recommended.name}."

        # Find the fastest/shortest alternative for comparison
        fastest = min(others, key=lambda r: r.duration_min)
        shortest = min(others, key=lambda r: r.distance_km)

        parts = [f"Recommended: {recommended.name} (Safety Score: {recommended.safety_score:.0f}/100)."]

        # Compare with fastest
        time_diff = fastest.duration_min - recommended.duration_min
        safety_diff = recommended.safety_score - fastest.safety_score

        if time_diff > 0:
            parts.append(
                f"{fastest.name} is {time_diff:.0f} min faster but "
                f"{safety_diff:.0f} points less safe."
            )
        elif time_diff < 0:
            parts.append(
                f"{recommended.name} is {abs(time_diff):.0f} min faster and "
                f"{abs(safety_diff):.0f} points safer than {fastest.name}."
            )
        else:
            parts.append(f"{recommended.name} matches {fastest.name} on time but is safer.")

        # Compare hazard exposure
        if recommended.hazard_exposure_score < fastest.hazard_exposure_score:
            hazard_reduction = fastest.hazard_exposure_score - recommended.hazard_exposure_score
            parts.append(f"Hazard exposure reduced by {hazard_reduction:.0f}%.")

        # Add current context if available
        if current_risk_factors:
            driver_risk = current_risk_factors.get("driver_risk", 0)
            if driver_risk > 50:
                parts.append("Given current driver risk, safety-prioritized routing is advised.")

        return " ".join(parts)

    def generate_sample_routes(
        self,
        origin: str = "Current Location",
        destination: str = "Destination",
        count: int = 3,
    ) -> List[RouteOption]:
        """Generate sample routes for demonstration (simulated data)."""
        route_names = [
            "Inner Ring Road",
            "Outer Ring Road",
            "City Center Route",
            "Highway Bypass",
            "Service Road Route",
        ]

        routes = []
        for i in range(min(count, len(route_names))):
            # Generate varied but realistic route data
            base_distance = random.uniform(8, 25)
            base_time = base_distance * random.uniform(1.5, 3.0)  # 1.5-3 min/km

            # Hazard exposure varies by route type
            if "Highway" in route_names[i]:
                hazard_exposure = random.uniform(10, 30)
                traffic_risk = random.uniform(20, 40)
            elif "Center" in route_names[i]:
                hazard_exposure = random.uniform(40, 70)
                traffic_risk = random.uniform(50, 80)
            elif "Outer" in route_names[i]:
                hazard_exposure = random.uniform(15, 35)
                traffic_risk = random.uniform(15, 35)
            else:
                hazard_exposure = random.uniform(25, 55)
                traffic_risk = random.uniform(30, 60)

            route = RouteOption(
                route_id=str(uuid.uuid4())[:8],
                name=route_names[i],
                distance_km=round(base_distance, 1),
                duration_min=round(base_time, 1),
                hazard_count=random.randint(0, 5),
                hazard_exposure_score=round(hazard_exposure, 1),
                traffic_risk_score=round(traffic_risk, 1),
                driver_safety_score=random.uniform(40, 80),
                simulated=True,
                metadata={
                    "origin": origin,
                    "destination": destination,
                    "route_type": "simulated_demo",
                }
            )
            routes.append(route)

        return routes


# Hyderabad-specific demo routes
def create_hyderabad_demo_routes() -> List[RouteOption]:
    """Create the specific demo routes for Hyderabad scenario."""
    routes = [
        RouteOption(
            route_id="route_a",
            name="Route A: Inner Ring Road (Current)",
            distance_km=12.5,
            duration_min=22,
            hazard_count=3,
            hazard_exposure_score=65,
            traffic_risk_score=70,
            driver_safety_score=45,
            simulated=True,
            metadata={"description": "Direct but congested route through city center"},
        ),
        RouteOption(
            route_id="route_b",
            name="Route B: Outer Ring Road (Recommended)",
            distance_km=16.2,
            duration_min=26,
            hazard_count=0,
            hazard_exposure_score=15,
            traffic_risk_score=20,
            driver_safety_score=80,
            simulated=True,
            metadata={"description": "Slightly longer but significantly safer bypass"},
        ),
        RouteOption(
            route_id="route_c",
            name="Route C: Service Road Alternative",
            distance_km=14.8,
            duration_min=30,
            hazard_count=2,
            hazard_exposure_score=40,
            traffic_risk_score=45,
            driver_safety_score=60,
            simulated=True,
            metadata={"description": "Moderate safety, slower due to traffic signals"},
        ),
    ]
    return routes


def create_route_engine() -> RouteEngine:
    """Create a RouteEngine with default settings."""
    return RouteEngine()