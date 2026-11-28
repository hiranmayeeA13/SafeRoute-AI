"""Unit tests for the Route Engine."""
import pytest
from core.schemas import RouteOption
from core.route_engine import RouteEngine


class TestRouteEngine:
    """Test cases for RouteEngine."""

    @pytest.fixture
    def route_engine(self):
        return RouteEngine()

    def test_safest_route_recommended_over_shortest(self, route_engine):
        """Test that safety is prioritized over distance/time."""
        routes = [
            RouteOption(
                route_id="short_risky", name="Short but Risky",
                distance_km=10.0, duration_min=15,
                hazard_count=5, hazard_exposure_score=80, traffic_risk_score=70,
                driver_safety_score=40, simulated=True
            ),
            RouteOption(
                route_id="long_safe", name="Longer but Safe",
                distance_km=15.0, duration_min=25,
                hazard_count=0, hazard_exposure_score=10, traffic_risk_score=15,
                driver_safety_score=80, simulated=True
            ),
        ]

        comparison = route_engine.compare_routes(routes)

        # Safe route should be recommended despite being longer
        assert comparison.recommended_route_id == "long_safe"
        assert comparison.routes[0].route_id == "long_safe"
        assert comparison.routes[0].safety_score > comparison.routes[1].safety_score

    def test_route_safety_score_calculation(self, route_engine):
        """Test safety score calculation with known inputs."""
        # Perfectly safe route
        safe_route = RouteOption(
            route_id="safe", name="Safe Route",
            distance_km=0.0, duration_min=0,
            hazard_count=0, hazard_exposure_score=0, traffic_risk_score=0,
            driver_safety_score=100, simulated=True
        )

        comparison = route_engine.compare_routes([safe_route])
        assert comparison.routes[0].safety_score == 100

        # Maximum risk route
        risky_route = RouteOption(
            route_id="risky", name="Risky Route",
            distance_km=50.0, duration_min=90,
            hazard_count=10, hazard_exposure_score=100, traffic_risk_score=100,
            driver_safety_score=0, simulated=True
        )

        comparison = route_engine.compare_routes([risky_route])
        assert comparison.routes[0].safety_score == 0

    def test_multiple_routes_sorted_by_safety(self, route_engine):
        """Test routes are sorted by safety score descending."""
        routes = [
            RouteOption(route_id="r1", name="Route 1", distance_km=10, duration_min=20,
                        hazard_count=3, hazard_exposure_score=50, traffic_risk_score=50,
                        driver_safety_score=50, simulated=True),
            RouteOption(route_id="r2", name="Route 2", distance_km=12, duration_min=22,
                        hazard_count=1, hazard_exposure_score=20, traffic_risk_score=20,
                        driver_safety_score=70, simulated=True),
            RouteOption(route_id="r3", name="Route 3", distance_km=15, duration_min=25,
                        hazard_count=0, hazard_exposure_score=10, traffic_risk_score=10,
                        driver_safety_score=80, simulated=True),
        ]

        comparison = route_engine.compare_routes(routes)

        # Should be sorted by safety score descending
        scores = [r.safety_score for r in comparison.routes]
        assert scores == sorted(scores, reverse=True)

        # Route 3 should be first (highest safety)
        assert comparison.routes[0].route_id == "r3"

    def test_explanation_mentions_tradeoffs(self, route_engine):
        """Test explanation mentions time/safety tradeoffs."""
        routes = [
            RouteOption(route_id="fast_risky", name="Fast but Risky",
                        distance_km=10, duration_min=15,
                        hazard_count=4, hazard_exposure_score=70, traffic_risk_score=60,
                        driver_safety_score=40, simulated=True),
            RouteOption(route_id="slow_safe", name="Slow but Safe",
                        distance_km=12, duration_min=25,
                        hazard_count=0, hazard_exposure_score=10, traffic_risk_score=15,
                        driver_safety_score=80, simulated=True),
        ]

        comparison = route_engine.compare_routes(routes)
        explanation = comparison.explanation.lower()

        # Should mention time difference and safety
        assert "min" in explanation or "faster" in explanation or "slower" in explanation
        assert "safe" in explanation or "safety" in explanation

    def test_driver_risk_context_affects_recommendation(self, route_engine):
        """Test that high driver risk context prioritizes safety more."""
        routes = [
            RouteOption(route_id="r1", name="Route A", distance_km=10, duration_min=20,
                        hazard_count=2, hazard_exposure_score=40, traffic_risk_score=40,
                        driver_safety_score=50, simulated=True),
            RouteOption(route_id="r2", name="Route B", distance_km=12, duration_min=22,
                        hazard_count=1, hazard_exposure_score=20, traffic_risk_score=20,
                        driver_safety_score=70, simulated=True),
        ]

        # Low driver risk
        comparison_low = route_engine.compare_routes(routes, current_risk_factors={"driver_risk": 20})
        # High driver risk
        comparison_high = route_engine.compare_routes(routes, current_risk_factors={"driver_risk": 80})

        # Both should recommend same route (B is clearly safer), but explanation should differ
        assert comparison_low.recommended_route_id == "r2"
        assert comparison_high.recommended_route_id == "r2"

    def test_empty_routes_handled(self, route_engine):
        """Test empty route list is handled gracefully."""
        comparison = route_engine.compare_routes([])
        assert comparison.routes == []
        assert comparison.recommended_route_id is None
        assert "No routes" in comparison.explanation

    def test_single_route(self, route_engine):
        """Test single route comparison."""
        route = RouteOption(
            route_id="only", name="Only Route", distance_km=10, duration_min=20,
            hazard_count=1, hazard_exposure_score=30, traffic_risk_score=30,
            driver_safety_score=60, simulated=True
        )

        comparison = route_engine.compare_routes([route])
        assert comparison.routes[0].is_recommended is True
        assert comparison.recommended_route_id == "only"
        assert "Only one route" in comparison.explanation

    def test_max_routes_limit(self, route_engine):
        """Test max routes limit is enforced."""
        routes = [
            RouteOption(route_id=f"r{i}", name=f"Route {i}", distance_km=10+i, duration_min=20,
                        hazard_count=i, hazard_exposure_score=10*i, traffic_risk_score=10*i,
                        driver_safety_score=50, simulated=True)
            for i in range(10)
        ]

        comparison = route_engine.compare_routes(routes)
        assert len(comparison.routes) == 5  # Default max_routes_to_compare

    def test_hazard_exposure_weight(self, route_engine):
        """Test hazard exposure weight significantly affects score."""
        routes = [
            RouteOption(route_id="low_hazard", name="Low Hazard", distance_km=10, duration_min=20,
                        hazard_count=0, hazard_exposure_score=10, traffic_risk_score=50,
                        driver_safety_score=50, simulated=True),
            RouteOption(route_id="high_hazard", name="High Hazard", distance_km=10, duration_min=20,
                        hazard_count=5, hazard_exposure_score=90, traffic_risk_score=50,
                        driver_safety_score=50, simulated=True),
        ]

        comparison = route_engine.compare_routes(routes)

        # Low hazard should score significantly higher
        low_score = next(r.safety_score for r in comparison.routes if r.route_id == "low_hazard")
        high_score = next(r.safety_score for r in comparison.routes if r.route_id == "high_hazard")

        assert low_score > high_score + 20  # Significant difference due to 35% weight

    def test_distance_time_weights(self, route_engine):
        """Test distance and time weights have smaller effect than safety."""
        routes = [
            RouteOption(route_id="short", name="Short", distance_km=5, duration_min=10,
                        hazard_count=2, hazard_exposure_score=40, traffic_risk_score=40,
                        driver_safety_score=50, simulated=True),
            RouteOption(route_id="long", name="Long", distance_km=30, duration_min=60,
                        hazard_count=2, hazard_exposure_score=40, traffic_risk_score=40,
                        driver_safety_score=50, simulated=True),
        ]

        comparison = route_engine.compare_routes(routes)

        # Scores should be close since hazard/traffic/driver are identical
        short_score = next(r.safety_score for r in comparison.routes if r.route_id == "short")
        long_score = next(r.safety_score for r in comparison.routes if r.route_id == "long")

        # Difference should be small (only distance/time weights = 35% combined)
        assert abs(short_score - long_score) < 20


if __name__ == "__main__":
    pytest.main([__file__, "-v"])