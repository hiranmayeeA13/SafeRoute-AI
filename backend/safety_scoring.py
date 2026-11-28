"""Exposure-normalized, transparent driver & traffic safety scoring."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List


SEVERITY_WEIGHT = {
    "Low": 2.0,
    "Medium": 5.0,
    "High": 10.0,
    "Critical": 16.0,
}


def compute_safety_score(
    alerts: List[Dict[str, Any]],
    total_tracked_objects: int,
    duration_sec: float,
) -> Dict[str, Any]:
    """Calculate an exposure-normalized 0-100 safety score so busy multi-vehicle videos
    do not collapse to 0/100 from raw alert summation."""
    severity_counts = Counter(a["severity"] for a in alerts)
    event_counts = Counter(a["event_type"] for a in alerts)
    track_violation_counts = Counter(a["track_id"] for a in alerts if a.get("track_id") is not None)

    raw_severity_points = sum(SEVERITY_WEIGHT.get(a["severity"], 5.0) for a in alerts)
    repeat_offenses = sum(max(0, cnt - 1) for cnt in track_violation_counts.values())
    repeat_points = repeat_offenses * 2.5

    collision_events = sum(
        1 for a in alerts if a["event_type"] in {"Collision Risk", "Pedestrian Hazard", "Wrong-Way Driving"}
    )
    collision_points = collision_events * 3.0

    violating_tracks = len(track_violation_counts)
    compliant_tracks = max(0, total_tracked_objects - violating_tracks)
    compliant_ratio = (compliant_tracks / total_tracked_objects) if total_tracked_objects > 0 else 1.0

    if not alerts:
        final_score = 100.0
        risk_density = 0.0
        exposure_factor = max(1.0, float(total_tracked_objects))
    else:
        # Normalize total risk by traffic exposure (tracked road users + clip duration)
        exposure_factor = max(3.5, total_tracked_objects * 0.75 + duration_sec / 10.0)
        total_risk_points = raw_severity_points + repeat_points + collision_points
        risk_density = total_risk_points / exposure_factor
        # Smooth exponential mapping:
        # - Low risk density (0.5) -> ~89/100 (Safe)
        # - Moderate risk density (1.8) -> ~66/100 (Moderate Risk)
        # - High risk density (3.8) -> ~41/100 (High Risk)
        # - Severe rash/collision clip (6.0+) -> <25/100 (Critical Risk)
        final_score = round(max(0.0, min(100.0, 100.0 * math.exp(-0.23 * risk_density))), 1)

    if final_score >= 82:
        grade = "Safe"
    elif final_score >= 60:
        grade = "Moderate Risk"
    elif final_score >= 35:
        grade = "High Risk"
    else:
        grade = "Critical Risk"

    high_risk_behaviors = [
        {"event_type": et, "count": cnt}
        for et, cnt in event_counts.most_common()
    ]

    formula_explanation = (
        f"Score = 100 × exp(-0.23 × RiskDensity), where RiskDensity = "
        f"({raw_severity_points:.1f} [severity] + {repeat_points:.1f} [{repeat_offenses} repeat] + "
        f"{collision_points:.1f} [{collision_events} critical/collision]) / {exposure_factor:.2f} [exposure] "
        f"= {risk_density:.2f} → {final_score:.1f}/100 ({compliant_tracks}/{total_tracked_objects} compliant road users)"
    )

    return {
        "overall_score": final_score,
        "grade": grade,
        "duration_sec": round(duration_sec, 2),
        "total_tracked_objects": total_tracked_objects,
        "compliant_tracks": compliant_tracks,
        "violating_tracks": violating_tracks,
        "compliant_ratio": round(compliant_ratio, 3),
        "total_alerts": len(alerts),
        "severity_breakdown": {
            "Critical": severity_counts.get("Critical", 0),
            "High": severity_counts.get("High", 0),
            "Medium": severity_counts.get("Medium", 0),
            "Low": severity_counts.get("Low", 0),
        },
        "event_breakdown": dict(event_counts),
        "high_risk_summary": high_risk_behaviors,
        "deductions": {
            "raw_severity_points": round(raw_severity_points, 1),
            "repeat_points": round(repeat_points, 1),
            "collision_points": round(collision_points, 1),
            "exposure_factor": round(exposure_factor, 2),
            "risk_density": round(risk_density, 2),
        },
        "formula_explanation": formula_explanation,
    }
