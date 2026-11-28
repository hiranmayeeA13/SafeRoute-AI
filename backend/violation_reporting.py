"""Structured violation reporting and illustrative simulated penalty workflow."""
from __future__ import annotations

import uuid
from typing import Any, Dict, List


# Configurable illustrative penalty schedule (INR) — prototype simulation only
DEFAULT_ILLUSTRATIVE_PENALTY_INR: Dict[str, int] = {
    "Overspeeding": 2000,
    "Tailgating": 1500,
    "Dangerous Lane Change": 2000,
    "Sudden Braking": 1000,
    "Wrong-Way Driving": 5000,
    "Collision Risk": 3000,
    "Pedestrian Hazard": 2500,
    "Road Obstruction": 1500,
    "Road Obstruction / Surface Hazard": 0,
    "Erratic Vehicle Movement": 3500,
    "Dangerous Overtaking": 2500,
    "Rash Driving": 3000,
}

PENALTY_DISCLAIMER = (
    "Illustrative simulated penalty for prototype demonstration only; "
    "not an official citation and not submitted to traffic authorities."
)


def build_incident_reports_from_alerts(
    alerts: List[Dict[str, Any]],
    penalty_overrides: Dict[str, int] | None = None,
) -> List[Dict[str, Any]]:
    """Create structured incident records from AI-detected safety alerts."""
    schedule = {**DEFAULT_ILLUSTRATIVE_PENALTY_INR, **(penalty_overrides or {})}
    incidents: List[Dict[str, Any]] = []

    for alert in alerts:
        event_type = alert["event_type"]
        # Road surface damage is an infrastructure hazard rather than a driver citation
        penalty = schedule.get(event_type, 1500)
        incidents.append(
            {
                "report_id": f"INC-{uuid.uuid4().hex[:8].upper()}",
                "alert_id": alert["alert_id"],
                "violation_category": event_type,
                "severity": alert["severity"],
                "timestamp_sec": alert["timestamp_sec"],
                "frame_index": alert["frame_index"],
                "track_id": alert.get("track_id"),
                "object_class": alert.get("object_class"),
                "confidence": alert["confidence"],
                "evidence_summary": alert["evidence"],
                "corrective_action": alert["corrective_action"],
                "evidence_frame_url": alert.get("snapshot_url"),
                "illustrative_penalty_inr": penalty,
                "penalty_note": PENALTY_DISCLAIMER,
                "status": "PENDING_REVIEW",
                "reviewer_notes": "",
                "submission_ref": None,
            }
        )

    return incidents
