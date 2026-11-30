"""Structured violation reporting and illustrative simulated penalty workflow."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


# Configurable illustrative penalty schedule (INR) — prototype simulation only
DEFAULT_ILLUSTRATIVE_PENALTY_INR: Dict[str, int] = {
    "Overspeeding": 2000,
    "Tailgating": 1500,
    "Dangerous Lane Change": 2000,
    "Sudden Braking": 1000,
    "Wrong-Way Driving": 5000,
    "Collision Risk": 3000,
    "Pedestrian Hazard": 2500,
    "Animal Hazard": 1500,
    "Road Obstruction": 1500,
    "Road Obstruction / Surface Hazard": 0,
    "Windshield Rain / Reduced Visibility": 500,
    "Erratic Vehicle Movement": 3500,
    "Dangerous Overtaking": 2500,
    "Rash Driving": 3000,
}

DEFAULT_DEMERIT_POINTS: Dict[str, int] = {
    "Overspeeding": 3,
    "Tailgating": 2,
    "Dangerous Lane Change": 3,
    "Sudden Braking": 2,
    "Wrong-Way Driving": 6,
    "Collision Risk": 4,
    "Pedestrian Hazard": 4,
    "Animal Hazard": 2,
    "Road Obstruction": 2,
    "Road Obstruction / Surface Hazard": 0,
    "Windshield Rain / Reduced Visibility": 1,
    "Erratic Vehicle Movement": 4,
    "Dangerous Overtaking": 3,
    "Rash Driving": 4,
}

MANDATORY_INTERVENTION_MAP: Dict[str, str] = {
    "Overspeeding": "ADAS Speed-Alert Threshold & Defensive Driving Micro-Module",
    "Tailgating": "ADAS Forward-Collision Warning (FCW) Headway Calibration",
    "Dangerous Lane Change": "Blind-Spot Mirror Check & Lane-Keep Coaching Module",
    "Sudden Braking": "Predictive Traffic Flow & Safe Following Buffer Module",
    "Wrong-Way Driving": "Mandatory Wrong-Way Corridor Awareness & Route Review",
    "Collision Risk": "ADAS Forward-Collision Warning (FCW) Calibration & Emergency Braking Drill",
    "Pedestrian Hazard": "Urban Vulnerable Road User (VRU) Yielding Refresher",
    "Animal Hazard": "Highway Animal-Crossing Hazard Anticipation Micro-Module",
    "Road Obstruction": "Early Hazard Scan & Lane-Clearance Decision Module",
    "Road Obstruction / Surface Hazard": "Road Surface Hazard & Wet-Traction Control Advisory",
    "Windshield Rain / Reduced Visibility": "Low-Visibility Wiper/Headlight & Headway Protocol",
    "Erratic Vehicle Movement": "Steering Stability & Lane Discipline Coaching Module",
    "Dangerous Overtaking": "Sightline Verification & Safe Overtaking Micro-Module",
    "Rash Driving": "Smooth Throttle/Braking Telemetry Coaching Program",
}

PENALTY_PRESETS: Dict[str, Dict[str, Any]] = {
    "standard_consumer": {"label": "Standard Consumer (1.0x)", "multiplier": 1.0},
    "commercial_fleet": {"label": "Commercial Fleet (2.0x)", "multiplier": 2.0},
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
        demerits = DEFAULT_DEMERIT_POINTS.get(event_type, 2)
        intervention = MANDATORY_INTERVENTION_MAP.get(
            event_type, "Defensive Driving Micro-Module"
        )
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
                "mandatory_intervention": intervention,
                "demerit_points": demerits,
                "evidence_frame_url": alert.get("snapshot_url"),
                "illustrative_penalty_inr": penalty,
                "penalty_note": PENALTY_DISCLAIMER,
                "status": "PENDING_REVIEW",
                "reviewer_notes": "",
                "submission_ref": None,
            }
        )

    return incidents


def compute_violation_summary(
    incidents: List[Dict[str, Any]],
    penalty_preset: str = "standard_consumer",
) -> Dict[str, Any]:
    """Compute active simulated penalty & demerit totals from human-reviewed incidents."""
    preset = PENALTY_PRESETS.get(penalty_preset, PENALTY_PRESETS["standard_consumer"])
    mult = float(preset["multiplier"])

    approved = [i for i in incidents if i.get("status") in {"APPROVED", "SUBMITTED_SIMULATION"}]
    dismissed = [i for i in incidents if i.get("status") == "REJECTED"]
    pending = [i for i in incidents if i.get("status") == "PENDING_REVIEW"]

    total_fine = sum(int(round(i.get("illustrative_penalty_inr", 0) * mult)) for i in approved)
    total_demerits = sum(
        DEFAULT_DEMERIT_POINTS.get(i.get("violation_category", ""), 2)
        for i in approved
    )
    interventions = list(
        dict.fromkeys(
            MANDATORY_INTERVENTION_MAP.get(i.get("violation_category", ""), "Defensive Driving Micro-Module")
            for i in approved
        )
    )

    return {
        "penalty_preset": penalty_preset if penalty_preset in PENALTY_PRESETS else "standard_consumer",
        "penalty_preset_label": preset["label"],
        "multiplier": mult,
        "total_incidents": len(incidents),
        "approved_count": len(approved),
        "dismissed_count": len(dismissed),
        "pending_count": len(pending),
        "total_simulated_fine_inr": total_fine,
        "total_demerit_points": total_demerits,
        "mandatory_interventions": interventions,
    }


def build_violation_receipt(
    session: Dict[str, Any],
    incidents: List[Dict[str, Any]],
    penalty_preset: str = "standard_consumer",
) -> Dict[str, Any]:
    """Generate a structured simulated violation confirmation receipt."""
    summary = compute_violation_summary(incidents, penalty_preset=penalty_preset)
    approved = [i for i in incidents if i.get("status") in {"APPROVED", "SUBMITTED_SIMULATION"}]
    return {
        "receipt_id": f"RCPT-{uuid.uuid4().hex[:8].upper()}",
        "generated_at": datetime.now(timezone.utc).isoformat() + "Z",
        "session_id": session["session_id"],
        "vehicle_or_clip": session.get("filename", "dashcam_clip.mp4"),
        "raw_ai_safety_score": session.get("safety_score"),
        "penalty_preset": summary["penalty_preset"],
        "penalty_preset_label": summary["penalty_preset_label"],
        "approved_violations_count": summary["approved_count"],
        "dismissed_violations_count": summary["dismissed_count"],
        "total_simulated_fine_inr": summary["total_simulated_fine_inr"],
        "total_demerit_points": summary["total_demerit_points"],
        "corrective_actions_assigned": summary["mandatory_interventions"],
        "approved_items": [
            {
                "report_id": i["report_id"],
                "category": i["violation_category"],
                "severity": i["severity"],
                "timestamp_sec": i["timestamp_sec"],
                "simulated_fine_inr": int(round(i.get("illustrative_penalty_inr", 0) * summary["multiplier"])),
                "demerit_points": DEFAULT_DEMERIT_POINTS.get(i["violation_category"], 2),
            }
            for i in approved
        ],
        "status": "SIMULATED — NON-ENFORCEMENT DEMO",
        "disclaimer": PENALTY_DISCLAIMER,
    }
