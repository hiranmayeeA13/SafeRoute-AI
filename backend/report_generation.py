"""Downloadable safety report generation (JSON, Markdown, and CSV)."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any, Dict, List


def generate_json_report(
    session: Dict[str, Any],
    alerts: List[Dict[str, Any]],
    incidents: List[Dict[str, Any]],
) -> str:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat() + "Z",
        "platform": "SiFRA × SafeRoute AI — Intelligent Safety Alerts & Corrective Interventions",
        "session": {
            "session_id": session["session_id"],
            "filename": session["filename"],
            "status": session["status"],
            "fps": session["fps"],
            "duration_sec": session["duration_sec"],
            "processed_frames": session["processed_frames"],
            "detector_model": session.get("detector_model"),
            "tracker_method": session.get("tracker_method"),
            "speed_limit_proxy_kmh": session.get("speed_limit_kmh"),
        },
        "safety_score": session.get("score_breakdown"),
        "situation_summary": session.get("summary"),
        "alerts": alerts,
        "incident_reports": incidents,
        "simulation_disclaimer": (
            "Any violation penalties or simulated submissions in this report are illustrative prototype "
            "simulations only and are not official submissions to traffic authorities."
        ),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def generate_markdown_report(
    session: Dict[str, Any],
    alerts: List[Dict[str, Any]],
    incidents: List[Dict[str, Any]],
) -> str:
    score = session.get("score_breakdown") or {}
    summary = session.get("summary") or {}

    lines = [
        f"# SiFRA × SafeRoute AI — Safety Analysis Report",
        f"",
        f"- **Session ID:** `{session['session_id']}`",
        f"- **Video File:** `{session['filename']}`",
        f"- **Detector Model:** {session.get('detector_model', 'N/A')}",
        f"- **Tracker:** {session.get('tracker_method', 'N/A')}",
        f"- **Processed Frames:** {session.get('processed_frames', 0)} ({summary.get('duration_analyzed_sec', session.get('duration_sec', 0))}s)",
        f"- **Overall Safety Score:** **{score.get('overall_score', 'N/A')}/100 ({score.get('grade', 'N/A')})**",
        f"",
        f"## Situation Summary",
        f"{summary.get('situation_summary', 'No summary available.')}",
        f"",
        f"> **Speed Measurement Note:** {summary.get('speed_measurement_note', 'Uncalibrated pixel-displacement proxy.')}",
        f"",
        f"## Safety Score Formula",
        f"`{score.get('formula_explanation', 'N/A')}`",
        f"",
        f"## Timestamped Safety Alerts & Corrective Interventions ({len(alerts)})",
    ]

    if not alerts:
        lines.append("- No unsafe driving events or roadway hazards triggered alerts.")
    else:
        for a in alerts:
            lines.extend(
                [
                    f"### [{a['severity']}] {a['event_type']} @ {a['timestamp_sec']:.2f}s (Frame {a['frame_index']})",
                    f"- **Track / Object:** #{a.get('track_id') or 'ROI'} ({a.get('object_class', 'N/A')})",
                    f"- **Confidence:** {a['confidence']:.2f}",
                    f"- **Evidence:** {a['evidence']}",
                    f"- **Why It Matters:** {a.get('reasoning', '')}",
                    f"- **Corrective Intervention:** {a['corrective_action']}",
                    "",
                ]
            )

    lines.extend([f"## Simulated Incident & Violation Reports ({len(incidents)})", ""])
    if not incidents:
        lines.append("- No violation incident records generated.")
    else:
        for inc in incidents:
            lines.append(
                f"- **{inc['report_id']}** | {inc['violation_category']} | Status: `{inc['status']}` | "
                f"Illustrative Penalty: ₹{inc['illustrative_penalty_inr']} | {inc['penalty_note']}"
            )

    return "\n".join(lines)


def generate_csv_report(
    session: Dict[str, Any],
    alerts: List[Dict[str, Any]],
) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["SiFRA x SafeRoute AI Safety Report", session["session_id"], session["filename"]])
    writer.writerow(["Safety Score", (session.get("score_breakdown") or {}).get("overall_score", "")])
    writer.writerow([])
    writer.writerow([
        "Alert ID",
        "Timestamp (s)",
        "Frame",
        "Severity",
        "Event Type",
        "Track ID",
        "Object Class",
        "Confidence",
        "Evidence",
        "Corrective Intervention",
    ])
    for a in alerts:
        writer.writerow([
            a["alert_id"],
            a["timestamp_sec"],
            a["frame_index"],
            a["severity"],
            a["event_type"],
            a.get("track_id") or "",
            a.get("object_class") or "",
            a["confidence"],
            a["evidence"],
            a["corrective_action"],
        ])
    return buf.getvalue()
