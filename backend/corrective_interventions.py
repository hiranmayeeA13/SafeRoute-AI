"""Driver feedback, corrective interventions, and grounded natural-language reasoning."""
from __future__ import annotations

import os
from typing import Any, Dict, List

INTERVENTION_MAP: Dict[str, str] = {
    "Overspeeding": "Reduce speed and maintain the posted speed limit.",
    "Tailgating": "Increase the following distance to maintain a safe 3-second headway buffer.",
    "Dangerous Lane Change": "Check mirrors and blind spots and signal clearly before changing lanes.",
    "Sudden Braking": "Maintain safe following distance and anticipate traffic flow ahead.",
    "Wrong-Way Driving": "Stop safely immediately and re-enter in the correct traffic direction.",
    "Collision Risk": "Slow down immediately, prepare emergency braking, and maintain safe separation.",
    "Pedestrian Hazard": "Reduce speed immediately and yield right-of-way to pedestrians and cyclists.",
    "Animal Hazard": "Slow down smoothly, avoid sudden swerving, and yield until the animal clears the roadway.",
    "Road Obstruction": "Slow down early, scan adjacent lanes, and bypass the obstruction safely.",
    "Road Obstruction / Surface Hazard": "Reduce speed and steer smoothly around damaged road surface or debris.",
    "Windshield Rain / Reduced Visibility": "Activate windshield wipers, turn on low-beam headlights, increase following distance to 4+ seconds, and reduce speed.",
    "Erratic Vehicle Movement": "Stabilize steering trajectory, avoid abrupt lateral maneuvers, and hold lane.",
    "Dangerous Overtaking": "Abort unsafe pass, verify clear sightline, and overtake only with safe lateral clearance.",
    "Rash Driving": "Smooth throttle and steering inputs; eliminate aggressive speed surges in traffic.",
}


def get_corrective_intervention(event_type: str) -> str:
    return INTERVENTION_MAP.get(
        event_type,
        "Reduce speed, increase situational awareness, and maintain safe lane discipline.",
    )


def generate_grounded_reasoning(
    event_type: str,
    severity: str,
    evidence: str,
    corrective_action: str,
) -> str:
    """Explain why an event is dangerous strictly from observed CV/tracker evidence.
    Uses an optional OpenAI-compatible/local endpoint only if explicitly configured via env,
    otherwise uses deterministic detection-grounded NLG reasoning (no paid API required)."""
    api_key = os.getenv("SAFEROUTE_LLM_API_KEY", "").strip()
    api_base = os.getenv("SAFEROUTE_LLM_BASE_URL", "").strip()
    model = os.getenv("SAFEROUTE_LLM_MODEL", "gpt-4o-mini")

    if api_key and api_base:
        try:
            import urllib.request
            import json

            payload = {
                "model": model,
                "temperature": 0.1,
                "max_tokens": 110,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a road safety analyst. Explain why the observed event is hazardous using ONLY "
                            "the provided computer-vision evidence. Do not invent objects, speeds, or numbers."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Event: {event_type} ({severity})\nEvidence: {evidence}\nIntervention: {corrective_action}",
                    },
                ],
            }
            req = urllib.request.Request(
                f"{api_base.rstrip('/')}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                msg = data["choices"][0]["message"]["content"].strip()
                if msg:
                    return msg
        except Exception:
            pass

    # Local grounded reasoning layer (deterministic, zero hallucination)
    why_map = {
        "Overspeeding": "Elevated speed narrows driver reaction margin and significantly increases stopping distance if traffic slows ahead.",
        "Tailgating": "Insufficient longitudinal headway leaves inadequate braking time if the lead vehicle decelerates suddenly.",
        "Dangerous Lane Change": "Rapid lateral lane transitions increase side-swipe risk and surprise adjacent drivers in blind spots.",
        "Sudden Braking": "Abrupt deceleration destabilizes traffic flow and elevates rear-end collision risk for trailing vehicles.",
        "Wrong-Way Driving": "Opposing dominant corridor flow creates an extreme head-on collision hazard with high closing velocity.",
        "Collision Risk": "Converging trajectories with shrinking separation indicate imminent impact risk without evasive braking.",
        "Pedestrian Hazard": "Vulnerable road users lack physical crash protection; proximity to moving vehicles requires immediate yielding.",
        "Road Obstruction": "Stationary vehicles or obstructions inside active travel lanes force abrupt swerves or rear-end impacts.",
        "Road Obstruction / Surface Hazard": "Surface damage or debris in the roadway can cause loss of tire traction or sudden evasive swerving.",
        "Windshield Rain / Reduced Visibility": "Raindrops on the windshield scatter light and reduce forward visibility while wet pavement increases braking distance.",
        "Erratic Vehicle Movement": "Repeated lateral steering reversals indicate unstable vehicle control and endanger neighboring lanes.",
        "Dangerous Overtaking": "Passing with tight lateral clearance at speed leaves minimal margin for unexpected lane shifts.",
        "Rash Driving": "Abrupt speed surges combined with dense traffic reduce predictability for surrounding road users.",
    }
    rationale = why_map.get(event_type, "Observed multi-frame kinematic anomaly elevates road safety risk.")
    return f"{rationale} Observed evidence: {evidence} Recommended action: {corrective_action}"


def build_session_reasoning_summary(
    session_meta: Dict[str, Any],
    alerts: List[Dict[str, Any]],
    safety_score: float,
    unique_tracks_count: int,
) -> str:
    """Build a natural-language safety assessment grounded strictly in actual session counts and alerts."""
    if not alerts:
        return (
            f"Analyzed {session_meta.get('processed_frames', 0)} frames across {unique_tracks_count} tracked road user(s) "
            f"using {session_meta.get('detector_model', 'CV detection')}. No unsafe driving maneuvers, collision trajectories, "
            f"or roadway obstructions exceeded alert thresholds, resulting in a safety score of {safety_score:.1f}/100."
        )

    sev_counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
    type_counts: Dict[str, int] = {}
    for a in alerts:
        sev = a.get("severity", "Medium")
        sev_counts[sev] = sev_counts.get(sev, 0) + 1
        et = a.get("event_type", "Hazard")
        type_counts[et] = type_counts.get(et, 0) + 1

    top_events = ", ".join(f"{k} ({v})" for k, v in sorted(type_counts.items(), key=lambda kv: kv[1], reverse=True)[:4])
    return (
        f"Processed {session_meta.get('processed_frames', 0)} frames ({session_meta.get('duration_sec', 0):.1f}s) "
        f"and tracked {unique_tracks_count} road user(s). Detected {len(alerts)} safety alert(s) "
        f"[{sev_counts['Critical']} Critical, {sev_counts['High']} High, {sev_counts['Medium']} Medium, {sev_counts['Low']} Low]. "
        f"Primary risk drivers: {top_events}. Overall safety score: {safety_score:.1f}/100. "
        f"Immediate corrective interventions have been generated for each flagged track."
    )
