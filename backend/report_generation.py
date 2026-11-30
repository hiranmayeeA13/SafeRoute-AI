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
    violation_summary: Dict[str, Any] | None = None,
    violation_receipt: Dict[str, Any] | None = None,
) -> str:
    summary = session.get("summary") or {}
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
        "situation_summary": summary,
        "automotive_telemetry": summary.get("automotive_telemetry"),
        "alerts": alerts,
        "incident_reports": incidents,
        "violation_summary": violation_summary,
        "violation_receipt": violation_receipt,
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
    violation_summary: Dict[str, Any] | None = None,
    violation_receipt: Dict[str, Any] | None = None,
) -> str:
    score = session.get("score_breakdown") or {}
    summary = session.get("summary") or {}
    telem = summary.get("automotive_telemetry") or {}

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
        f"## Situation Summary & Automotive Telemetry Context",
        f"{summary.get('situation_summary', 'No summary available.')}",
        f"",
        f"- **Peak Closure / TTC Window:** {telem.get('peak_closure_window', 'N/A')}",
        f"- **Recommended In-Cabin Interventions:** {', '.join(telem.get('in_cabin_interventions') or ['Post-Trip Driver Coaching Summary'])}",
        f"",
        f"> **Monocular Calibration Disclaimer:** {telem.get('monocular_disclaimer', summary.get('speed_measurement_note', 'Uncalibrated pixel-displacement proxy.'))}",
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
    if violation_summary:
        lines.extend([
            f"- **Preset:** {violation_summary.get('penalty_preset_label', 'Standard Consumer')} | "
            f"**Approved:** {violation_summary.get('approved_count', 0)} | "
            f"**Total Simulated Fine:** ₹{violation_summary.get('total_simulated_fine_inr', 0)} | "
            f"**Demerit Points:** {violation_summary.get('total_demerit_points', 0)}",
            "",
        ])
    if not incidents:
        lines.append("- No violation incident records generated.")
    else:
        for inc in incidents:
            lines.append(
                f"- **{inc['report_id']}** | {inc['violation_category']} | Status: `{inc['status']}` | "
                f"Illustrative Penalty: ₹{inc['illustrative_penalty_inr']} | {inc['penalty_note']}"
            )
    if violation_receipt:
        lines.extend([
            "",
            f"## Simulated Confirmation Receipt (`{violation_receipt.get('receipt_id')}`)",
            f"- **Status:** `{violation_receipt.get('status')}`",
            f"- **Generated At:** {violation_receipt.get('generated_at')}",
            f"- **Total Simulated Fine:** ₹{violation_receipt.get('total_simulated_fine_inr', 0)} | **Demerit Points:** {violation_receipt.get('total_demerit_points', 0)}",
        ])

    return "\n".join(lines)


def generate_csv_report(
    session: Dict[str, Any],
    alerts: List[Dict[str, Any]],
    incidents: List[Dict[str, Any]] | None = None,
    violation_summary: Dict[str, Any] | None = None,
) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["SiFRA x SafeRoute AI Safety Report", session["session_id"], session["filename"]])
    writer.writerow(["Safety Score", (session.get("score_breakdown") or {}).get("overall_score", "")])
    if violation_summary:
        writer.writerow([
            "Violation Summary",
            f"Approved={violation_summary.get('approved_count', 0)}",
            f"SimulatedFineINR={violation_summary.get('total_simulated_fine_inr', 0)}",
            f"DemeritPoints={violation_summary.get('total_demerit_points', 0)}",
        ])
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
        "Review Status",
    ])
    inc_by_alert = {i.get("alert_id"): i for i in (incidents or []) if i.get("alert_id")}
    for a in alerts:
        inc = inc_by_alert.get(a["alert_id"])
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
            inc.get("status") if inc else "N/A",
        ])
    return buf.getvalue()


def _pdf_escape(text: str) -> str:
    ascii_text = text.encode("latin-1", "replace").decode("latin-1")
    return ascii_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def generate_pdf_report(
    session: Dict[str, Any],
    alerts: List[Dict[str, Any]],
    incidents: List[Dict[str, Any]],
    violation_summary: Dict[str, Any] | None = None,
    violation_receipt: Dict[str, Any] | None = None,
) -> bytes:
    """Generate a clean multi-page A4 PDF safety report without external PDF dependencies."""
    import textwrap

    score = session.get("score_breakdown") or {}
    summary = session.get("summary") or {}

    # Each entry: (text, is_bold, font_size)
    doc_lines: List[tuple[str, bool, int]] = [
        ("SiFRA x SafeRoute AI - Dashcam Safety Report", True, 15),
        (f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", False, 9),
        ("", False, 8),
        (f"Session ID: {session['session_id']}   |   Video: {session['filename']}", True, 10),
        (
            f"Detector: {session.get('detector_model', 'N/A')}   |   "
            f"Frames: {session.get('processed_frames', 0)} ({summary.get('duration_analyzed_sec', session.get('duration_sec', 0))}s)",
            False,
            9,
        ),
        (f"Windshield Condition: {summary.get('windshield_condition', 'Clear')}", False, 9),
        (f"Overall Safety Score: {score.get('overall_score', 'N/A')}/100 ({score.get('grade', 'N/A')})", True, 12),
        ("", False, 8),
        ("Situation Summary", True, 11),
    ]

    for wline in textwrap.wrap(summary.get("situation_summary", "No summary available."), width=88):
        doc_lines.append((wline, False, 9))

    if score.get("formula_explanation"):
        doc_lines.append(("", False, 6))
        for wline in textwrap.wrap(f"Score Formula: {score['formula_explanation']}", width=88):
            doc_lines.append((wline, False, 8))

    if violation_summary or violation_receipt:
        doc_lines.extend([("", False, 6), ("Reviewed Violation & Simulated Penalty Summary", True, 11)])
        if violation_summary:
            doc_lines.append((
                f"Preset: {violation_summary.get('penalty_preset_label', 'Standard Consumer')} | "
                f"Approved: {violation_summary.get('approved_count', 0)} | "
                f"Simulated Fine: INR {violation_summary.get('total_simulated_fine_inr', 0)} | "
                f"Demerit Points: {violation_summary.get('total_demerit_points', 0)}",
                False,
                9,
            ))
        if violation_receipt:
            doc_lines.append((
                f"Receipt: {violation_receipt.get('receipt_id')} ({violation_receipt.get('status')})",
                True,
                9,
            ))

    doc_lines.extend([("", False, 8), (f"Safety Alerts & Driver Suggestions ({len(alerts)})", True, 11)])
    if not alerts:
        doc_lines.append(("No unsafe driving events or roadway hazards detected.", False, 9))
    else:
        for idx, a in enumerate(alerts, 1):
            doc_lines.append((
                f"{idx}. [{a['severity']}] {a['event_type']} @ {a['timestamp_sec']:.2f}s (Frame {a['frame_index']})",
                True,
                9,
            ))
            for wline in textwrap.wrap(f"Evidence: {a['evidence']}", width=86):
                doc_lines.append((f"   {wline}", False, 8))
            for wline in textwrap.wrap(f"Driver Suggestion: {a['corrective_action']}", width=86):
                doc_lines.append((f"   {wline}", False, 8))
            doc_lines.append(("", False, 4))

    # Paginate into A4 pages (595 x 842 pt)
    pages_ops: List[str] = []
    cur_ops: List[str] = []
    y = 795

    for text, is_bold, size in doc_lines:
        step = size + 5
        if y - step < 50:
            pages_ops.append("\n".join(cur_ops))
            cur_ops = []
            y = 795
        if text:
            font = "/F2" if is_bold else "/F1"
            cur_ops.append(f"BT {font} {size} Tf 48 {y} Td ({_pdf_escape(text)}) Tj ET")
        y -= step

    if cur_ops or not pages_ops:
        pages_ops.append("\n".join(cur_ops))

    # Build PDF objects: 1=Catalog, 2=Pages, 3=Helvetica, 4=Helvetica-Bold, then pairs of (Page, Content)
    objects: List[bytes] = []
    page_ids: List[int] = []
    next_id = 5
    page_objs: List[tuple[int, int, str]] = []
    for ops in pages_ops:
        pid = next_id
        cid = next_id + 1
        next_id += 2
        page_ids.append(pid)
        page_objs.append((pid, cid, ops))

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>\nendobj\n".encode("latin-1"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    objects.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n")

    for pid, cid, ops in page_objs:
        stream_bytes = ops.encode("latin-1", "replace")
        objects.append(
            f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {cid} 0 R >>\nendobj\n".encode("latin-1")
        )
        objects.append(
            f"{cid} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: List[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)
