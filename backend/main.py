"""SafeRoute AI — FastAPI Backend Server & API Router."""
from __future__ import annotations

import asyncio
import gc
import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.database import BackendDatabase
from backend.report_generation import (
    generate_csv_report,
    generate_json_report,
    generate_markdown_report,
    generate_pdf_report,
)
from backend.video_processor import process_traffic_video
from backend.video_upload import probe_video_metadata, save_uploaded_video
from backend.violation_reporting import (
    PENALTY_PRESETS,
    build_incident_reports_from_alerts,
    build_violation_receipt,
    compute_violation_summary,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"
CUBE_WEB_FILE = PROJECT_ROOT / "sfra-3d-cube-web" / "index.html"
CUBE_ALT_DIR = PROJECT_ROOT / "sifra-3d-cube"

for folder in (DATA_DIR, UPLOADS_DIR, OUTPUTS_DIR, MODELS_DIR, STATIC_DIR):
    folder.mkdir(parents=True, exist_ok=True)

db = BackendDatabase(DATA_DIR / "saferoute_api.db")
# Single-worker executor keeps peak RAM under Render Free tier's 512 MB limit
executor = ThreadPoolExecutor(max_workers=1)
_detector_lock = threading.Lock()
_shared_detector = None


def _get_shared_detector():
    global _shared_detector
    with _detector_lock:
        if _shared_detector is None:
            from backend.object_detection import RoadObjectDetector
            _shared_detector = RoadObjectDetector(models_dir=MODELS_DIR, conf_threshold=0.35)
        return _shared_detector

app = FastAPI(
    title="SiFRA × SafeRoute AI Backend",
    description="Intelligent Safety Alerts & Corrective Interventions API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/media/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/media/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


# --- Request Schemas ---

class AnalyzeRequest(BaseModel):
    speed_limit_kmh: float = Field(default=65.0, ge=20.0, le=160.0)
    sensitivity: float = Field(default=2.0, ge=0.0, le=4.0)
    max_frames: int = Field(default=160, ge=30, le=1200)
    auto_cleanup_previous: bool = False
    penalty_overrides: Optional[Dict[str, int]] = None


class StorageCleanupRequest(BaseModel):
    keep_session_id: Optional[str] = None


class IncidentReviewRequest(BaseModel):
    decision: str = Field(pattern="^(APPROVED|REJECTED|PENDING_REVIEW)$")
    reviewer_notes: str = ""
    illustrative_penalty_inr: Optional[int] = Field(default=None, ge=0, le=100000)


class SessionViolationReviewRequest(BaseModel):
    report_id: Optional[str] = None
    decision: Optional[str] = Field(default=None, pattern="^(APPROVED|REJECTED|PENDING_REVIEW)$")
    reviewer_notes: str = ""
    penalty_preset: str = Field(default="standard_consumer", pattern="^(standard_consumer|commercial_fleet)$")
    generate_receipt: bool = False


# --- Frontend & Demo Routes ---

@app.get("/", response_class=HTMLResponse)
async def serve_cube_frontend() -> Response:
    """Serve the exact existing SiFRA 3D Cube frontend without altering its design."""
    if CUBE_WEB_FILE.exists():
        return HTMLResponse(content=CUBE_WEB_FILE.read_text(encoding="utf-8"))
    alt_index = CUBE_ALT_DIR / "index.html"
    if alt_index.exists():
        return HTMLResponse(content=alt_index.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail="SiFRA 3D Cube frontend not found.")


@app.get("/demo", response_class=HTMLResponse)
async def serve_demo_interface() -> Response:
    """Serve the connected SafeRoute AI backend demo workspace."""
    demo_file = STATIC_DIR / "demo.html"
    if not demo_file.exists():
        raise HTTPException(status_code=404, detail="Demo interface not found.")
    return HTMLResponse(content=demo_file.read_text(encoding="utf-8"))


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)


@app.get("/manifest.json")
async def serve_pwa_manifest() -> Dict[str, Any]:
    """Serve Web App Manifest so mobile browsers can install SafeRoute AI to Home Screen."""
    return {
        "name": "SiFRA × SafeRoute AI",
        "short_name": "SafeRoute AI",
        "start_url": "/demo",
        "display": "standalone",
        "background_color": "#0e1114",
        "theme_color": "#0e1114",
        "orientation": "any",
        "description": "Dashcam AI safety alerts, collision risk detection, and driver suggestions.",
    }


def _cleanup_previous_media(keep_session_id: Optional[str] = None) -> Dict[str, Any]:
    """Delete previous uploaded videos, annotated outputs, and frame snapshots."""
    import shutil

    deleted_files = 0
    freed_bytes = 0

    for folder in (UPLOADS_DIR, OUTPUTS_DIR):
        if not folder.exists():
            continue
        for item in list(folder.iterdir()):
            if item.name == "snapshots":
                continue
            if keep_session_id and item.name.startswith(f"{keep_session_id}_"):
                continue
            if item.is_file():
                try:
                    sz = item.stat().st_size
                    item.unlink(missing_ok=True)
                    freed_bytes += sz
                    deleted_files += 1
                except OSError:
                    pass

    snapshots_root = OUTPUTS_DIR / "snapshots"
    if snapshots_root.exists():
        for sub in list(snapshots_root.iterdir()):
            if keep_session_id and sub.name == keep_session_id:
                continue
            if sub.is_dir():
                for f in sub.rglob("*"):
                    if f.is_file():
                        freed_bytes += f.stat().st_size
                        deleted_files += 1
                shutil.rmtree(sub, ignore_errors=True)
            elif sub.is_file():
                freed_bytes += sub.stat().st_size
                sub.unlink(missing_ok=True)
                deleted_files += 1

    db.clear_sessions(keep_session_id=keep_session_id)
    return {
        "deleted_files": deleted_files,
        "freed_bytes": freed_bytes,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
    }


@app.get("/api/storage/stats")
async def get_storage_stats() -> Dict[str, Any]:
    files = [p for p in (*UPLOADS_DIR.rglob("*"), *OUTPUTS_DIR.rglob("*")) if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    return {
        "file_count": len(files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }


@app.post("/api/storage/cleanup")
async def cleanup_storage(body: Optional[StorageCleanupRequest] = None) -> Dict[str, Any]:
    keep_id = body.keep_session_id if body else None
    result = _cleanup_previous_media(keep_session_id=keep_id)
    return {"status": "cleaned", **result}


# --- Health & Status ---

@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    yolo_weights = (MODELS_DIR / "yolov4-tiny.weights").exists() and (MODELS_DIR / "yolov4-tiny.cfg").exists()
    yolo_pt = (MODELS_DIR / "yolov8n.pt").exists()
    return {
        "status": "online",
        "service": "SiFRA × SafeRoute AI Backend",
        "yolo_dnn_ready": yolo_weights,
        "yolo_pt_ready": yolo_pt,
        "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
    }


# --- Video Upload & Benchmark Sample ---

@app.post("/api/videos/upload")
async def upload_video(
    file: UploadFile = File(...),
    speed_limit_kmh: float = Form(65.0),
) -> Dict[str, Any]:
    """Upload a traffic camera video (.mp4, .avi, .mov, .mkv, .webm) and probe metadata."""
    info = await save_uploaded_video(file, UPLOADS_DIR)
    session = db.create_session(
        session_id=info["session_id"],
        filename=info["filename"],
        original_video_url=info["original_video_url"],
        fps=info["fps"],
        total_frames=info["total_frames"],
        duration_sec=info["duration_sec"],
        video_width=info["width"],
        video_height=info["height"],
        speed_limit_kmh=speed_limit_kmh,
    )
    return {
        "session": session,
        "file_size_bytes": info["file_size_bytes"],
        "message": "Video uploaded and validated. Ready for AI analysis.",
    }


@app.post("/api/samples/load-benchmark")
async def load_benchmark_video() -> Dict[str, Any]:
    """Load the bundled sample dashcam MP4 (or generate fallback) into uploads for immediate end-to-end testing."""
    import shutil

    session_id = uuid.uuid4().hex[:12]
    sample_src = PROJECT_ROOT / "data" / "traffic_samples" / "sample_dashcam.mp4"
    if sample_src.exists():
        filename = "sample_dashcam.mp4"
        stored_name = f"{session_id}_{filename}"
        dest_path = UPLOADS_DIR / stored_name
        shutil.copy2(sample_src, dest_path)
    else:
        from modules.traffic_ai import generate_sample_traffic_video

        filename = "highway_rash_benchmark.mp4"
        stored_name = f"{session_id}_{filename}"
        dest_path = UPLOADS_DIR / stored_name
        generate_sample_traffic_video(str(dest_path), duration_sec=6, fps=24)

    meta = probe_video_metadata(dest_path)

    session = db.create_session(
        session_id=session_id,
        filename=filename,
        original_video_url=f"/media/uploads/{stored_name}",
        fps=meta["fps"],
        total_frames=meta["total_frames"],
        duration_sec=meta["duration_sec"],
        video_width=meta["width"],
        video_height=meta["height"],
        speed_limit_kmh=65.0,
    )
    return {"session": session, "message": "Sample dashcam video prepared for real CV analysis."}


# --- Async Video Analysis Pipeline ---

def _run_analysis_job(session_id: str, video_path: Path, params: AnalyzeRequest) -> None:
    try:
        db.update_progress(session_id, "processing", 2.0, "Initializing AI pipeline", 0)

        def on_progress(pct: float, stage: str, processed: int, model_name: Optional[str]) -> None:
            db.update_progress(session_id, "processing", pct, stage, processed, model_name)

        result = process_traffic_video(
            video_path=video_path,
            session_id=session_id,
            models_dir=MODELS_DIR,
            outputs_dir=OUTPUTS_DIR,
            speed_limit_kmh=params.speed_limit_kmh,
            sensitivity=params.sensitivity,
            max_frames=min(params.max_frames, 240) if os.getenv("RENDER") else params.max_frames,
            progress_cb=on_progress,
            detector=_get_shared_detector(),
        )

        alerts = result["alerts"]
        incidents = build_incident_reports_from_alerts(alerts, penalty_overrides=params.penalty_overrides)

        db.replace_alerts(session_id, alerts)
        db.replace_incidents(session_id, incidents)
        db.complete_session(
            session_id=session_id,
            annotated_video_url=result["annotated_video_url"],
            detector_model=result["detector_model"],
            processed_frames=result["processed_frames"],
            safety_score=result["score_data"]["overall_score"],
            score_breakdown=result["score_data"],
            summary=result["summary"],
            detections_payload=result["detections_payload"],
        )
    except Exception as exc:
        db.fail_session(session_id, str(exc))
    finally:
        gc.collect()


@app.post("/api/videos/{session_id}/analyze")
async def start_analysis(
    session_id: str,
    body: AnalyzeRequest,
    background_tasks: BackgroundTasks,
) -> Dict[str, Any]:
    """Start asynchronous AI object detection, tracking, and safety analysis."""
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    orig_url = session.get("original_video_url") or ""
    stored_name = Path(orig_url).name
    video_path = UPLOADS_DIR / stored_name
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Uploaded video file missing on disk.")

    if body.auto_cleanup_previous:
        _cleanup_previous_media(keep_session_id=session_id)

    db.update_progress(session_id, "processing", 1.0, "Starting background AI worker", 0)
    loop = asyncio.get_running_loop()
    background_tasks.add_task(loop.run_in_executor, executor, _run_analysis_job, session_id, video_path, body)

    return {
        "session_id": session_id,
        "status": "processing",
        "message": "AI video analysis started asynchronously.",
    }


@app.get("/api/sessions/{session_id}/progress")
async def get_analysis_progress(session_id: str) -> Dict[str, Any]:
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {
        "session_id": session["session_id"],
        "status": session["status"],
        "progress": session["progress"],
        "current_stage": session["current_stage"],
        "processed_frames": session["processed_frames"],
        "total_frames": session["total_frames"],
        "detector_model": session.get("detector_model", ""),
        "error_message": session.get("error_message"),
    }


@app.websocket("/ws/sessions/{session_id}/progress")
async def ws_analysis_progress(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    try:
        while True:
            session = db.get_session(session_id)
            if not session:
                await websocket.send_json({"error": "Session not found"})
                break
            await websocket.send_json(
                {
                    "session_id": session["session_id"],
                    "status": session["status"],
                    "progress": session["progress"],
                    "current_stage": session["current_stage"],
                    "processed_frames": session["processed_frames"],
                    "total_frames": session["total_frames"],
                    "detector_model": session.get("detector_model", ""),
                    "error_message": session.get("error_message"),
                }
            )
            if session["status"] in {"completed", "failed"}:
                break
            await asyncio.sleep(0.4)
    except WebSocketDisconnect:
        pass


# --- Results, Alerts, Score, Sessions & Reports ---

@app.get("/api/sessions")
async def list_sessions() -> Dict[str, Any]:
    sessions = db.list_sessions(limit=25)
    completed = [s for s in sessions if s["status"] == "completed"]
    avg_score = (
        round(sum(s["safety_score"] or 0.0 for s in completed) / len(completed), 1)
        if completed
        else None
    )
    return {
        "sessions": sessions,
        "comparison_summary": {
            "total_sessions": len(sessions),
            "completed_sessions": len(completed),
            "average_safety_score": avg_score,
        },
    }


@app.get("/api/sessions/{session_id}/results")
async def get_session_results(session_id: str) -> Dict[str, Any]:
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Please re-upload or load the sample video.")
    alerts = db.get_alerts(session_id)
    incidents = db.get_incidents(session_id)
    receipt = db.get_violation_receipt(session_id)
    preset = (receipt or {}).get("penalty_preset", "standard_consumer")
    return {
        "session": session,
        "alerts": alerts,
        "incidents": incidents,
        "violation_summary": compute_violation_summary(incidents, penalty_preset=preset),
        "violation_receipt": receipt,
    }


@app.get("/api/sessions/{session_id}/alerts")
async def get_session_alerts(session_id: str) -> Dict[str, Any]:
    if not db.get_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"session_id": session_id, "alerts": db.get_alerts(session_id)}


@app.get("/api/sessions/{session_id}/score")
async def get_session_score(session_id: str) -> Dict[str, Any]:
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {
        "session_id": session_id,
        "safety_score": session.get("safety_score"),
        "score_breakdown": session.get("score_breakdown"),
    }


@app.get("/api/sessions/{session_id}/incidents")
async def get_session_incidents(session_id: str) -> Dict[str, Any]:
    if not db.get_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"session_id": session_id, "incidents": db.get_incidents(session_id)}


@app.post("/api/incidents/{report_id}/review")
async def review_incident(report_id: str, body: IncidentReviewRequest) -> Dict[str, Any]:
    updated = db.update_incident(
        report_id=report_id,
        status=body.decision,
        reviewer_notes=body.reviewer_notes,
        illustrative_penalty_inr=body.illustrative_penalty_inr,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Incident report not found.")
    return {"incident": updated, "message": f"Incident {report_id} marked as {body.decision}."}


@app.post("/api/incidents/{report_id}/simulate-submit")
async def simulate_violation_submission(report_id: str) -> Dict[str, Any]:
    current = db.get_incident(report_id)
    if not current:
        raise HTTPException(status_code=404, detail="Incident report not found.")
    if current["status"] == "REJECTED":
        raise HTTPException(status_code=400, detail="Cannot submit a rejected incident report.")

    sim_ref = f"SIM-SUB-{uuid.uuid4().hex[:8].upper()}"
    updated = db.update_incident(
        report_id=report_id,
        status="SUBMITTED_SIMULATION",
        submission_ref=sim_ref,
    )
    return {
        "incident": updated,
        "confirmation": {
            "submission_ref": sim_ref,
            "submitted_at": datetime.now(timezone.utc).isoformat() + "Z",
            "simulated_only": True,
            "notice": "Prototype simulation confirmation only. No report was sent to official traffic authorities.",
        },
    }


@app.post("/api/sessions/{session_id}/violations/review")
async def review_session_violations(
    session_id: str, body: SessionViolationReviewRequest
) -> Dict[str, Any]:
    """Review violations for a session, recalculate simulated penalty summary, and optionally issue a receipt."""
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if body.report_id and body.decision:
        updated = db.update_incident(
            report_id=body.report_id,
            status=body.decision,
            reviewer_notes=body.reviewer_notes,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Incident report not found.")

    incidents = db.get_incidents(session_id)
    summary = compute_violation_summary(incidents, penalty_preset=body.penalty_preset)
    receipt = db.get_violation_receipt(session_id)

    if body.generate_receipt:
        receipt = build_violation_receipt(session, incidents, penalty_preset=body.penalty_preset)
        db.save_violation_receipt(session_id, receipt, penalty_preset=body.penalty_preset)

    return {
        "session_id": session_id,
        "incidents": incidents,
        "violation_summary": summary,
        "violation_receipt": receipt,
    }


@app.get("/api/sessions/{session_id}/violations/receipt")
async def download_violation_receipt(
    session_id: str,
    format: str = Query(default="json", pattern="^(json|md)$"),
) -> Response:
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    receipt = db.get_violation_receipt(session_id)
    if not receipt:
        incidents = db.get_incidents(session_id)
        receipt = build_violation_receipt(session, incidents)
        db.save_violation_receipt(session_id, receipt)

    if format == "md":
        lines = [
            f"# SiFRA x SafeRoute AI — Simulated Violation Confirmation Receipt",
            f"- **Receipt ID:** `{receipt['receipt_id']}`",
            f"- **Status:** `{receipt['status']}`",
            f"- **Generated At:** {receipt['generated_at']}",
            f"- **Session ID:** `{receipt['session_id']}`",
            f"- **Clip:** `{receipt['vehicle_or_clip']}`",
            f"- **Penalty Preset:** {receipt['penalty_preset_label']}",
            f"- **Approved Violations:** {receipt['approved_violations_count']}",
            f"- **Total Simulated Fine:** INR {receipt['total_simulated_fine_inr']}",
            f"- **Driver Safety Demerit Points:** {receipt['total_demerit_points']}",
            f"- **Corrective Actions Assigned:** {', '.join(receipt.get('corrective_actions_assigned') or ['None'])}",
            "",
            f"> {receipt['disclaimer']}",
        ]
        return PlainTextResponse(
            content="\n".join(lines),
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="violation_receipt_{session_id}.md"'},
        )
    return Response(
        content=json.dumps(receipt, indent=2, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="violation_receipt_{session_id}.json"'},
    )


@app.get("/api/sessions/{session_id}/annotated-video")
async def download_annotated_video(session_id: str) -> Response:
    """Download the annotated MP4 video with AI detection overlays burned in."""
    session = db.get_session(session_id)
    if not session or not session.get("annotated_video_url"):
        raise HTTPException(status_code=404, detail="Annotated video not available for this session.")
    file_name = Path(session["annotated_video_url"]).name
    file_path = OUTPUTS_DIR / file_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Annotated video file missing on disk.")
    return FileResponse(
        path=str(file_path),
        media_type="video/mp4",
        filename=f"saferoute_{session_id}_annotated.mp4",
    )


@app.get("/api/sessions/{session_id}/report")
async def download_report(
    session_id: str,
    format: str = Query(default="pdf", pattern="^(pdf|json|md|csv)$"),
) -> Response:
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    alerts = db.get_alerts(session_id)
    incidents = db.get_incidents(session_id)
    receipt = db.get_violation_receipt(session_id)
    preset = (receipt or {}).get("penalty_preset", "standard_consumer")
    v_summary = compute_violation_summary(incidents, penalty_preset=preset)

    if format == "pdf":
        pdf_bytes = generate_pdf_report(session, alerts, incidents, violation_summary=v_summary, violation_receipt=receipt)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="saferoute_report_{session_id}.pdf"'},
        )
    if format == "json":
        content = generate_json_report(session, alerts, incidents, violation_summary=v_summary, violation_receipt=receipt)
        return Response(
            content=content,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="sifra_report_{session_id}.json"'},
        )
    if format == "md":
        content = generate_markdown_report(session, alerts, incidents, violation_summary=v_summary, violation_receipt=receipt)
        return PlainTextResponse(
            content=content,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="sifra_report_{session_id}.md"'},
        )
    content = generate_csv_report(session, alerts, incidents=incidents, violation_summary=v_summary)
    return Response(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="sifra_report_{session_id}.csv"'},
    )
