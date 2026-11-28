"""End-to-end integration tests for SiFRA × SafeRoute AI FastAPI backend."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client():
    return TestClient(app)


def _create_realistic_test_video(path: Path, frames: int = 36, fps: int = 12) -> Path:
    """Create a small real MP4 test clip with moving objects for CV & tracker verification."""
    w, h = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for i in range(frames):
        frame = np.full((h, w, 3), (62, 66, 72), dtype=np.uint8)
        # Road surface & lane stripes
        cv2.rectangle(frame, (80, 0), (560, h), (46, 50, 56), -1)
        # Car 1: steady downward
        y1 = 30 + i * 5
        cv2.rectangle(frame, (150, y1), (205, y1 + 70), (200, 110, 40), -1)
        # Car 2: aggressive lateral swerve + high speed
        x2 = int(320 + np.sin(i * 0.5) * 110)
        y2 = 20 + i * 8
        cv2.rectangle(frame, (x2, y2), (x2 + 52, y2 + 68), (35, 35, 220), -1)
        out.write(frame)
    out.release()
    return path


def test_frontend_and_demo_routes(client):
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "SiFRA" in r_home.text
    assert 'id="open-demo-btn"' in r_home.text
    assert "Explore Demo" in r_home.text

    r_demo = client.get("/demo")
    assert r_demo.status_code == 200
    assert "Back to SiFRA 3D Cube" in r_demo.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "online"


def test_upload_validation_rejects_unsupported_extension(client):
    resp = client.post(
        "/api/videos/upload",
        files={"file": ("not_a_video.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400


def test_full_video_analysis_scoring_incidents_and_reports(client, tmp_path):
    video_path = _create_realistic_test_video(tmp_path / "traffic_clip.mp4")

    with open(video_path, "rb") as f:
        up = client.post(
            "/api/videos/upload",
            files={"file": ("traffic_clip.mp4", f, "video/mp4")},
            data={"speed_limit_kmh": "60"},
        )
    assert up.status_code == 200
    session_id = up.json()["session"]["session_id"]

    start = client.post(
        f"/api/videos/{session_id}/analyze",
        json={"speed_limit_kmh": 60.0, "sensitivity": 1.2, "max_frames": 60},
    )
    assert start.status_code == 200

    # Poll until completed
    final_status = None
    for _ in range(80):
        prog = client.get(f"/api/sessions/{session_id}/progress")
        assert prog.status_code == 200
        final_status = prog.json()["status"]
        if final_status in {"completed", "failed"}:
            break
        time.sleep(0.25)

    assert final_status == "completed"

    res = client.get(f"/api/sessions/{session_id}/results")
    assert res.status_code == 200
    payload = res.json()
    session = payload["session"]
    assert session["processed_frames"] > 0
    assert session["safety_score"] is not None
    assert 0.0 <= session["safety_score"] <= 100.0
    assert session["summary"]["detector_model"] != ""
    assert len(session["detections"]["frame_overlays"]) > 0

    # Reports download (PDF, JSON, Markdown, CSV)
    for fmt in ("pdf", "json", "md", "csv"):
        dl = client.get(f"/api/sessions/{session_id}/report?format={fmt}")
        assert dl.status_code == 200
        assert len(dl.content) > 40
        if fmt == "pdf":
            assert dl.content.startswith(b"%PDF-1.4")

    # If incidents were created, test review + simulated submission
    incidents = payload["incidents"]
    if incidents:
        inc_id = incidents[0]["report_id"]
        rev = client.post(
            f"/api/incidents/{inc_id}/review",
            json={"decision": "APPROVED", "reviewer_notes": "Confirmed swerve", "illustrative_penalty_inr": 2500},
        )
        assert rev.status_code == 200
        assert rev.json()["incident"]["status"] == "APPROVED"

        sub = client.post(f"/api/incidents/{inc_id}/simulate-submit")
        assert sub.status_code == 200
        assert sub.json()["incident"]["status"] == "SUBMITTED_SIMULATION"
        assert sub.json()["confirmation"]["simulated_only"] is True


def test_benchmark_sample_detects_rash_driving_and_alerts(client):
    bench = client.post("/api/samples/load-benchmark")
    assert bench.status_code == 200
    session_id = bench.json()["session"]["session_id"]

    start = client.post(
        f"/api/videos/{session_id}/analyze",
        json={"speed_limit_kmh": 60.0, "sensitivity": 1.2, "max_frames": 72},
    )
    assert start.status_code == 200

    final_status = None
    for _ in range(240):
        prog = client.get(f"/api/sessions/{session_id}/progress")
        assert prog.status_code == 200
        final_status = prog.json()["status"]
        if final_status in {"completed", "failed"}:
            break
        time.sleep(0.25)

    assert final_status == "completed"
    res = client.get(f"/api/sessions/{session_id}/results").json()
    assert res["session"]["summary"]["unique_tracked_objects"] >= 2
    assert len(res["alerts"]) >= 1
    assert len(res["incidents"]) >= 1
    assert res["session"]["safety_score"] < 100.0
    assert res["alerts"][0]["corrective_action"]

    stats = client.get("/api/storage/stats")
    assert stats.status_code == 200
    assert stats.json()["file_count"] >= 1

    clean = client.post("/api/storage/cleanup", json={"keep_session_id": None})
    assert clean.status_code == 200
    assert clean.json()["status"] == "cleaned"
    assert clean.json()["deleted_files"] >= 1

