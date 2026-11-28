"""Video upload validation, safe persistence, and OpenCV metadata probing."""
from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any, Dict

import cv2
from fastapi import HTTPException, UploadFile

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_UPLOAD_BYTES = 250 * 1024 * 1024  # 250 MB safety cap


def sanitize_filename(filename: str) -> str:
    name = Path(filename or "traffic_cam.mp4").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return cleaned or "traffic_cam.mp4"


def probe_video_metadata(video_path: Path) -> Dict[str, Any]:
    """Open video with OpenCV and verify readable frames & metadata."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise HTTPException(
            status_code=400,
            detail="Could not decode the uploaded video file. Please upload a valid MP4, AVI, MOV, MKV, or WebM video.",
        )

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.1 or fps > 240.0:
        fps = 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    ret, first_frame = cap.read()
    cap.release()
    if not ret or first_frame is None:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file contains no readable video frames.",
        )

    if width <= 0 or height <= 0:
        height, width = first_frame.shape[:2]

    duration_sec = round(total_frames / fps, 2) if total_frames > 0 else 0.0
    return {
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
    }


async def save_uploaded_video(
    upload: UploadFile,
    uploads_dir: Path,
) -> Dict[str, Any]:
    """Validate and stream an uploaded traffic camera video to disk."""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(upload.filename or "traffic_cam.mp4")
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    session_id = uuid.uuid4().hex[:12]
    dest_filename = f"{session_id}_{safe_name}"
    dest_path = uploads_dir / dest_filename

    total_written = 0
    chunk_size = 1024 * 1024
    with open(dest_path, "wb") as out:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            total_written += len(chunk)
            if total_written > MAX_UPLOAD_BYTES:
                out.close()
                dest_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Video exceeds 250 MB upload limit.")
            out.write(chunk)

    if total_written == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    try:
        meta = probe_video_metadata(dest_path)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise

    return {
        "session_id": session_id,
        "filename": safe_name,
        "stored_filename": dest_filename,
        "file_path": dest_path,
        "file_size_bytes": total_written,
        "original_video_url": f"/media/uploads/{dest_filename}",
        **meta,
    }
