"""SQLite persistence layer for SafeRoute AI FastAPI backend."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class BackendDatabase:
    """Thread-safe SQLite storage for video analysis sessions, alerts, and violation reports."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.sessions_dir = self.db_path.parent / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self):
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
            except sqlite3.OperationalError:
                pass
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS analysis_sessions (
                    session_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    original_video_url TEXT,
                    annotated_video_url TEXT,
                    status TEXT NOT NULL DEFAULT 'queued',
                    progress REAL NOT NULL DEFAULT 0.0,
                    current_stage TEXT NOT NULL DEFAULT 'Uploaded',
                    fps REAL DEFAULT 0.0,
                    total_frames INTEGER DEFAULT 0,
                    processed_frames INTEGER DEFAULT 0,
                    duration_sec REAL DEFAULT 0.0,
                    video_width INTEGER DEFAULT 0,
                    video_height INTEGER DEFAULT 0,
                    speed_limit_kmh REAL DEFAULT 60.0,
                    detector_model TEXT DEFAULT '',
                    tracker_method TEXT DEFAULT 'ByteTrack-Style Two-Stage IoU+Kalman',
                    safety_score REAL,
                    score_breakdown_json TEXT,
                    summary_json TEXT,
                    detections_json TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS safety_alerts (
                    alert_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    frame_index INTEGER NOT NULL,
                    track_id INTEGER,
                    object_class TEXT,
                    evidence TEXT NOT NULL,
                    corrective_action TEXT NOT NULL,
                    reasoning TEXT,
                    confidence REAL NOT NULL,
                    snapshot_url TEXT,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES analysis_sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS incident_reports (
                    report_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    alert_id TEXT,
                    violation_category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    frame_index INTEGER NOT NULL,
                    track_id INTEGER,
                    object_class TEXT,
                    confidence REAL NOT NULL,
                    evidence_summary TEXT NOT NULL,
                    corrective_action TEXT NOT NULL,
                    evidence_frame_url TEXT,
                    illustrative_penalty_inr INTEGER NOT NULL,
                    penalty_note TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING_REVIEW',
                    reviewer_notes TEXT DEFAULT '',
                    submission_ref TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES analysis_sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS violation_receipts (
                    session_id TEXT PRIMARY KEY,
                    penalty_preset TEXT NOT NULL DEFAULT 'standard_consumer',
                    receipt_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES analysis_sessions(session_id)
                );
                """
            )

    # --- Session Operations ---

    def create_session(
        self,
        session_id: str,
        filename: str,
        original_video_url: str,
        fps: float,
        total_frames: int,
        duration_sec: float,
        video_width: int,
        video_height: int,
        speed_limit_kmh: float = 60.0,
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analysis_sessions (
                    session_id, filename, original_video_url, status, progress,
                    current_stage, fps, total_frames, processed_frames, duration_sec,
                    video_width, video_height, speed_limit_kmh, created_at
                ) VALUES (?, ?, ?, 'queued', 0.0, 'Uploaded & queued for AI analysis', ?, ?, 0, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    filename,
                    original_video_url,
                    fps,
                    total_frames,
                    duration_sec,
                    video_width,
                    video_height,
                    speed_limit_kmh,
                    now,
                ),
            )
        session = self.get_session(session_id) or {}
        if session:
            self._write_session_snapshot(session_id, session)
        return session

    def update_progress(
        self,
        session_id: str,
        status: str,
        progress: float,
        current_stage: str,
        processed_frames: int = 0,
        detector_model: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            if detector_model is not None:
                conn.execute(
                    """
                    UPDATE analysis_sessions
                    SET status = ?, progress = ?, current_stage = ?, processed_frames = ?, detector_model = ?
                    WHERE session_id = ?
                    """,
                    (status, round(progress, 2), current_stage, processed_frames, detector_model, session_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE analysis_sessions
                    SET status = ?, progress = ?, current_stage = ?, processed_frames = ?
                    WHERE session_id = ?
                    """,
                    (status, round(progress, 2), current_stage, processed_frames, session_id),
                )
        snap = self.get_session(session_id)
        if snap:
            self._write_session_snapshot(session_id, snap)

    def complete_session(
        self,
        session_id: str,
        annotated_video_url: Optional[str],
        detector_model: str,
        processed_frames: int,
        safety_score: float,
        score_breakdown: Dict[str, Any],
        summary: Dict[str, Any],
        detections_payload: Dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE analysis_sessions
                SET status = 'completed',
                    progress = 100.0,
                    current_stage = 'Analysis complete',
                    annotated_video_url = ?,
                    detector_model = ?,
                    processed_frames = ?,
                    safety_score = ?,
                    score_breakdown_json = ?,
                    summary_json = ?,
                    detections_json = ?,
                    completed_at = ?
                WHERE session_id = ?
                """,
                (
                    annotated_video_url,
                    detector_model,
                    processed_frames,
                    safety_score,
                    json.dumps(score_breakdown),
                    json.dumps(summary),
                    json.dumps(detections_payload),
                    now,
                    session_id,
                ),
            )
        snap = self.get_session(session_id)
        if snap:
            self._write_session_snapshot(session_id, snap)

    def fail_session(self, session_id: str, error_message: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE analysis_sessions
                SET status = 'failed', current_stage = 'Analysis failed', error_message = ?
                WHERE session_id = ?
                """,
                (error_message, session_id),
            )
        snap = self.get_session(session_id)
        if snap:
            self._write_session_snapshot(session_id, snap)

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row:
                return self._row_to_session(row)
        return self._read_session_snapshot(session_id)

    def _session_snapshot_path(self, session_id: str) -> Path:
        safe_id = "".join(c for c in session_id if c.isalnum() or c in "-_")
        return self.sessions_dir / f"{safe_id}.json"

    def _write_session_snapshot(self, session_id: str, payload: Dict[str, Any]) -> None:
        try:
            target = self._session_snapshot_path(session_id)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(target)
        except Exception:
            pass

    def _read_session_snapshot(self, session_id: str) -> Optional[Dict[str, Any]]:
        target = self._session_snapshot_path(session_id)
        if not target.exists():
            return None
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return None

    def list_sessions(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_sessions ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_session(r, include_detections=False) for r in rows]

    @staticmethod
    def _row_to_session(row: sqlite3.Row, include_detections: bool = True) -> Dict[str, Any]:
        d = dict(row)
        d["score_breakdown"] = json.loads(d.pop("score_breakdown_json") or "null")
        d["summary"] = json.loads(d.pop("summary_json") or "null")
        det_raw = d.pop("detections_json", None)
        if include_detections:
            d["detections"] = json.loads(det_raw or "null")
        return d

    # --- Alerts Operations ---

    def replace_alerts(self, session_id: str, alerts: List[Dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM safety_alerts WHERE session_id = ?", (session_id,))
            for a in alerts:
                conn.execute(
                    """
                    INSERT INTO safety_alerts (
                        alert_id, session_id, event_type, severity, timestamp_sec,
                        frame_index, track_id, object_class, evidence, corrective_action,
                        reasoning, confidence, snapshot_url, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        a["alert_id"],
                        session_id,
                        a["event_type"],
                        a["severity"],
                        a["timestamp_sec"],
                        a["frame_index"],
                        a.get("track_id"),
                        a.get("object_class"),
                        a["evidence"],
                        a["corrective_action"],
                        a.get("reasoning", ""),
                        a["confidence"],
                        a.get("snapshot_url"),
                        json.dumps(a.get("metadata", {})),
                        now,
                    ),
                )

    def get_alerts(self, session_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM safety_alerts WHERE session_id = ? ORDER BY timestamp_sec ASC",
                (session_id,),
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
                out.append(item)
            return out

    # --- Incident & Violation Reports Operations ---

    def replace_incidents(self, session_id: str, incidents: List[Dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM incident_reports WHERE session_id = ?", (session_id,))
            for inc in incidents:
                conn.execute(
                    """
                    INSERT INTO incident_reports (
                        report_id, session_id, alert_id, violation_category, severity,
                        timestamp_sec, frame_index, track_id, object_class, confidence,
                        evidence_summary, corrective_action, evidence_frame_url,
                        illustrative_penalty_inr, penalty_note, status, reviewer_notes,
                        submission_ref, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        inc["report_id"],
                        session_id,
                        inc.get("alert_id"),
                        inc["violation_category"],
                        inc["severity"],
                        inc["timestamp_sec"],
                        inc["frame_index"],
                        inc.get("track_id"),
                        inc.get("object_class"),
                        inc["confidence"],
                        inc["evidence_summary"],
                        inc["corrective_action"],
                        inc.get("evidence_frame_url"),
                        inc["illustrative_penalty_inr"],
                        inc["penalty_note"],
                        inc.get("status", "PENDING_REVIEW"),
                        inc.get("reviewer_notes", ""),
                        inc.get("submission_ref"),
                        now,
                        now,
                    ),
                )

    def get_incidents(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    "SELECT * FROM incident_reports WHERE session_id = ? ORDER BY timestamp_sec ASC",
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM incident_reports ORDER BY created_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def get_incident(self, report_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM incident_reports WHERE report_id = ?", (report_id,)
            ).fetchone()
            return dict(row) if row else None

    def update_incident(
        self,
        report_id: str,
        status: Optional[str] = None,
        reviewer_notes: Optional[str] = None,
        illustrative_penalty_inr: Optional[int] = None,
        submission_ref: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        current = self.get_incident(report_id)
        if not current:
            return None
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE incident_reports
                SET status = ?,
                    reviewer_notes = ?,
                    illustrative_penalty_inr = ?,
                    submission_ref = ?,
                    updated_at = ?
                WHERE report_id = ?
                """,
                (
                    status if status is not None else current["status"],
                    reviewer_notes if reviewer_notes is not None else current["reviewer_notes"],
                    illustrative_penalty_inr if illustrative_penalty_inr is not None else current["illustrative_penalty_inr"],
                    submission_ref if submission_ref is not None else current["submission_ref"],
                    now,
                    report_id,
                ),
            )
        return self.get_incident(report_id)

    def save_violation_receipt(
        self,
        session_id: str,
        receipt: Dict[str, Any],
        penalty_preset: str = "standard_consumer",
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO violation_receipts (session_id, penalty_preset, receipt_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    penalty_preset = excluded.penalty_preset,
                    receipt_json = excluded.receipt_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, penalty_preset, json.dumps(receipt), now),
            )
        return receipt

    def get_violation_receipt(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT receipt_json, penalty_preset FROM violation_receipts WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if not row:
                return None
            data = json.loads(row["receipt_json"])
            data.setdefault("penalty_preset", row["penalty_preset"])
            return data

    def clear_sessions(self, keep_session_id: Optional[str] = None) -> int:
        """Delete previous sessions, alerts, and incidents (optionally keeping one active session)."""
        with self._connect() as conn:
            if keep_session_id:
                conn.execute("DELETE FROM violation_receipts WHERE session_id != ?", (keep_session_id,))
                conn.execute("DELETE FROM incident_reports WHERE session_id != ?", (keep_session_id,))
                conn.execute("DELETE FROM safety_alerts WHERE session_id != ?", (keep_session_id,))
                cur = conn.execute("DELETE FROM analysis_sessions WHERE session_id != ?", (keep_session_id,))
            else:
                conn.execute("DELETE FROM violation_receipts")
                conn.execute("DELETE FROM incident_reports")
                conn.execute("DELETE FROM safety_alerts")
                cur = conn.execute("DELETE FROM analysis_sessions")
        for snap in list(self.sessions_dir.glob("*.json")):
            if keep_session_id and snap.stem == keep_session_id:
                continue
            snap.unlink(missing_ok=True)
        return cur.rowcount
