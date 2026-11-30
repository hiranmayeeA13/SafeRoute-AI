"""Asynchronous AI video processing pipeline with OpenCV frame extraction and overlays."""
from __future__ import annotations

import gc
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.collision_risk import CollisionRiskAnalyzer
from backend.corrective_interventions import build_session_reasoning_summary, extract_automotive_telemetry_context
from backend.object_detection import Detection, RoadObjectDetector
from backend.object_tracking import MultiObjectTracker, TrackState
from backend.rash_driving_detection import BehaviorSignal, RashDrivingDetector
from backend.safety_alerts import SafetyAlertAggregator
from backend.safety_scoring import compute_safety_score


def _draw_annotations(
    frame: np.ndarray,
    active_tracks: List[TrackState],
    road_anomalies: List[Detection],
    frame_idx: int,
    timestamp_sec: float,
    alert_count: int,
    rain_info: Optional[Dict[str, Any]] = None,
    infer_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    iw, ih = infer_size if infer_size else (w, h)
    sx = w / max(1, iw)
    sy = h / max(1, ih)
    ui_scale = max(1.0, w / 640.0)
    f_sm = round(0.45 * ui_scale, 2)
    f_hud = round(0.48 * ui_scale, 2)
    thick = max(1, int(round(ui_scale)))

    # 0. Windshield raindrop markers & condition badge
    if rain_info:
        for rx1, ry1, rx2, ry2 in rain_info.get("droplet_boxes", []):
            cv2.rectangle(
                annotated,
                (int(rx1 * sx), int(ry1 * sy)),
                (int(rx2 * sx), int(ry2 * sy)),
                (235, 221, 150),
                thick,
            )
        wx = rain_info.get("condition", "Clear")
        if wx != "Clear":
            by_top = int(42 * ui_scale)
            cv2.rectangle(annotated, (10, by_top), (int(220 * ui_scale), by_top + int(24 * ui_scale)), (14, 17, 20), -1)
            cv2.putText(
                annotated,
                f"WINDSHIELD: {wx.upper()}",
                (16, by_top + int(17 * ui_scale)),
                cv2.FONT_HERSHEY_SIMPLEX,
                f_sm,
                (235, 221, 150),
                thick,
                cv2.LINE_AA,
            )

    # 1. Road surface hazard boxes (high confidence only)
    for anom in road_anomalies:
        if anom.confidence < 0.65:
            continue
        ax1, ay1, ax2, ay2 = anom.bbox
        ax1, ay1, ax2, ay2 = int(ax1 * sx), int(ay1 * sy), int(ax2 * sx), int(ay2 * sy)
        cv2.rectangle(annotated, (ax1, ay1), (ax2, ay2), (0, 140, 255), thick + 1)
        cv2.putText(
            annotated,
            f"ROAD HAZARD ({anom.confidence:.2f})",
            (ax1, max(int(18 * ui_scale), ay1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            f_sm,
            (0, 165, 255),
            thick,
            cv2.LINE_AA,
        )

    # 2. Tracked road users & trajectories
    placed_labels: List[Tuple[int, int, int, int]] = []
    for track in active_tracks:
        bx1, by1, bx2, by2 = track.bbox
        x1, y1, x2, y2 = int(bx1 * sx), int(by1 * sy), int(bx2 * sx), int(by2 * sy)
        is_flagged = len(track.active_flags) > 0
        if is_flagged:
            color = (60, 60, 240)  # Red BGR
        elif track.category == "vru":
            color = (0, 195, 255)  # Amber BGR
        else:
            color = (147, 181, 127)  # Muted green BGR

        # Trajectory trail (only for flagged or actively moving road users)
        if (is_flagged or (not track.is_stationary and track.speed_rel_proxy_kmh > 12.0)) and len(track.history) >= 3:
            pts = np.array([(int(pt[2] * sx), int(pt[3] * sy)) for pt in track.history[-8:]], dtype=np.int32)
            cv2.polylines(annotated, [pts], False, color, thick, cv2.LINE_AA)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thick if not is_flagged else thick + 1)
        est_kmh = int(round(track.speed_rel_proxy_kmh / 5.0) * 5)
        state_lbl = "Stationary" if track.is_stationary else f"Est. ~{est_kmh} km/h"
        label = f"#{track.track_id} {track.class_name} | {state_lbl}"
        (tw, th_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, f_sm, thick)
        lbl_w = tw + int(8 * ui_scale)
        lbl_h = th_txt + int(8 * ui_scale)
        lbl_x = max(0, min(w - lbl_w, x1))
        lbl_y = max(int(36 * ui_scale), y1 - lbl_h)
        for _ in range(6):
            overlaps = any(
                not (lbl_x + lbl_w <= px or lbl_x >= px + pw or lbl_y + lbl_h <= py or lbl_y >= py + ph)
                for px, py, pw, ph in placed_labels
            )
            if not overlaps:
                break
            lbl_y = lbl_y - (lbl_h + 3) if lbl_y - (lbl_h + 3) >= int(36 * ui_scale) else lbl_y + lbl_h + 3
        placed_labels.append((lbl_x, lbl_y, lbl_w, lbl_h))
        cv2.rectangle(annotated, (lbl_x, lbl_y), (lbl_x + lbl_w, lbl_y + lbl_h), color, -1)
        cv2.putText(annotated, label, (lbl_x + 4, lbl_y + lbl_h - 4), cv2.FONT_HERSHEY_SIMPLEX, f_sm, (15, 18, 22), thick, cv2.LINE_AA)

        if is_flagged:
            flag_txt = " | ".join(dict.fromkeys(track.active_flags))
            cv2.putText(
                annotated,
                flag_txt[:42],
                (x1, min(h - 8, y2 + int(16 * ui_scale))),
                cv2.FONT_HERSHEY_SIMPLEX,
                f_sm,
                (80, 80, 255),
                thick,
                cv2.LINE_AA,
            )

    # 3. Top telemetry HUD strip
    hud_h = int(34 * ui_scale)
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (14, 17, 20), -1)
    cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, annotated)
    hud = (
        f"SiFRA | SafeRoute AI  |  t={timestamp_sec:05.2f}s (F{frame_idx})  |  "
        f"Tracked: {len(active_tracks)}  |  Alerts: {alert_count}"
    )
    cv2.putText(annotated, hud, (10, int(22 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, f_hud, (236, 239, 242), thick, cv2.LINE_AA)
    return annotated


def process_traffic_video(
    video_path: Path,
    session_id: str,
    models_dir: Path,
    outputs_dir: Path,
    speed_limit_kmh: float = 65.0,
    sensitivity: float = 1.0,
    max_frames: int = 160,
    progress_cb: Optional[Callable[[float, str, int, Optional[str]], None]] = None,
    detector: Optional[RoadObjectDetector] = None,
) -> Dict[str, Any]:
    """Run full CV detection, multi-object tracking, behavior & collision analysis on a video."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir = outputs_dir / "snapshots" / session_id
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    if detector is None:
        if progress_cb:
            progress_cb(3.0, "Loading pretrained AI object detector", 0, None)
        detector = RoadObjectDetector(models_dir=models_dir, conf_threshold=0.35)
    if progress_cb:
        progress_cb(8.0, f"Loaded {detector.backend_name}", 0, detector.backend_name)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 0.1 or fps > 240.0:
        fps = 24.0
    raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 720)
    raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    # Downscale decoded frames immediately before inference (keeps 4K uploads safely under 512MB RAM on Render)
    is_render = bool(os.getenv("RENDER"))
    max_w = 480 if is_render else 960
    target_w = min(max_w, max(320, raw_w))
    scale = target_w / max(1, raw_w)
    target_h = int(round(raw_h * scale))
    if target_h % 2 == 1:
        target_h += 1

    # Frame stride: distribute max_frames evenly across the full video so duration is never truncated
    est_frames = raw_total if raw_total > 0 else max_frames
    stride = 1 if est_frames <= max_frames else max(1, math.ceil(est_frames / max_frames))
    effective_fps = fps / stride
    # On Render, skip half the intermediate frames via cap.grab() while keeping writer_fps = fps / writer_stride for exact 1:1 duration
    writer_stride = max(2, math.ceil(stride / 2)) if is_render else max(1, int(round(fps / 24.0)))
    writer_fps = fps / writer_stride

    tracker = MultiObjectTracker(fps=effective_fps, frame_width=target_w, frame_height=target_h)
    rash_detector = RashDrivingDetector(speed_limit_proxy_kmh=speed_limit_kmh, sensitivity=sensitivity)
    collision_analyzer = CollisionRiskAnalyzer(sensitivity=sensitivity)
    alert_aggregator = SafetyAlertAggregator(cooldown_sec=5.0)

    # Output resolution: 512px on Render (512MB RAM tier), 720p HD locally
    if is_render:
        out_w = min(512, max(target_w, raw_w))
        out_h = int(round(raw_h * (out_w / max(1, raw_w))))
    else:
        out_w = min(1280, max(target_w, raw_w))
        out_h = int(round(raw_h * (out_w / max(1, raw_w))))
    if out_h % 2 == 1:
        out_h += 1

    annotated_name = f"{session_id}_annotated.mp4"
    annotated_path = outputs_dir / annotated_name
    writer = None
    for fourcc_code in ("mp4v", "avc1"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
        cand = cv2.VideoWriter(str(annotated_path), fourcc, writer_fps, (out_w, out_h))
        if cand.isOpened():
            writer = cand
            break
        cand.release()

    frame_overlays: List[Dict[str, Any]] = []
    class_counts: Dict[str, int] = {}
    unique_tracks_by_class: Dict[int, str] = {}
    peak_track_frames: Dict[int, Tuple[float, int, float, bytes]] = {}
    rain_streak = 0
    rain_counts: List[int] = []
    last_active_tracks: List[TrackState] = []
    last_road_anomalies: List[Detection] = []
    last_rain_info: Dict[str, Any] = {"raindrop_count": 0, "condition": "Clear", "confidence": 0.0}
    raw_frame_idx = 0
    processed_count = 0

    try:
        while cap.isOpened():
            is_ai_frame = (raw_frame_idx % stride == 0) and (processed_count < max_frames)
            is_out_frame = (writer is not None and (raw_frame_idx % writer_stride == 0))

            if not is_ai_frame and not is_out_frame:
                if not cap.grab():
                    break
                raw_frame_idx += 1
                continue

            ret, frame = cap.read()
            if not ret:
                break

            timestamp_sec = raw_frame_idx / fps

            if not is_ai_frame:
                # Smooth intermediate output frame using latest confirmed tracks (zero extra YOLO cost)
                out_base = frame if (raw_w == out_w and raw_h == out_h) else cv2.resize(frame, (out_w, out_h))
                del frame
                inter_frame = _draw_annotations(
                    out_base,
                    last_active_tracks,
                    last_road_anomalies,
                    raw_frame_idx,
                    timestamp_sec,
                    len(alert_aggregator.alerts),
                    rain_info=last_rain_info,
                    infer_size=(target_w, target_h),
                )
                writer.write(inter_frame)
                del out_base, inter_frame
                raw_frame_idx += 1
                continue

            resized = cv2.resize(frame, (target_w, target_h)) if (raw_w != target_w or raw_h != target_h) else frame
            out_base = (
                frame if (raw_w == out_w and raw_h == out_h)
                else (resized if (target_w == out_w and target_h == out_h) else cv2.resize(frame, (out_w, out_h)))
            )
            if out_base is not frame and resized is not frame:
                del frame

            detections = detector.detect(resized)
            for d in detections:
                class_counts[d.class_name] = class_counts.get(d.class_name, 0) + 1

            active_tracks = tracker.update(detections, frame_idx=raw_frame_idx, timestamp_sec=timestamp_sec)
            for tr in active_tracks:
                unique_tracks_by_class[tr.track_id] = tr.class_name

            behavior_signals = rash_detector.analyze_frame_tracks(
                active_tracks, raw_frame_idx, timestamp_sec, target_w, target_h
            )
            collision_signals = collision_analyzer.analyze(
                active_tracks, detections, raw_frame_idx, timestamp_sec, target_w, target_h
            )
            rain_info = detector.detect_windshield_raindrops(resized, existing=detections)
            rain_counts.append(rain_info["raindrop_count"])
            rain_signals: List[BehaviorSignal] = []
            if rain_info["condition"] != "Clear":
                rain_streak += 1
                if rain_streak >= 5:
                    rain_signals.append(
                        BehaviorSignal(
                            event_type="Windshield Rain / Reduced Visibility",
                            severity="High" if rain_info["condition"] == "Heavy Rain" else "Medium",
                            track_id=0,
                            object_class="windshield_rain",
                            timestamp_sec=timestamp_sec,
                            frame_index=raw_frame_idx,
                            confidence=rain_info["confidence"],
                            evidence=(
                                f"Detected {rain_info['raindrop_count']} localized raindrop(s) on windshield ROI "
                                f"({rain_info['condition']}, sustained {rain_streak} frames)."
                            ),
                            metrics=rain_info,
                        )
                    )
            else:
                rain_streak = max(0, rain_streak - 1)

            all_signals: List[BehaviorSignal] = behavior_signals + collision_signals + rain_signals

            road_anomalies = [d for d in detections if d.category == "road_anomaly"]
            last_active_tracks = active_tracks
            last_road_anomalies = road_anomalies
            last_rain_info = rain_info
            annotated_frame = _draw_annotations(
                out_base,
                active_tracks,
                road_anomalies,
                raw_frame_idx,
                timestamp_sec,
                len(alert_aggregator.alerts),
                rain_info=rain_info,
                infer_size=(target_w, target_h),
            )

            # Save evidence snapshots only for newly accepted (non-cooldown) alerts
            prev_alert_len = len(alert_aggregator.alerts)
            accepted = alert_aggregator.ingest_signals(all_signals)
            for offset, sig in enumerate(accepted):
                snap_name = f"evidence_f{raw_frame_idx}_t{sig.track_id}_{offset}.jpg"
                snap_path = snapshots_dir / snap_name
                cv2.imwrite(str(snap_path), annotated_frame)
                alert_aggregator.attach_snapshot(
                    prev_alert_len + offset,
                    f"/media/outputs/snapshots/{session_id}/{snap_name}",
                )

            if writer is not None and is_out_frame:
                writer.write(annotated_frame)

            # Cache compressed JPEG peak-excursion frame per vehicle track (avoids keeping raw arrays in RAM)
            for tr in active_tracks:
                if tr.category == "vehicle" and len(tr.history) >= 6:
                    kin_intensity = tr.speed_rel_proxy_kmh + (abs(tr.vx_px_s) / max(1.0, float(target_w))) * 280.0
                    prev_peak = peak_track_frames.get(tr.track_id)
                    if prev_peak is None or kin_intensity > prev_peak[0]:
                        ok_enc, jpg_buf = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                        if ok_enc:
                            peak_track_frames[tr.track_id] = (kin_intensity, raw_frame_idx, timestamp_sec, jpg_buf.tobytes())

            del resized, out_base, annotated_frame
            if processed_count % (10 if is_render else 25) == 0:
                gc.collect()

            # Store normalized detection overlays per sampled frame for real-time Canvas sync in the UI
            frame_overlays.append(
                {
                    "frame_index": raw_frame_idx,
                    "timestamp_sec": round(timestamp_sec, 3),
                    "tracks": [
                        {
                            "track_id": t.track_id,
                            "class_name": t.class_name,
                            "category": t.category,
                            "confidence": t.confidence,
                            "bbox_norm": [
                                round(t.bbox[0] / target_w, 4),
                                round(t.bbox[1] / target_h, 4),
                                round(t.bbox[2] / target_w, 4),
                                round(t.bbox[3] / target_h, 4),
                            ],
                            "speed_rel_proxy_kmh": t.speed_rel_proxy_kmh,
                            "is_stationary": t.is_stationary,
                            "motion_state": t.motion_state,
                            "flags": list(dict.fromkeys(t.active_flags)),
                            "trail_norm": [
                                [round(pt[2] / target_w, 4), round(pt[3] / target_h, 4)]
                                for pt in t.history[-12:]
                            ],
                        }
                        for t in active_tracks
                    ],
                    "road_hazards": [
                        {
                            "class_name": a.class_name,
                            "confidence": a.confidence,
                            "bbox_norm": [
                                round(a.bbox[0] / target_w, 4),
                                round(a.bbox[1] / target_h, 4),
                                round(a.bbox[2] / target_w, 4),
                                round(a.bbox[3] / target_h, 4),
                            ],
                        }
                        for a in road_anomalies
                    ],
                    "raindrops_norm": [
                        [
                            round(rx1 / target_w, 4),
                            round(ry1 / target_h, 4),
                            round(rx2 / target_w, 4),
                            round(ry2 / target_h, 4),
                        ]
                        for (rx1, ry1, rx2, ry2) in rain_info.get("droplet_boxes", [])
                    ],
                    "windshield_condition": rain_info.get("condition", "Clear"),
                }
            )

            processed_count += 1
            raw_frame_idx += 1

            if progress_cb and processed_count % 5 == 0:
                total_expected = max(1, math.ceil(est_frames / stride))
                pct = min(92.0, 10.0 + (processed_count / total_expected) * 82.0)
                progress_cb(
                    pct,
                    f"Scanning frame {raw_frame_idx} ({len(active_tracks)} tracked, {len(alert_aggregator.alerts)} alerts)",
                    processed_count,
                    detector.backend_name,
                )
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    # Run unsupervised IsolationForest anomaly model across all observed vehicle trajectories
    anomaly_scores = rash_detector.score_corridor_anomalies(list(tracker.tracks.values()), frame_width=target_w)
    existing_alert_tracks = {a.get("track_id") for a in alert_aggregator.alerts if a.get("track_id")}
    ml_signals: List[BehaviorSignal] = []
    for tid, ml_score in sorted(anomaly_scores.items(), key=lambda kv: kv[1], reverse=True):
        tr = tracker.tracks.get(tid)
        if not tr or len(tr.history) < 10 or tid in existing_alert_tracks or ml_score < 0.48:
            continue
        peak_spd = float(max(tr.speed_history)) if tr.speed_history else 0.0
        spd_std = float(np.std(tr.speed_history)) if len(tr.speed_history) > 1 else 0.0
        avg_lat_norm = (float(np.mean(tr.lateral_vel_history)) / max(1.0, float(target_w))) if tr.lateral_vel_history else 0.0
        # Require both ML statistical outlier score AND real elevated kinematic variability (avoids flagging calm cars)
        if (avg_lat_norm >= 0.036 and spd_std >= 7.5) or (peak_spd >= speed_limit_kmh * 0.95 and spd_std >= 11.0):
            peak_info = peak_track_frames.get(tid)
            ev_frame = peak_info[1] if peak_info else tr.last_frame
            ev_ts = peak_info[2] if peak_info else tr.history[-1][1]
            ml_signals.append(
                BehaviorSignal(
                    event_type="Erratic Vehicle Movement",
                    severity="High" if ml_score >= 0.60 else "Medium",
                    track_id=tid,
                    object_class=tr.class_name,
                    timestamp_sec=ev_ts,
                    frame_index=ev_frame,
                    confidence=round(min(0.92, 0.58 + ml_score * 0.35), 2),
                    evidence=(
                        f"Scikit-Learn IsolationForest flagged Track #{tid} ({tr.class_name}) as a corridor trajectory "
                        f"anomaly (score {ml_score:.3f}, lateral flow {avg_lat_norm:.3f} width/s, speed σ {spd_std:.1f} km/h proxy)."
                    ),
                    metrics={
                        "ml_anomaly_score": ml_score,
                        "avg_lat_norm": round(avg_lat_norm, 4),
                        "speed_std_proxy_kmh": round(spd_std, 1),
                        "peak_speed_rel_proxy_kmh": round(peak_spd, 1),
                    },
                )
            )
            if len(ml_signals) >= 2:
                break

    if ml_signals:
        prev_ml_len = len(alert_aggregator.alerts)
        accepted_ml = alert_aggregator.ingest_signals(ml_signals)
        for offset, sig in enumerate(accepted_ml):
            peak_info = peak_track_frames.get(sig.track_id)
            if peak_info is not None:
                snap_name = f"evidence_ml_f{sig.frame_index}_t{sig.track_id}_{offset}.jpg"
                (snapshots_dir / snap_name).write_bytes(peak_info[3])
                alert_aggregator.attach_snapshot(
                    prev_ml_len + offset,
                    f"/media/outputs/snapshots/{session_id}/{snap_name}",
                )

    peak_track_frames.clear()
    gc.collect()

    alerts = alert_aggregator.get_prioritized_alerts()
    duration_analyzed = round((raw_frame_idx / fps), 2) if raw_frame_idx > 0 else 0.0

    for alert in alerts:
        tid = alert.get("track_id")
        if tid and tid in anomaly_scores:
            alert.setdefault("metadata", {})["ml_anomaly_score"] = anomaly_scores[tid]

    score_data = compute_safety_score(
        alerts=alerts,
        total_tracked_objects=len(unique_tracks_by_class),
        duration_sec=duration_analyzed,
    )

    reasoning_summary = build_session_reasoning_summary(
        session_meta={
            "processed_frames": processed_count,
            "duration_sec": duration_analyzed,
            "detector_model": detector.backend_name,
        },
        alerts=alerts,
        safety_score=score_data["overall_score"],
        unique_tracks_count=len(unique_tracks_by_class),
    )

    tracked_summary = [
        {
            "track_id": t.track_id,
            "class_name": t.class_name,
            "category": t.category,
            "frames_observed": len(t.history),
            "peak_speed_rel_proxy_kmh": round(max(t.speed_history), 1) if t.speed_history else 0.0,
            "avg_speed_rel_proxy_kmh": round(sum(t.speed_history) / len(t.speed_history), 1) if t.speed_history else 0.0,
            "motion_state": t.motion_state,
            "is_stationary": t.is_stationary,
            "ml_anomaly_score": t.ml_anomaly_score,
            "speed_is_calibrated": False,
        }
        for t in sorted(tracker.tracks.values(), key=lambda x: x.track_id)
    ]

    automotive_telemetry = extract_automotive_telemetry_context(alerts)
    summary = {
        "situation_summary": reasoning_summary,
        "automotive_telemetry": automotive_telemetry,
        "detector_model": detector.backend_name,
        "tracker_method": "ByteTrack-Style Two-Stage IoU + OpenCV KalmanFilter",
        "ai_stack": [
            f"1. Deep Learning CNN Object Detection: {detector.backend_name}",
            "2. Bayesian State Estimation: 4-State OpenCV KalmanFilter + Two-Stage Tracker",
            "3. Unsupervised ML Anomaly Model: Scikit-Learn IsolationForest on multi-frame trajectories",
            "4. Grounded NLG Safety Reasoning & Corrective Interventions",
        ],
        "speed_measurement_note": (
            "Vehicle speeds are uncalibrated relative pixel-displacement proxies (assuming ~4.2m average vehicle length), "
            "not calibrated real-world radar/homography measurements."
        ),
        "processed_frames": processed_count,
        "duration_analyzed_sec": duration_analyzed,
        "unique_tracked_objects": len(unique_tracks_by_class),
        "detection_counts_by_class": class_counts,
        "windshield_condition": (
            "Heavy Rain" if (rain_counts and max(rain_counts) >= 10 and sum(1 for c in rain_counts if c >= 4) >= 4)
            else ("Light Rain" if sum(1 for c in rain_counts if c >= 4) >= 4 else "Clear")
        ),
        "tracked_objects": tracked_summary,
    }

    detections_payload = {
        "video_width": target_w,
        "video_height": target_h,
        "frame_overlays": frame_overlays,
    }

    return {
        "detector_model": detector.backend_name,
        "processed_frames": processed_count,
        "annotated_video_url": f"/media/outputs/{annotated_name}" if annotated_path.exists() else None,
        "alerts": alerts,
        "score_data": score_data,
        "summary": summary,
        "detections_payload": detections_payload,
    }
