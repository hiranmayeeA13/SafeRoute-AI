"""ByteTrack-style multi-object tracker with OpenCV KalmanFilter state estimation."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.object_detection import Detection


def _create_kalman_filter(cx: float, cy: float, dt: float) -> cv2.KalmanFilter:
    """Create a 4-state [cx, cy, vx, vy] constant-velocity OpenCV Kalman filter."""
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array(
        [
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )
    kf.measurementMatrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ],
        dtype=np.float32,
    )
    kf.processNoiseCov = np.diag([4.0, 4.0, 48.0, 48.0]).astype(np.float32)
    kf.measurementNoiseCov = np.diag([6.0, 6.0]).astype(np.float32)
    kf.errorCovPost = np.eye(4, dtype=np.float32) * 50.0
    kf.statePost = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
    return kf


@dataclass
class TrackState:
    """Temporal state and Kalman-filtered trajectory for one tracked road participant."""
    track_id: int
    class_name: str
    category: str
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    confidence: float
    first_frame: int
    last_frame: int
    kalman: Optional[cv2.KalmanFilter] = None
    frames_since_seen: int = 0
    hits: int = 1
    stationary_frames: int = 0
    is_stationary: bool = True
    motion_state: str = "stationary"
    # History entries: (frame_idx, t_sec, cx, cy, w, h)
    history: List[Tuple[int, float, float, float, float, float]] = field(default_factory=list)
    vx_px_s: float = 0.0
    vy_px_s: float = 0.0
    speed_px_s: float = 0.0
    speed_rel_proxy_kmh: float = 0.0
    accel_px_s2: float = 0.0
    heading_deg: float = 0.0
    speed_history: List[float] = field(default_factory=list)
    lateral_vel_history: List[float] = field(default_factory=list)
    heading_history: List[float] = field(default_factory=list)
    lane_history: List[int] = field(default_factory=list)
    active_flags: List[str] = field(default_factory=list)
    # Multi-frame persistence streaks to avoid 1-frame noise
    tailgate_streak: int = 0
    wrong_way_streak: int = 0
    collision_streak: int = 0
    ml_anomaly_score: float = 0.0

    def predict_centroid(self, dt: float) -> Tuple[float, float]:
        if self.kalman is not None:
            self.kalman.transitionMatrix[0, 2] = dt
            self.kalman.transitionMatrix[1, 3] = dt
            pred = self.kalman.predict()
            return (float(pred[0, 0]), float(pred[1, 0]))
        return (
            self.centroid[0] + self.vx_px_s * dt * 0.7,
            self.centroid[1] + self.vy_px_s * dt * 0.7,
        )

    def predict_future_pos(self, lookahead_sec: float = 0.8) -> Tuple[float, float]:
        return (
            self.centroid[0] + self.vx_px_s * lookahead_sec,
            self.centroid[1] + self.vy_px_s * lookahead_sec,
        )


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
    area_b = float(max(1, (bx2 - bx1) * (by2 - by1)))
    return inter / (area_a + area_b - inter)


class MultiObjectTracker:
    """Two-stage ByteTrack-inspired tracker with Bayesian KalmanFilter state smoothing."""

    def __init__(self, fps: float = 24.0, frame_width: int = 720, frame_height: int = 480):
        self.fps = max(1.0, fps)
        self.frame_width = max(1, frame_width)
        self.frame_height = max(1, frame_height)
        self.tracks: Dict[int, TrackState] = {}
        self.next_track_id = 1
        self.high_conf_thresh = 0.42
        self.max_missed_frames = 12

    def update(
        self,
        detections: List[Detection],
        frame_idx: int,
        timestamp_sec: float,
    ) -> List[TrackState]:
        trackable = [d for d in detections if d.category in {"vehicle", "vru"}]
        high_dets = [d for d in trackable if d.confidence >= self.high_conf_thresh]
        low_dets = [d for d in trackable if d.confidence < self.high_conf_thresh]

        active_ids = [
            tid for tid, t in self.tracks.items()
            if t.frames_since_seen <= self.max_missed_frames
        ]

        # Advance Kalman predictions once per step
        predicted_positions: Dict[int, Tuple[float, float]] = {}
        for tid in active_ids:
            tr = self.tracks[tid]
            dt = max(1.0 / self.fps, timestamp_sec - tr.history[-1][1]) if tr.history else (1.0 / self.fps)
            predicted_positions[tid] = tr.predict_centroid(dt)

        matched_track_ids = set()
        used_high = set()
        self._associate(active_ids, high_dets, predicted_positions, matched_track_ids, used_high, frame_idx, timestamp_sec)

        remaining_ids = [tid for tid in active_ids if tid not in matched_track_ids]
        used_low = set()
        self._associate(remaining_ids, low_dets, predicted_positions, matched_track_ids, used_low, frame_idx, timestamp_sec, min_iou=0.08)

        for tid in active_ids:
            if tid not in matched_track_ids:
                self.tracks[tid].frames_since_seen += 1

        for idx, det in enumerate(high_dets):
            if idx not in used_high:
                self._spawn_track(det, frame_idx, timestamp_sec)

        return [t for t in self.tracks.values() if t.frames_since_seen == 0 and t.hits >= 2]

    def _associate(
        self,
        track_ids: List[int],
        detections: List[Detection],
        predicted_positions: Dict[int, Tuple[float, float]],
        matched_tracks: set,
        used_dets: set,
        frame_idx: int,
        timestamp_sec: float,
        min_iou: float = 0.12,
    ) -> None:
        if not track_ids or not detections:
            return

        pairs: List[Tuple[float, int, int]] = []
        diag = math.hypot(self.frame_width, self.frame_height)

        for tid in track_ids:
            track = self.tracks[tid]
            px, py = predicted_positions.get(tid, track.centroid)
            for didx, det in enumerate(detections):
                if didx in used_dets:
                    continue
                if track.category != det.category and {track.category, det.category} == {"vru", "vehicle"}:
                    continue
                x1, y1, x2, y2 = det.bbox
                dcx, dcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                iou_val = _iou(track.bbox, det.bbox)
                dist_norm = math.hypot(px - dcx, py - dcy) / max(1.0, diag)
                if iou_val >= min_iou or dist_norm < 0.085:
                    score = iou_val * 2.2 + max(0.0, 1.0 - dist_norm * 11.0)
                    pairs.append((score, tid, didx))

        pairs.sort(key=lambda item: item[0], reverse=True)
        for _, tid, didx in pairs:
            if tid in matched_tracks or didx in used_dets:
                continue
            matched_tracks.add(tid)
            used_dets.add(didx)
            self._update_track_kinematics(self.tracks[tid], detections[didx], frame_idx, timestamp_sec)

    def _spawn_track(self, det: Detection, frame_idx: int, timestamp_sec: float) -> TrackState:
        tid = self.next_track_id
        self.next_track_id += 1
        x1, y1, x2, y2 = det.bbox
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        w, h = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        kf = _create_kalman_filter(cx, cy, 1.0 / self.fps)

        track = TrackState(
            track_id=tid,
            class_name=det.class_name,
            category=det.category,
            bbox=det.bbox,
            centroid=(cx, cy),
            confidence=det.confidence,
            first_frame=frame_idx,
            last_frame=frame_idx,
            kalman=kf,
            history=[(frame_idx, timestamp_sec, cx, cy, w, h)],
            lane_history=[self._estimate_lane(cx)],
        )
        self.tracks[tid] = track
        return track

    def _update_track_kinematics(
        self,
        track: TrackState,
        det: Detection,
        frame_idx: int,
        timestamp_sec: float,
    ) -> None:
        x1, y1, x2, y2 = det.bbox
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        w, h = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))

        prev_t = track.history[-1][1]
        dt = max(1.0 / self.fps, timestamp_sec - prev_t)

        # Kalman measurement update
        if track.kalman is not None:
            meas = np.array([[np.float32(cx)], [np.float32(cy)]])
            est = track.kalman.correct(meas)
            filt_cx = float(est[0, 0])
            filt_cy = float(est[1, 0])
            vx = float(est[2, 0])
            vy = float(est[3, 0])
        else:
            filt_cx, filt_cy = cx, cy
            ref = track.history[-3] if len(track.history) >= 3 else track.history[0]
            dt_s = max(1.0 / self.fps, timestamp_sec - ref[1])
            vx = (cx - ref[2]) / dt_s
            vy = (cy - ref[3]) / dt_s

        speed_px = math.hypot(vx, vy)
        body_scale = max(26.0, (w + h) * 0.5)

        # Distinguish genuine motion from bounding-box jitter over a multi-frame window
        win_idx = max(0, len(track.history) - 8)
        ref_win = track.history[win_idx]
        dt_win = max(1.0 / self.fps, timestamp_sec - ref_win[1])
        net_disp = math.hypot(filt_cx - ref_win[2], filt_cy - ref_win[3])
        scale_disp = abs(w - ref_win[4]) + abs(h - ref_win[5])
        net_speed_px = net_disp / dt_win
        min_net_disp = max(4.0, body_scale * 0.06, self.frame_width * 0.005)
        min_net_speed = max(8.0, self.frame_width * 0.010)

        is_stationary = (
            len(track.history) < 3
            or (net_disp < min_net_disp and net_speed_px < min_net_speed and scale_disp < 6.0)
        )

        if is_stationary:
            vx = 0.0
            vy = 0.0
            speed_px = 0.0
            proxy_kmh = 0.0
            track.is_stationary = True
            track.motion_state = "stationary"
            track.stationary_frames += 1
        else:
            rel_lengths_per_sec = speed_px / body_scale
            proxy_kmh = rel_lengths_per_sec * 4.2 * 3.6
            if track.speed_history:
                proxy_kmh = 0.50 * proxy_kmh + 0.50 * track.speed_history[-1]
            proxy_kmh = float(min(180.0, max(0.0, proxy_kmh)))
            track.is_stationary = False
            track.motion_state = "moving"
            track.stationary_frames = 0

        prev_speed = track.speed_px_s
        accel = (speed_px - prev_speed) / dt if len(track.history) >= 2 else 0.0
        heading = math.degrees(math.atan2(vy, vx)) if speed_px > 6.0 else track.heading_deg

        track.bbox = det.bbox
        track.centroid = (filt_cx, filt_cy)
        track.confidence = round(0.5 * track.confidence + 0.5 * det.confidence, 3)
        track.last_frame = frame_idx
        track.frames_since_seen = 0
        track.hits += 1
        track.vx_px_s = vx
        track.vy_px_s = vy
        track.speed_px_s = speed_px
        track.speed_rel_proxy_kmh = round(proxy_kmh, 1)
        track.accel_px_s2 = accel
        track.heading_deg = heading

        track.history.append((frame_idx, timestamp_sec, filt_cx, filt_cy, w, h))
        if len(track.history) > 60:
            track.history.pop(0)

        track.speed_history.append(proxy_kmh)
        track.lateral_vel_history.append(abs(vx))
        track.heading_history.append(heading)
        track.lane_history.append(self._estimate_lane(filt_cx))
        for buf in (track.speed_history, track.lateral_vel_history, track.heading_history, track.lane_history):
            if len(buf) > 40:
                buf.pop(0)

    def _estimate_lane(self, cx: float) -> int:
        norm_x = cx / max(1.0, float(self.frame_width))
        if norm_x < 0.36:
            return 1
        if norm_x < 0.64:
            return 2
        return 3
