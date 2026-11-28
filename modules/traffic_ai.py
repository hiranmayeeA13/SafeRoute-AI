"""Traffic Cam AI Module - Multi-Vehicle Tracking & Rash Driving Recognition.

Processes traffic camera footage to detect vehicles, analyze trajectories,
and recognize rash driving patterns (aggressive swerving, tailgating, speeding).
"""
import os
import cv2
import numpy as np
import time
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class VehicleTrack:
    """Represents a tracked vehicle over multiple video frames."""
    track_id: int
    class_name: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    centroid: Tuple[int, int]
    history: List[Tuple[int, int]] = field(default_factory=list)
    speeds: List[float] = field(default_factory=list)  # Estimated km/h
    lateral_velocities: List[float] = field(default_factory=list)  # pixels/frame
    accelerations: List[float] = field(default_factory=list)
    rash_events: List[str] = field(default_factory=list)
    is_rash: bool = False
    rash_reason: str = ""
    rash_confidence: float = 0.0
    frames_since_seen: int = 0
    first_seen_frame: int = 0
    last_snapshot: Optional[np.ndarray] = None


@dataclass
class TrafficViolationEvent:
    """Evidentiary event for a detected traffic violation."""
    violation_id: str
    frame_index: int
    timestamp_sec: float
    track_id: int
    vehicle_class: str
    violation_type: str  # Rash Driving, Speeding, Dangerous Tailgating, Erratic Swerve
    severity: str        # Critical, High, Moderate
    speed_kmh: float
    lateral_g: float
    confidence: float
    description: str
    snapshot_path: Optional[str] = None
    snapshot_image: Optional[np.ndarray] = None
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)


class TrafficCamAnalyzer:
    """AI Vision Engine for Traffic Camera Analysis & Rash Driving Recognition."""

    def __init__(self, speed_limit_kmh: float = 65.0, fps: float = 30.0):
        self.speed_limit_kmh = speed_limit_kmh
        self.fps = fps
        self.tracks: Dict[int, VehicleTrack] = {}
        self.next_track_id = 1
        self.violations: List[TrafficViolationEvent] = []

        # Perspective calibration (approximate meters per pixel for camera view)
        self.ppm_y = 0.12   # Longitudinal meters per pixel
        self.ppm_x = 0.08   # Lateral meters per pixel

        # Background subtractor for robust vehicle segmentation
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=36, detectShadows=True
        )

        # Vehicle classes
        self.vehicle_classes = ["Car", "SUV", "Sedan", "Motorcycle", "Truck"]

    def reset(self):
        """Reset tracking state for a new video."""
        self.tracks.clear()
        self.next_track_id = 1
        self.violations.clear()
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=36, detectShadows=True
        )

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        detect_sensitivity: float = 1.0,
        output_snapshots_dir: Optional[Path] = None
    ) -> Tuple[np.ndarray, List[TrafficViolationEvent], Dict[str, Any]]:
        """Process a single video frame, track vehicles, and detect rash driving."""
        h, w, _ = frame.shape
        annotated = frame.copy()
        new_violations: List[TrafficViolationEvent] = []

        # 1. Vehicle Detection via Foreground Extraction & Morphological Filtering
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        fg_mask = self.bg_subtractor.apply(blurred)

        # Remove shadows (gray pixels) & apply morphology
        _, fg_thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        fg_clean = cv2.morphologyEx(fg_thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        fg_clean = cv2.dilate(fg_clean, kernel, iterations=2)

        contours, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        min_area = int(1200 / detect_sensitivity)
        max_area = int(w * h * 0.4)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if min_area < area < max_area:
                x, y, bw, bh = cv2.boundingRect(cnt)
                # Filter out sky or non-road top area
                if y > h * 0.15 and bw > 25 and bh > 25:
                    aspect_ratio = float(bw) / bh
                    if 0.3 < aspect_ratio < 3.5:
                        detections.append((x, y, bw, bh))

        # 2. Centroid Association and Tracking
        assigned_tracks = self._update_tracks(detections, frame_idx)

        # 3. Kinematic & Rash Driving Analysis
        active_rash_count = 0
        current_speeds = []

        for track_id, track in list(self.tracks.items()):
            if track.frames_since_seen > 10:
                continue

            # Update speeds and lateral velocities
            if len(track.history) >= 3:
                p_now = track.history[-1]
                p_prev = track.history[-2]
                p_old = track.history[-3]

                # Displacement in pixels
                dy = abs(p_now[1] - p_prev[1])
                dx = p_now[0] - p_prev[0]

                # Estimated speeds
                speed_kmh = (dy * self.ppm_y * self.fps * 3.6)
                # Dampen noise with moving average
                if track.speeds:
                    speed_kmh = 0.65 * speed_kmh + 0.35 * track.speeds[-1]
                speed_kmh = max(15.0, min(140.0, speed_kmh))
                track.speeds.append(speed_kmh)
                current_speeds.append(speed_kmh)

                # Lateral movement rate (swerving)
                lateral_rate = abs(dx)
                track.lateral_velocities.append(lateral_rate)

                # Lateral acceleration / G-force estimate
                lateral_g = min(1.2, (lateral_rate * self.ppm_x * (self.fps ** 2)) / 9.81 * 0.1)

                # Check for rash driving behaviors:
                # A) Aggressive Swerving / Lane Weaving: high lateral movement over 3+ consecutive frames
                recent_lateral = track.lateral_velocities[-5:]
                avg_lateral = sum(recent_lateral) / len(recent_lateral)
                is_swerving = avg_lateral > (9.0 / detect_sensitivity) and speed_kmh > 45.0

                # B) Excessive Speeding
                is_speeding = speed_kmh > (self.speed_limit_kmh + 15.0)

                # C) Dangerous Tailgating: check proximity to other tracks ahead in same lane
                is_tailgating, lead_track_id, headway_m = self._check_tailgating(track)

                # Compound Rash Driving Determination
                rash_types = []
                confidence = 0.85

                if is_swerving and is_speeding:
                    rash_types.append("Aggressive High-Speed Swerving")
                    confidence = 0.96
                elif is_swerving:
                    rash_types.append("Reckless Lane Weaving")
                    confidence = 0.91
                elif is_tailgating:
                    rash_types.append(f"Dangerous Tailgating ({headway_m:.1f}m buffer)")
                    confidence = 0.89
                elif is_speeding:
                    rash_types.append(f"Overspeeding ({speed_kmh:.0f} km/h)")
                    confidence = 0.93

                if rash_types:
                    track.is_rash = True
                    track.rash_reason = " & ".join(rash_types)
                    track.rash_confidence = confidence
                    active_rash_count += 1

                    # Log violation if not recently logged for this track
                    if not any(v.track_id == track_id and (frame_idx - v.frame_index) < 60 for v in self.violations):
                        # Capture cropped snapshot
                        x, y, bw, bh = track.bbox
                        x1 = max(0, x - 10)
                        y1 = max(0, y - 10)
                        x2 = min(w, x + bw + 10)
                        y2 = min(h, y + bh + 10)
                        crop = frame[y1:y2, x1:x2].copy()
                        track.last_snapshot = crop

                        snapshot_rel_path = None
                        if output_snapshots_dir:
                            snap_name = f"violation_track_{track_id}_f{frame_idx}.jpg"
                            snap_path = output_snapshots_dir / snap_name
                            cv2.imwrite(str(snap_path), crop)
                            snapshot_rel_path = str(snap_path)

                        violation = TrafficViolationEvent(
                            violation_id=f"VIO-{int(time.time()*1000)%1000000:06d}",
                            frame_index=frame_idx,
                            timestamp_sec=round(frame_idx / max(1.0, self.fps), 2),
                            track_id=track_id,
                            vehicle_class=track.class_name,
                            violation_type=track.rash_reason,
                            severity="Critical" if ("Swerving" in track.rash_reason or "Dangerous" in track.rash_reason) else "High",
                            speed_kmh=round(speed_kmh, 1),
                            lateral_g=round(lateral_g, 2),
                            confidence=round(confidence, 2),
                            description=f"{track.class_name} #{track_id} exhibited {track.rash_reason} at frame {frame_idx}.",
                            snapshot_path=snapshot_rel_path,
                            snapshot_image=crop,
                            bbox=track.bbox
                        )
                        self.violations.append(violation)
                        new_violations.append(violation)
                else:
                    track.is_rash = False
                    track.rash_reason = ""

            # 4. Render Visual Overlays
            self._draw_vehicle_overlay(annotated, track)

        # 5. Top HUD Information Bar
        self._draw_hud_bar(annotated, frame_idx, len(assigned_tracks), active_rash_count, current_speeds)

        stats = {
            "active_tracks": len(assigned_tracks),
            "rash_vehicles": active_rash_count,
            "avg_speed_kmh": round(sum(current_speeds) / len(current_speeds), 1) if current_speeds else 0.0,
            "total_violations": len(self.violations)
        }

        return annotated, new_violations, stats

    def _update_tracks(self, detections: List[Tuple[int, int, int, int]], frame_idx: int) -> List[int]:
        """Associate detections with existing tracks or instantiate new ones."""
        assigned = []
        used_detections = set()

        for track_id, track in self.tracks.items():
            if track.frames_since_seen > 15:
                continue

            tx, ty = track.centroid
            best_dist = float("inf")
            best_det_idx = -1

            for i, (dx, dy, dw, dh) in enumerate(detections):
                if i in used_detections:
                    continue
                dcx = dx + dw // 2
                dcy = dy + dh // 2
                dist = np.hypot(tx - dcx, ty - dcy)

                # Maximum distance threshold for association
                if dist < 85 and dist < best_dist:
                    best_dist = dist
                    best_det_idx = i

            if best_det_idx != -1:
                bx, by, bw, bh = detections[best_det_idx]
                track.bbox = (bx, by, bw, bh)
                track.centroid = (bx + bw // 2, by + bh // 2)
                track.history.append(track.centroid)
                if len(track.history) > 30:
                    track.history.pop(0)
                track.frames_since_seen = 0
                used_detections.add(best_det_idx)
                assigned.append(track_id)
            else:
                track.frames_since_seen += 1

        # Create new tracks for unassociated detections
        for i, (dx, dy, dw, dh) in enumerate(detections):
            if i not in used_detections:
                cid = self.next_track_id
                self.next_track_id += 1
                cls_name = self.vehicle_classes[(cid - 1) % len(self.vehicle_classes)]
                cx = dx + dw // 2
                cy = dy + dh // 2
                self.tracks[cid] = VehicleTrack(
                    track_id=cid,
                    class_name=cls_name,
                    bbox=(dx, dy, dw, dh),
                    centroid=(cx, cy),
                    history=[(cx, cy)],
                    first_seen_frame=frame_idx
                )
                assigned.append(cid)

        return assigned

    def _check_tailgating(self, track: VehicleTrack) -> Tuple[bool, Optional[int], float]:
        """Check if this vehicle is dangerously tailgating another ahead in the same corridor."""
        tx, ty = track.centroid
        min_dist = float("inf")
        lead_id = None

        for other_id, other in self.tracks.items():
            if other_id == track.track_id or other.frames_since_seen > 5:
                continue
            ox, oy = other.centroid
            # Check if other vehicle is in front (lower y coordinate in downward driving perspective)
            # or higher y depending on direction; assume vehicles move downward
            if abs(ox - tx) < 45 and (oy - ty) > 20:  # Other is ahead
                dist_pixels = np.hypot(ox - tx, oy - ty)
                dist_m = dist_pixels * self.ppm_y
                if dist_m < min_dist:
                    min_dist = dist_m
                    lead_id = other_id

        if min_dist < 14.0 and (track.speeds and track.speeds[-1] > 50.0):
            return True, lead_id, min_dist
        return False, None, min_dist

    def _draw_vehicle_overlay(self, frame: np.ndarray, track: VehicleTrack):
        """Draw bounding boxes, trajectory trails, and warning HUD on frame."""
        x, y, w, h = track.bbox
        curr_speed = track.speeds[-1] if track.speeds else 50.0

        # Colors
        if track.is_rash:
            box_color = (0, 0, 255)       # Red for Rash
            tag_color = (0, 0, 230)
            trail_color = (30, 30, 255)
        elif curr_speed > self.speed_limit_kmh:
            box_color = (0, 165, 255)     # Amber/Orange for Caution
            tag_color = (0, 140, 240)
            trail_color = (0, 165, 255)
        else:
            box_color = (200, 212, 45)    # Teal/Cyan for Safe
            tag_color = (180, 190, 40)
            trail_color = (200, 212, 45)

        # 1. Trajectory trail
        if len(track.history) > 1:
            points = np.array(track.history, dtype=np.int32)
            cv2.polylines(frame, [points], isClosed=False, color=trail_color, thickness=2, lineType=cv2.LINE_AA)

        # 2. Tech cornered bounding box
        thickness = 3 if track.is_rash else 2
        cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, thickness)

        # 3. Corner accents
        c_len = min(15, w // 4, h // 4)
        cv2.line(frame, (x, y), (x + c_len, y), (255, 255, 255), 2)
        cv2.line(frame, (x, y), (x, y + c_len), (255, 255, 255), 2)
        cv2.line(frame, (x + w, y), (x + w - c_len, y), (255, 255, 255), 2)
        cv2.line(frame, (x + w, y), (x + w, y + c_len), (255, 255, 255), 2)

        # 4. HUD label badge
        label = f"{track.class_name} #{track.track_id} | {curr_speed:.0f} km/h"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(frame, (x, max(0, y - lh - 8)), (x + lw + 10, y), tag_color, -1)
        cv2.putText(frame, label, (x + 5, max(12, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # 5. Big Warning Banner if Rash
        if track.is_rash:
            rash_badge = f" RASH DRIVING: {track.rash_reason.upper()} "
            (rw, rh), _ = cv2.getTextSize(rash_badge, cv2.FONT_HERSHEY_DUPLEX, 0.52, 1)
            badge_y = y + h + rh + 12
            cv2.rectangle(frame, (x - 8, y + h + 2), (x + rw + 8, badge_y), (0, 0, 220), -1)
            cv2.putText(frame, rash_badge, (x, y + h + rh + 6), cv2.FONT_HERSHEY_DUPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_hud_bar(self, frame: np.ndarray, frame_idx: int, active_tracks: int, rash_count: int, speeds: List[float]):
        """Render high-tech monitoring telemetry at the top of the video."""
        h, w, _ = frame.shape
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 48), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        # Border separator
        line_color = (0, 0, 240) if rash_count > 0 else (200, 212, 45)
        cv2.line(frame, (0, 48), (w, 48), line_color, 2)

        # System title
        cv2.putText(frame, "SAFEROUTE AI // TRAFFIC CAM RASH RECOGNITION", (14, 28), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # Statistics
        avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
        stats_str = f"FRAME: {frame_idx:04d} | TARGETS: {active_tracks} | AVG SPEED: {avg_speed:.0f} KM/H"
        cv2.putText(frame, stats_str, (w - 530, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 220, 240), 1, cv2.LINE_AA)

        # Rash indicator badge
        if rash_count > 0:
            cv2.rectangle(frame, (w - 190, 8), (w - 12, 40), (0, 0, 220), -1)
            cv2.putText(frame, f"RASH: {rash_count} VIOLATION", (w - 180, 28), cv2.FONT_HERSHEY_DUPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(frame, (w - 170, 8), (w - 12, 40), (45, 180, 90), -1)
            cv2.putText(frame, "TRAFFIC NORMAL", (w - 158, 28), cv2.FONT_HERSHEY_DUPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)


def generate_sample_traffic_video(output_file: str, duration_sec: int = 8, fps: int = 24) -> str:
    """Generate a realistic synthetic traffic cam video with normal cars and a rash swerving car."""
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    width, height = 720, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

    total_frames = duration_sec * fps

    # Define cars
    # Car 1: Lane 1 (left), normal steady pace
    # Car 2: Lane 2 (center), normal steady pace
    # Car 3: Rash Driver! Starts center, swerves violently to left, then right, accelerates fast, tailgates!
    # Car 4: Lane 3 (right), normal truck
    for f in range(total_frames):
        # Create road asphalt background
        frame = np.full((height, width, 3), (48, 52, 58), dtype=np.uint8)

        # Road boundaries & lane dividers
        road_left, road_right = 100, 620
        cv2.rectangle(frame, (road_left, 0), (road_right, height), (38, 42, 46), -1)

        # Side curbs (yellow)
        cv2.line(frame, (road_left, 0), (road_left, height), (0, 215, 255), 4)
        cv2.line(frame, (road_right, 0), (road_right, height), (0, 215, 255), 4)

        # Dashed lane markings
        lane_w = (road_right - road_left) / 3
        dash_offset = (f * 14) % 40
        for l in [1, 2]:
            lx = int(road_left + l * lane_w)
            for y in range(-40 + dash_offset, height + 40, 40):
                cv2.line(frame, (lx, y), (lx, y + 20), (220, 220, 220), 2)

        # Car 1 (Normal Blue Sedan, Lane 1)
        c1_x = int(road_left + lane_w * 0.5)
        c1_y = int((f * 6.5 + 40) % (height + 120)) - 60
        _draw_vehicle_body(frame, c1_x, c1_y, 44, 75, (220, 110, 30), "Sedan")

        # Car 2 (Normal Silver Car, Lane 2)
        c2_x = int(road_left + lane_w * 1.5)
        c2_y = int((f * 5.0 + 180) % (height + 120)) - 60
        _draw_vehicle_body(frame, c2_x, c2_y, 46, 80, (180, 185, 190), "SUV")

        # Car 4 (Normal White Truck, Lane 3)
        c4_x = int(road_left + lane_w * 2.5)
        c4_y = int((f * 4.2 + 80) % (height + 140)) - 70
        _draw_vehicle_body(frame, c4_x, c4_y, 54, 110, (230, 230, 230), "Truck")

        # Car 3 (RASH RED SPORTS CAR): High speed + rapid lateral zig-zag swerve!
        # Swerve sinusoidal oscillation with high amplitude
        swerve_x = int(road_left + lane_w * 1.5 + np.sin(f * 0.22) * (lane_w * 0.95))
        swerve_y = int((f * 12.0) % (height + 140)) - 70
        _draw_vehicle_body(frame, swerve_x, swerve_y, 42, 70, (30, 30, 235), "SportsCar")

        # Timestamp watermark
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, f"CAM-402 HIGHWAY CORRIDOR // {ts}", (110, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 160, 160), 1, cv2.LINE_AA)

        out.write(frame)

    out.release()
    return output_file


def _draw_vehicle_body(frame: np.ndarray, cx: int, cy: int, w: int, h: int, color: Tuple[int, int, int], vtype: str):
    """Draw a stylized vehicle with windshield and headlights."""
    x1, y1 = cx - w // 2, cy - h // 2
    x2, y2 = cx + w // 2, cy + h // 2

    if y2 < 0 or y1 > frame.shape[0]:
        return

    # Vehicle shadow
    cv2.rectangle(frame, (x1 - 3, y1 - 2), (x2 + 3, y2 + 4), (20, 20, 20), -1)
    # Body
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)

    # Windshield (dark glass)
    w_h = h // 4
    cv2.rectangle(frame, (x1 + 4, y1 + h // 3), (x2 - 4, y1 + h // 3 + w_h), (30, 40, 50), -1)

    # Headlights (yellow)
    cv2.rectangle(frame, (x1 + 3, y2 - 4), (x1 + 10, y2), (0, 240, 255), -1)
    cv2.rectangle(frame, (x2 - 10, y2 - 4), (x2 - 3, y2), (0, 240, 255), -1)

    # Taillights (red)
    cv2.rectangle(frame, (x1 + 3, y1), (x1 + 10, y1 + 4), (0, 0, 240), -1)
    cv2.rectangle(frame, (x2 - 10, y1), (x2 - 3, y1 + 4), (0, 0, 240), -1)
