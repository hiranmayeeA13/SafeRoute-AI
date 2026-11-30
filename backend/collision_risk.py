"""Kalman-predicted collision risk trajectory analysis and persistent road hazard detection."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from backend.object_detection import Detection
from backend.object_tracking import TrackState
from backend.rash_driving_detection import BehaviorSignal


class CollisionRiskAnalyzer:
    """Evaluates predicted trajectory convergence, pedestrian proximity, stopped vehicles, and persistent road anomalies."""

    def __init__(self, sensitivity: float = 2.0):
        self.raw_sensitivity = max(0.0, min(4.0, float(sensitivity)))
        self.sensitivity = 0.0 if self.raw_sensitivity <= 0.0 else max(0.25, self.raw_sensitivity * 0.72)
        self._road_anomaly_hits: Dict[Tuple[int, int], int] = {}

    def analyze(
        self,
        active_tracks: List[TrackState],
        raw_detections: List[Detection],
        frame_idx: int,
        timestamp_sec: float,
        frame_width: int,
        frame_height: int,
    ) -> List[BehaviorSignal]:
        signals: List[BehaviorSignal] = []
        if self.raw_sensitivity <= 0.0:
            return signals

        # 1. Persistent Road Surface Hazard (must repeat in same grid cell >= 4 frames to filter passing shadows)
        current_cells = set()
        cell_size = max(40, int(frame_width * 0.07))
        for det in raw_detections:
            if det.category != "road_anomaly":
                continue
            x1, y1, x2, y2 = det.bbox
            cell = (int(((x1 + x2) * 0.5) // cell_size), int(((y1 + y2) * 0.5) // cell_size))
            current_cells.add(cell)
            hits = self._road_anomaly_hits.get(cell, 0) + 1
            self._road_anomaly_hits[cell] = hits
            if hits >= 4:
                area_pct = ((x2 - x1) * (y2 - y1)) / max(1.0, float(frame_width * frame_height)) * 100.0
                signals.append(
                    BehaviorSignal(
                        event_type="Road Obstruction / Surface Hazard",
                        severity="Medium",
                        track_id=0,
                        object_class=det.class_name,
                        timestamp_sec=timestamp_sec,
                        frame_index=frame_idx,
                        confidence=det.confidence,
                        evidence=(
                            f"Persistent road-surface anomaly confirmed across {hits} frames at [{x1},{y1},{x2},{y2}] "
                            f"({area_pct:.2f}% frame area)."
                        ),
                        metrics={"bbox": list(det.bbox), "area_pct": round(area_pct, 2), "persistent_frames": hits},
                    )
                )

        # Decay cells not seen in current frame
        for cell in list(self._road_anomaly_hits.keys()):
            if cell not in current_cells:
                self._road_anomaly_hits[cell] = max(0, self._road_anomaly_hits[cell] - 1)
                if self._road_anomaly_hits[cell] == 0:
                    del self._road_anomaly_hits[cell]

        # 2. Vulnerable Road User (Pedestrian / Cyclist / Scooter-Motorcycle Rider / Animal) Proximity
        vrus = [t for t in active_tracks if (t.category == "vru" or t.class_name == "motorcycle") and len(t.history) >= 2]
        vehicles = [t for t in active_tracks if t.category == "vehicle"]

        def _is_rider_pair(person_tr: TrackState, bike_tr: TrackState) -> bool:
            if person_tr.class_name != "person" or bike_tr.class_name not in {"bicycle", "motorcycle"}:
                return False
            px1, py1, px2, py2 = person_tr.bbox
            bx1, by1, bx2, by2 = bike_tr.bbox
            ix1, iy1 = max(px1, bx1), max(py1, by1)
            ix2, iy2 = min(px2, bx2), min(py2, by2)
            if ix2 > ix1 and iy2 > iy1:
                inter = float((ix2 - ix1) * (iy2 - iy1))
                min_area = float(max(1, min((px2 - px1) * (py2 - py1), (bx2 - bx1) * (by2 - by1))))
                if inter / min_area >= 0.12:
                    return True
            pcx, pcy = person_tr.centroid
            return bx1 <= pcx <= bx2 and (by1 - (by2 - by1) * 0.45) <= pcy <= by2

        for vru in vrus:
            vcx, vcy = vru.centroid
            if any(_is_rider_pair(vru, veh) for veh in vehicles):
                continue
            closest_dist = float("inf")
            closest_veh = None
            closing_speed = 0.0

            for veh in vehicles:
                if veh.track_id == vru.track_id or veh.is_stationary or len(veh.history) < 4 or veh.speed_px_s < 16.0:
                    continue
                if _is_rider_pair(vru, veh):
                    continue
                if vru.class_name == "motorcycle" and veh.class_name == "motorcycle":
                    continue
                dx = vcx - veh.centroid[0]
                dy = vcy - veh.centroid[1]
                dist_px = math.hypot(dx, dy)
                rel_dx = vru.vx_px_s - veh.vx_px_s
                rel_dy = vru.vy_px_s - veh.vy_px_s
                closing = -(dx * rel_dx + dy * rel_dy) / max(1.0, dist_px)
                if dist_px < closest_dist:
                    closest_dist = dist_px
                    closest_veh = veh
                    closing_speed = closing

            if closest_veh is not None:
                veh_h = max(30.0, float(closest_veh.bbox[3] - closest_veh.bbox[1]))
                ttc_proxy = (closest_dist / closing_speed) if closing_speed > 22.0 else None
                if (ttc_proxy is not None and ttc_proxy < 1.8 * self.sensitivity) or (
                    closest_dist < veh_h * 1.45 and closing_speed > 12.0
                ):
                    is_animal = vru.class_name in {"cat", "dog", "horse", "sheep", "cow"}
                    evt_name = "Animal Hazard" if is_animal else "Pedestrian Hazard"
                    sev = "Critical" if (ttc_proxy is not None and ttc_proxy < 1.0) else "High"
                    vru.active_flags.append(evt_name)
                    closest_veh.active_flags.append(evt_name)
                    signals.append(
                        BehaviorSignal(
                            event_type=evt_name,
                            severity=sev,
                            track_id=closest_veh.track_id,
                            object_class=f"{closest_veh.class_name} -> {vru.class_name}",
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_idx,
                            confidence=0.87,
                            evidence=(
                                f"Track #{closest_veh.track_id} ({closest_veh.class_name}) closing toward "
                                f"{vru.class_name} #{vru.track_id} (separation {closest_dist:.0f}px"
                                + (f", Kalman TTC proxy {ttc_proxy:.1f}s)." if ttc_proxy else ").")
                            ),
                            metrics={
                                "vru_track_id": vru.track_id,
                                "distance_px": round(closest_dist, 1),
                                "ttc_proxy_s": round(ttc_proxy, 2) if ttc_proxy else None,
                            },
                        )
                    )
            elif vru.category == "vru":
                # Forward-facing dashcam ego-corridor pedestrian/cyclist/animal check
                is_animal = vru.class_name in {"cat", "dog", "horse", "sheep", "cow"}
                in_ego_corridor = (0.24 * frame_width) < vcx < (0.76 * frame_width) and vru.bbox[3] > (0.45 * frame_height)
                in_center_lane = (0.30 * frame_width) < vcx < (0.70 * frame_width) and vru.bbox[3] > (0.48 * frame_height)
                if in_ego_corridor and len(vru.history) >= 2:
                    ref_idx = max(0, len(vru.history) - 4)
                    h_prev = vru.history[ref_idx][5]
                    h_now = vru.history[-1][5]
                    dt_h = max(0.05, vru.history[-1][1] - vru.history[ref_idx][1])
                    dh_dt = (h_now - h_prev) / dt_h
                    crossing = abs(vru.vx_px_s) > (frame_width * 0.015)
                    looming = dh_dt > max(6.0, h_now * 0.15)
                    stationary_animal_in_lane = is_animal and in_center_lane
                    if crossing or looming or stationary_animal_in_lane:
                        evt_name = "Animal Hazard" if is_animal else "Pedestrian Hazard"
                        sev = "Critical" if h_now > (frame_height * 0.22) else "High"
                        vru.active_flags.append(evt_name)
                        reason_txt = (
                            "approaching/looming" if looming
                            else ("crossing path" if crossing else "standing in active lane")
                        )
                        signals.append(
                            BehaviorSignal(
                                event_type=evt_name,
                                severity=sev,
                                track_id=vru.track_id,
                                object_class=vru.class_name,
                                timestamp_sec=timestamp_sec,
                                frame_index=frame_idx,
                                confidence=0.85,
                                evidence=(
                                    f"{vru.class_name.title()} #{vru.track_id} detected in forward roadway corridor "
                                    f"({reason_txt})."
                                ),
                                metrics={
                                    "vru_track_id": vru.track_id,
                                    "dh_dt_px_s": round(dh_dt, 1),
                                    "crossing": crossing,
                                },
                            )
                        )

        # 3. Kalman-Predicted Vehicle-to-Vehicle Collision Trajectory Convergence
        moving_vehicles = [t for t in vehicles if not t.is_stationary and len(t.history) >= 5 and t.speed_px_s > 14.0]
        colliding_ids = set()
        for i in range(len(moving_vehicles)):
            a = moving_vehicles[i]
            fa = a.predict_future_pos(0.8)
            for j in range(i + 1, len(moving_vehicles)):
                b = moving_vehicles[j]
                fb = b.predict_future_pos(0.8)
                dx = b.centroid[0] - a.centroid[0]
                dy = b.centroid[1] - a.centroid[1]
                dist_px = math.hypot(dx, dy)
                if dist_px < 1.0:
                    continue
                future_dist = math.hypot(fb[0] - fa[0], fb[1] - fa[1])
                rel_vx = b.vx_px_s - a.vx_px_s
                rel_vy = b.vy_px_s - a.vy_px_s
                closing_speed = -(dx * rel_vx + dy * rel_vy) / dist_px
                ref_len = max(28.0, float((a.bbox[3] - a.bbox[1]) + (b.bbox[3] - b.bbox[1])) * 0.5)

                if (
                    closing_speed > max(16.0, frame_width * 0.022)
                    and future_dist < dist_px * 0.78
                    and dist_px < ref_len * 3.4
                ):
                    ttc_proxy = dist_px / closing_speed
                    if ttc_proxy < (2.4 * self.sensitivity):
                        colliding_ids.add(a.track_id)
                        a.collision_streak += 1
                        if a.collision_streak >= 1:
                            sev = "Critical" if ttc_proxy < 1.15 else "High"
                            a.active_flags.append("Collision Risk")
                            b.active_flags.append("Collision Risk")
                            signals.append(
                                BehaviorSignal(
                                    event_type="Collision Risk",
                                    severity=sev,
                                    track_id=a.track_id,
                                    object_class=f"{a.class_name} / {b.class_name}",
                                    timestamp_sec=timestamp_sec,
                                    frame_index=frame_idx,
                                    confidence=round(min(0.93, 0.72 + (1.5 - min(1.5, ttc_proxy)) * 0.14), 2),
                                    evidence=(
                                        f"Kalman trajectory projection shows Track #{a.track_id} ({a.class_name}) and "
                                        f"Track #{b.track_id} ({b.class_name}) converging from {dist_px:.0f}px to "
                                        f"{future_dist:.0f}px (TTC proxy {ttc_proxy:.2f}s)."
                                    ),
                                    metrics={
                                        "other_track_id": b.track_id,
                                        "ttc_proxy_s": round(ttc_proxy, 2),
                                        "closing_speed_px_s": round(closing_speed, 1),
                                    },
                                )
                            )
                        break

        for v in moving_vehicles:
            if v.track_id not in colliding_ids:
                v.collision_streak = 0

        # 3b. Forward Dashcam Monocular Looming, Area-Expansion TTC, Cut-Ins & Close-Call Headway
        ego_left = 0.22 * frame_width
        ego_right = 0.78 * frame_width
        for veh in vehicles:
            if veh.track_id in colliding_ids or len(veh.history) < 3:
                continue
            ref_idx = max(0, len(veh.history) - 4)
            ref_pt = veh.history[ref_idx]
            now_pt = veh.history[-1]
            dt_h = max(0.05, now_pt[1] - ref_pt[1])

            vx1, vy1, vx2, vy2 = veh.bbox
            vcx = (vx1 + vx2) * 0.5
            now_w = max(1.0, float(vx2 - vx1))
            now_h = max(1.0, float(vy2 - vy1))
            ref_w = max(1.0, float(ref_pt[4]))
            ref_h = max(1.0, float(ref_pt[5]))

            overlap_w = max(0.0, min(float(vx2), ego_right) - max(float(vx1), ego_left))
            ego_overlap = overlap_w / now_w
            in_ego_corridor = (ego_left < vcx < ego_right or ego_overlap >= 0.35) and vy2 > (0.36 * frame_height)
            if not in_ego_corridor:
                continue

            dh_dt = (now_h - ref_h) / dt_h
            area_now = now_w * now_h
            area_ref = ref_w * ref_h
            d_area_dt = (area_now - area_ref) / dt_h

            ttc_h = (now_h / dh_dt) if dh_dt > max(6.0, now_h * 0.11) else 99.0
            ttc_area = ((2.0 * area_now) / d_area_dt) if d_area_dt > max(120.0, area_now * 0.18) else 99.0
            ttc_eff = min(ttc_h, ttc_area)

            # Cut-in detection: vehicle entered ego lane from adjacent lane in foreground
            prev_cx = ref_pt[2]
            entered_ego = (prev_cx < 0.28 * frame_width or prev_cx > 0.72 * frame_width) and (0.28 * frame_width <= vcx <= 0.72 * frame_width)
            if entered_ego and vy2 > (0.44 * frame_height) and abs(vcx - prev_cx) > frame_width * 0.05:
                veh.active_flags.append("Dangerous Lane Change")
                signals.append(
                    BehaviorSignal(
                        event_type="Dangerous Lane Change",
                        severity="High" if vy2 > 0.58 * frame_height else "Medium",
                        track_id=veh.track_id,
                        object_class=veh.class_name,
                        timestamp_sec=timestamp_sec,
                        frame_index=frame_idx,
                        confidence=0.82,
                        evidence=(
                            f"Track #{veh.track_id} ({veh.class_name}) cut into forward ego corridor "
                            f"from lateral lane at {vy2 / max(1, frame_height):.0%} frame depth."
                        ),
                        metrics={"ego_overlap": round(ego_overlap, 2), "cut_in_dx_px": round(vcx - prev_cx, 1)},
                    )
                )

            # Close-proximity headway breach or looming TTC collision risk
            close_headway = vy2 > (0.64 * frame_height) and now_h > (0.18 * frame_height) and ego_overlap >= 0.35
            looming_trigger = now_h > (frame_height * 0.075) and ttc_eff < (2.9 * self.sensitivity)
            if looming_trigger or (close_headway and dh_dt >= -2.0):
                veh.collision_streak += 1
                if veh.collision_streak >= (1 if (ttc_eff < 1.8 or close_headway) else 2):
                    ttc_display = ttc_eff if ttc_eff < 20.0 else 1.8
                    sev = "Critical" if (ttc_display < 1.35 or vy2 > 0.76 * frame_height) else "High"
                    veh.active_flags.append("Collision Risk")
                    signals.append(
                        BehaviorSignal(
                            event_type="Collision Risk",
                            severity=sev,
                            track_id=veh.track_id,
                            object_class=veh.class_name,
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_idx,
                            confidence=round(min(0.94, 0.72 + (2.2 - min(2.2, ttc_display)) * 0.10), 2),
                            evidence=(
                                f"Forward looming / close-call on Track #{veh.track_id} ({veh.class_name}, "
                                f"{veh.motion_state}) in ego corridor (monocular TTC proxy {ttc_display:.2f}s, "
                                f"corridor overlap {ego_overlap:.0%})."
                            ),
                            metrics={
                                "ttc_looming_s": round(ttc_display, 2),
                                "dh_dt_px_s": round(dh_dt, 1),
                                "d_area_dt_px2_s": round(d_area_dt, 1),
                                "ego_overlap": round(ego_overlap, 2),
                                "motion_state": veh.motion_state,
                            },
                        )
                    )

                    # Rapid closure against a lead vehicle also indicates Sudden Braking / deceleration ahead
                    if dh_dt > max(9.0, now_h * 0.18) and vy2 > 0.45 * frame_height:
                        veh.active_flags.append("Sudden Braking")
                        signals.append(
                            BehaviorSignal(
                                event_type="Sudden Braking",
                                severity="High" if ttc_display < 1.4 else "Medium",
                                track_id=veh.track_id,
                                object_class=veh.class_name,
                                timestamp_sec=timestamp_sec,
                                frame_index=frame_idx,
                                confidence=round(min(0.90, 0.68 + (2.0 - min(2.0, ttc_display)) * 0.10), 2),
                                evidence=(
                                    f"Rapid closure rate against Track #{veh.track_id} ({veh.class_name}) in ego lane "
                                    f"(bbox expansion +{dh_dt:.1f} px/s, TTC proxy {ttc_display:.2f}s) indicates sudden braking ahead."
                                ),
                                metrics={
                                    "ttc_looming_s": round(ttc_display, 2),
                                    "dh_dt_px_s": round(dh_dt, 1),
                                    "speed_is_calibrated": False,
                                },
                            )
                        )

        # 4. Stopped / Stalled Vehicle in Active Travel Zone
        has_moving_traffic = sum(1 for t in vehicles if t.speed_px_s > frame_width * 0.025) >= 2
        min_stationary_frames = max(6, int(round(10 / self.sensitivity)))
        for veh in vehicles:
            cx, cy = veh.centroid
            in_active_lanes = (0.24 * frame_width) < cx < (0.76 * frame_width) and (0.28 * frame_height) < cy < (0.85 * frame_height)
            in_ego_center = (0.32 * frame_width) < cx < (0.68 * frame_width) and veh.bbox[3] > (0.42 * frame_height)
            if veh.stationary_frames >= min_stationary_frames and in_active_lanes and (has_moving_traffic or in_ego_center):
                veh.active_flags.append("Stopped Vehicle Hazard")
                signals.append(
                    BehaviorSignal(
                        event_type="Road Obstruction",
                        severity="High",
                        track_id=veh.track_id,
                        object_class=veh.class_name,
                        timestamp_sec=timestamp_sec,
                        frame_index=frame_idx,
                        confidence=0.84,
                        evidence=(
                            f"Track #{veh.track_id} ({veh.class_name}) remained stationary for {veh.stationary_frames} "
                            f"sampled frames inside active lane corridor."
                        ),
                        metrics={"stationary_frames": veh.stationary_frames},
                    )
                )

        return signals
