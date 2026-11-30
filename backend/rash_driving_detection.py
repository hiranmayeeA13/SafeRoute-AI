"""ML-assisted behavioral rash driving & trajectory anomaly detection."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
from sklearn.ensemble import IsolationForest

from backend.object_tracking import TrackState


@dataclass
class BehaviorSignal:
    """Detected behavioral anomaly on a tracked vehicle."""
    event_type: str
    severity: str  # Low | Medium | High | Critical
    track_id: int
    object_class: str
    timestamp_sec: float
    frame_index: int
    confidence: float
    evidence: str
    metrics: Dict[str, Any]


class RashDrivingDetector:
    """Combines IsolationForest trajectory anomaly ML with Kalman-filtered behavioral checks."""

    def __init__(self, speed_limit_proxy_kmh: float = 65.0, sensitivity: float = 2.0):
        self.speed_limit_proxy_kmh = speed_limit_proxy_kmh
        self.raw_sensitivity = max(0.0, min(4.0, float(sensitivity)))
        self.sensitivity = 0.0 if self.raw_sensitivity <= 0.0 else max(0.25, self.raw_sensitivity * 0.72)
        self.ml_model_label = "Scikit-Learn IsolationForest + Kalman Kinematics"

    def score_corridor_anomalies(self, all_tracks: List[TrackState], frame_width: int) -> Dict[int, float]:
        """Fit an unsupervised IsolationForest on observed vehicle tracks in the scene to identify
        statistical kinematic outliers rather than relying on blind single-frame thresholds."""
        eligible = [t for t in all_tracks if t.category == "vehicle" and len(t.history) >= 6]
        if len(eligible) < 4:
            return {}

        features = []
        track_ids = []
        for t in eligible:
            avg_spd = float(np.mean(t.speed_history)) if t.speed_history else 0.0
            pk_spd = float(np.max(t.speed_history)) if t.speed_history else 0.0
            spd_std = float(np.std(t.speed_history)) if len(t.speed_history) > 1 else 0.0
            lat_norm = (float(np.mean(t.lateral_vel_history)) / max(1.0, float(frame_width))) if t.lateral_vel_history else 0.0
            hdg_diffs = [
                abs((t.heading_history[i] - t.heading_history[i - 1] + 180) % 360 - 180)
                for i in range(1, len(t.heading_history))
            ]
            hdg_jitter = float(np.mean(hdg_diffs)) if hdg_diffs else 0.0
            features.append([avg_spd, pk_spd, spd_std, lat_norm, hdg_jitter])
            track_ids.append(t.track_id)

        X = np.array(features, dtype=np.float64)
        scores: Dict[int, float] = {}

        if len(eligible) >= 8:
            clf = IsolationForest(contamination=0.14, random_state=42, n_estimators=80)
            clf.fit(X)
            # decision_function: negative = outlier, positive = inlier
            raw = clf.decision_function(X)
            for tid, val in zip(track_ids, raw):
                # Map to [0, 1] where higher = more anomalous
                norm_score = float(min(1.0, max(0.0, 0.5 - val * 1.8)))
                scores[tid] = round(norm_score, 3)
        else:
            # Robust median / MAD z-score fallback for short clips with few cars
            med = np.median(X, axis=0)
            mad = np.maximum(1e-3, np.median(np.abs(X - med), axis=0))
            z = np.mean(np.abs(X - med) / mad, axis=1)
            for tid, zv in zip(track_ids, z):
                scores[tid] = round(float(min(1.0, max(0.0, (zv - 1.2) / 4.0))), 3)

        for t in eligible:
            t.ml_anomaly_score = scores.get(t.track_id, 0.0)
        return scores

    def analyze_frame_tracks(
        self,
        active_tracks: List[TrackState],
        frame_idx: int,
        timestamp_sec: float,
        frame_width: int,
        frame_height: int,
    ) -> List[BehaviorSignal]:
        signals: List[BehaviorSignal] = []
        if self.raw_sensitivity <= 0.0:
            return signals
        vehicles = [t for t in active_tracks if t.category == "vehicle" and len(t.history) >= 6]
        if not vehicles:
            return signals

        for track in vehicles:
            track.active_flags = []

            # 1. Sudden Braking (check even if vehicle just came to a stop, provided it was genuinely moving before)
            if len(track.speed_history) >= 8:
                prior_window = track.speed_history[-8:-4]
                s_prev = float(np.mean(prior_window))
                s_now = float(np.mean(track.speed_history[-2:]))
                delta_s = s_now - s_prev
                was_moving = sum(1 for s in prior_window if s > 24.0) >= 3
                if was_moving and s_prev > 28.0 and delta_s <= -(18.0 / self.sensitivity) and (delta_s / max(1.0, s_prev)) <= -0.35:
                    track.active_flags.append("Sudden Braking")
                    signals.append(
                        BehaviorSignal(
                            event_type="Sudden Braking",
                            severity="High" if delta_s <= -38.0 else "Medium",
                            track_id=track.track_id,
                            object_class=track.class_name,
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_idx,
                            confidence=round(min(0.9, 0.66 + abs(delta_s) / 95.0), 2),
                            evidence=(
                                f"Track #{track.track_id} ({track.class_name}) decelerated sharply from "
                                f"{s_prev:.1f} to {s_now:.1f} km/h proxy over recent frames."
                            ),
                            metrics={"delta_speed_proxy_kmh": round(delta_s, 1), "speed_is_calibrated": False},
                        )
                    )

            # Skip all active-motion violations for stationary vehicles
            if track.is_stationary:
                track.wrong_way_streak = 0
                track.tailgate_streak = 0
                continue

            # 2. Relative Overspeeding (sustained over 6+ frames)
            if len(track.speed_history) >= 6:
                recent_speed = float(np.mean(track.speed_history[-6:]))
                threshold = (self.speed_limit_proxy_kmh * 1.12) / max(0.75, self.sensitivity * 0.85 + 0.15)
                if recent_speed > threshold and track.speed_px_s > frame_width * 0.045:
                    ratio = recent_speed / max(1.0, self.speed_limit_proxy_kmh)
                    sev = "High" if ratio > 1.45 else "Medium"
                    conf = min(0.92, 0.62 + (ratio - 1.1) * 0.4)
                    track.active_flags.append("Overspeeding")
                    signals.append(
                        BehaviorSignal(
                            event_type="Overspeeding",
                            severity=sev,
                            track_id=track.track_id,
                            object_class=track.class_name,
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_idx,
                            confidence=round(conf, 2),
                            evidence=(
                                f"Track #{track.track_id} ({track.class_name}) sustained elevated relative speed proxy "
                                f"of {recent_speed:.1f} km/h (reference {self.speed_limit_proxy_kmh:.0f} km/h; "
                                f"Kalman-filtered displacement proxy)."
                            ),
                            metrics={
                                "relative_speed_proxy_kmh": round(recent_speed, 1),
                                "speed_is_calibrated": False,
                                "ml_anomaly_score": track.ml_anomaly_score,
                            },
                        )
                    )

            # 3. Sudden Acceleration Surge
            if len(track.speed_history) >= 7:
                s_prev = float(np.mean(track.speed_history[-7:-3]))
                s_now = float(np.mean(track.speed_history[-3:]))
                delta_s = s_now - s_prev
                if delta_s >= (30.0 / self.sensitivity) and s_now > 52.0:
                    track.active_flags.append("Rash Driving")
                    signals.append(
                        BehaviorSignal(
                            event_type="Rash Driving",
                            severity="Medium",
                            track_id=track.track_id,
                            object_class=track.class_name,
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_idx,
                            confidence=0.79,
                            evidence=(
                                f"Track #{track.track_id} ({track.class_name}) exhibited abrupt forward surge "
                                f"(+{delta_s:.1f} km/h proxy jump)."
                            ),
                            metrics={"delta_speed_proxy_kmh": round(delta_s, 1), "speed_is_calibrated": False},
                        )
                    )

            # 3. Dangerous Lane Change & Erratic Trajectory (on Kalman-filtered history)
            if len(track.lateral_vel_history) >= 8 and len(track.history) >= 8:
                recent_lat = track.lateral_vel_history[-8:]
                avg_lat_norm = float(np.mean(recent_lat)) / max(1.0, float(frame_width))
                lane_switches = sum(
                    1 for i in range(1, len(track.lane_history[-10:]))
                    if track.lane_history[-10:][i] != track.lane_history[-10:][i - 1]
                )
                vx_series = [
                    track.history[i][2] - track.history[i - 1][2]
                    for i in range(max(1, len(track.history) - 12), len(track.history))
                ]
                min_step = max(2.2, frame_width * 0.003)
                reversals = sum(
                    1 for i in range(1, len(vx_series))
                    if abs(vx_series[i]) > min_step and abs(vx_series[i - 1]) > min_step and (vx_series[i] * vx_series[i - 1] < 0)
                )

                if reversals >= 2 and avg_lat_norm > (0.044 / self.sensitivity):
                    track.active_flags.append("Erratic Trajectory")
                    signals.append(
                        BehaviorSignal(
                            event_type="Erratic Vehicle Movement",
                            severity="High",
                            track_id=track.track_id,
                            object_class=track.class_name,
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_idx,
                            confidence=round(min(0.93, 0.74 + reversals * 0.05), 2),
                            evidence=(
                                f"Track #{track.track_id} ({track.class_name}) made {reversals} Kalman-filtered lateral "
                                f"reversals (normalized lateral speed {avg_lat_norm:.3f} width/s)."
                            ),
                            metrics={"lateral_reversals": reversals, "avg_lat_norm": round(avg_lat_norm, 4)},
                        )
                    )
                elif lane_switches >= 1 and avg_lat_norm > (0.062 / self.sensitivity):
                    track.active_flags.append("Dangerous Lane Change")
                    signals.append(
                        BehaviorSignal(
                            event_type="Dangerous Lane Change",
                            severity="High" if track.speed_rel_proxy_kmh > self.speed_limit_proxy_kmh else "Medium",
                            track_id=track.track_id,
                            object_class=track.class_name,
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_idx,
                            confidence=round(min(0.9, 0.65 + avg_lat_norm * 2.0), 2),
                            evidence=(
                                f"Track #{track.track_id} ({track.class_name}) crossed lane zones rapidly "
                                f"({lane_switches} shift(s) at {avg_lat_norm:.3f} width/s)."
                            ),
                            metrics={"lane_switches": lane_switches, "avg_lat_norm": round(avg_lat_norm, 4)},
                        )
                    )

            # 4. Same-Side Wrong-Way Driving (avoids false positives on bidirectional two-way roads!)
            same_side_vecs = [
                (o.vx_px_s, o.vy_px_s)
                for o in vehicles
                if o.track_id != track.track_id
                and abs(o.centroid[0] - track.centroid[0]) < (frame_width * 0.18)
                and o.speed_px_s > max(14.0, frame_width * 0.018)
            ]
            is_wrong_way_now = False
            same_side_dot = 0.0
            if len(same_side_vecs) >= 2 and track.speed_px_s > max(16.0, frame_width * 0.02):
                mx = float(np.median([v[0] for v in same_side_vecs]))
                my = float(np.median([v[1] for v in same_side_vecs]))
                mmag = math.hypot(mx, my)
                if mmag > 10.0:
                    same_side_dot = (track.vx_px_s * mx + track.vy_px_s * my) / (track.speed_px_s * mmag)
                    if same_side_dot < -0.75:
                        is_wrong_way_now = True

            track.wrong_way_streak = (track.wrong_way_streak + 1) if is_wrong_way_now else 0
            if track.wrong_way_streak >= 6:
                track.active_flags.append("Wrong-Way Driving")
                signals.append(
                    BehaviorSignal(
                        event_type="Wrong-Way Driving",
                        severity="Critical",
                        track_id=track.track_id,
                        object_class=track.class_name,
                        timestamp_sec=timestamp_sec,
                        frame_index=frame_idx,
                        confidence=0.89,
                        evidence=(
                            f"Track #{track.track_id} ({track.class_name}) moved opposite {len(same_side_vecs)} nearby "
                            f"same-corridor vehicles for {track.wrong_way_streak} consecutive frames (cosine {same_side_dot:.2f})."
                        ),
                        metrics={"same_side_peers": len(same_side_vecs), "flow_alignment_cos": round(same_side_dot, 3)},
                    )
                )

            # 5. Sustained Tailgating & Close Lateral Overtaking
            tailgated_lead = None
            tailgate_gap = 99.0
            for other in vehicles:
                if other.track_id == track.track_id:
                    continue
                dx = other.centroid[0] - track.centroid[0]
                dy = other.centroid[1] - track.centroid[1]
                dist_px = math.hypot(dx, dy)
                ref_size = max(28.0, float((track.bbox[3] - track.bbox[1]) + (other.bbox[3] - other.bbox[1])) * 0.5)
                gap_ratio = dist_px / ref_size

                aligned = (
                    track.speed_px_s > 16.0
                    and other.speed_px_s > 12.0
                    and (track.vx_px_s * other.vx_px_s + track.vy_px_s * other.vy_px_s) > 0
                )
                if not aligned:
                    continue

                ux = track.vx_px_s / max(1e-5, track.speed_px_s)
                uy = track.vy_px_s / max(1e-5, track.speed_px_s)
                forward_proj = dx * ux + dy * uy
                lateral_offset = abs(dx * (-uy) + dy * ux)

                if 0 < forward_proj < ref_size * 1.45 and lateral_offset < ref_size * 0.48 and gap_ratio < (1.35 / self.sensitivity):
                    tailgated_lead = other
                    tailgate_gap = gap_ratio
                    break

                if (
                    abs(forward_proj) < ref_size * 0.9
                    and lateral_offset < ref_size * 0.95
                    and track.speed_px_s > other.speed_px_s * 1.38
                    and abs(track.vx_px_s) > frame_width * 0.04
                ):
                    track.active_flags.append("Dangerous Overtaking")
                    signals.append(
                        BehaviorSignal(
                            event_type="Dangerous Overtaking",
                            severity="High",
                            track_id=track.track_id,
                            object_class=track.class_name,
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_idx,
                            confidence=0.81,
                            evidence=(
                                f"Track #{track.track_id} ({track.class_name}) executed tight lateral pass around "
                                f"Track #{other.track_id} ({lateral_offset / ref_size:.2f}x clearance)."
                            ),
                            metrics={"passed_track_id": other.track_id, "lateral_clearance_ratio": round(lateral_offset / ref_size, 2)},
                        )
                    )
                    break

            track.tailgate_streak = (track.tailgate_streak + 1) if tailgated_lead is not None else 0
            if tailgated_lead is not None and track.tailgate_streak >= 4:
                track.active_flags.append("Tailgating")
                signals.append(
                    BehaviorSignal(
                        event_type="Tailgating",
                        severity="High" if tailgate_gap < 1.0 else "Medium",
                        track_id=track.track_id,
                        object_class=track.class_name,
                        timestamp_sec=timestamp_sec,
                        frame_index=frame_idx,
                        confidence=round(min(0.9, 0.66 + (1.4 - tailgate_gap) * 0.25), 2),
                        evidence=(
                            f"Track #{track.track_id} ({track.class_name}) sustained {tailgate_gap:.2f}x vehicle-length "
                            f"separation behind Track #{tailgated_lead.track_id} over {track.tailgate_streak} frames."
                        ),
                        metrics={"lead_track_id": tailgated_lead.track_id, "gap_body_lengths": round(tailgate_gap, 2)},
                    )
                )

        return signals
