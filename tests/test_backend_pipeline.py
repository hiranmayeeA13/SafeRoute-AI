"""Tests for stationary vehicle filtering, sudden braking, collision risk, and pedestrian alerts."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.collision_risk import CollisionRiskAnalyzer
from backend.object_detection import Detection
from backend.object_tracking import MultiObjectTracker
from backend.rash_driving_detection import RashDrivingDetector


def test_stationary_vehicle_with_bbox_jitter_has_no_false_motion_or_alerts():
    tracker = MultiObjectTracker(fps=24.0, frame_width=854, frame_height=480)
    rash = RashDrivingDetector(speed_limit_proxy_kmh=65.0, sensitivity=1.0)
    collision = CollisionRiskAnalyzer(sensitivity=1.0)

    # Parked car on roadside with +/- 2px bounding box jitter
    jitter = [0, 2, -1, 1, -2, 1, 0, -1, 2, -1, 0, 1]
    all_signals = []
    latest_tracks = []
    for i, dx in enumerate(jitter):
        det = Detection(
            class_name="car",
            confidence=0.88,
            bbox=(60 + dx, 240, 150 + dx, 310),
            category="vehicle",
            source="opencv_dnn",
        )
        t_sec = i / 24.0
        latest_tracks = tracker.update([det], frame_idx=i, timestamp_sec=t_sec)
        all_signals.extend(rash.analyze_frame_tracks(latest_tracks, i, t_sec, 854, 480))
        all_signals.extend(collision.analyze(latest_tracks, [det], i, t_sec, 854, 480))

    assert len(latest_tracks) == 1
    assert latest_tracks[0].is_stationary is True
    assert latest_tracks[0].motion_state == "stationary"
    assert latest_tracks[0].speed_rel_proxy_kmh == 0.0
    assert len(all_signals) == 0


def test_sudden_braking_from_genuine_motion_triggers_alert():
    tracker = MultiObjectTracker(fps=12.0, frame_width=854, frame_height=480)
    rash = RashDrivingDetector(speed_limit_proxy_kmh=65.0, sensitivity=1.0)

    signals = []
    x = 120
    # 12 frames of fast motion, then 7 frames of abrupt stop
    for i in range(19):
        if i < 12:
            x += 26
        det = Detection(
            class_name="car",
            confidence=0.9,
            bbox=(x, 220, x + 80, 280),
            category="vehicle",
            source="opencv_dnn",
        )
        t_sec = i / 12.0
        tracks = tracker.update([det], frame_idx=i, timestamp_sec=t_sec)
        signals.extend(rash.analyze_frame_tracks(tracks, i, t_sec, 854, 480))

    assert any(s.event_type == "Sudden Braking" for s in signals)


def test_forward_looming_collision_risk_triggers_alert():
    tracker = MultiObjectTracker(fps=12.0, frame_width=854, frame_height=480)
    collision = CollisionRiskAnalyzer(sensitivity=1.0)

    signals = []
    # Lead car in center ego corridor rapidly expanding in height (ego approaching fast)
    for i in range(8):
        half_w = 40 + i * 10
        h = 56 + i * 16
        cx, cy = 427, 290
        det = Detection(
            class_name="car",
            confidence=0.91,
            bbox=(cx - half_w, cy - h // 2, cx + half_w, cy + h // 2),
            category="vehicle",
            source="opencv_dnn",
        )
        t_sec = i / 12.0
        tracks = tracker.update([det], frame_idx=i, timestamp_sec=t_sec)
        signals.extend(collision.analyze(tracks, [det], i, t_sec, 854, 480))

    assert any(s.event_type == "Collision Risk" for s in signals)


def test_ego_corridor_pedestrian_hazard_triggers_alert():
    tracker = MultiObjectTracker(fps=12.0, frame_width=854, frame_height=480)
    collision = CollisionRiskAnalyzer(sensitivity=1.0)

    signals = []
    # Pedestrian crossing into forward ego lane
    for i in range(6):
        cx = 290 + i * 18
        det = Detection(
            class_name="person",
            confidence=0.86,
            bbox=(cx - 18, 220, cx + 18, 320),
            category="vru",
            source="opencv_dnn",
        )
        t_sec = i / 12.0
        tracks = tracker.update([det], frame_idx=i, timestamp_sec=t_sec)
        signals.extend(collision.analyze(tracks, [det], i, t_sec, 854, 480))

    assert any(s.event_type == "Pedestrian Hazard" for s in signals)


def test_windshield_raindrop_detection_distinguishes_clear_vs_rainy():
    import cv2
    import numpy as np
    from backend.object_detection import RoadObjectDetector

    detector = RoadObjectDetector(models_dir=Path("models"), conf_threshold=0.40)

    # Clear sky + road frame -> Clear
    clear_frame = np.full((480, 854, 3), (120, 125, 130), dtype=np.uint8)
    clear_res = detector.detect_windshield_raindrops(clear_frame)
    assert clear_res["condition"] == "Clear"
    assert clear_res["raindrop_count"] < 6

    # Frame with circular refractive raindrops on the windshield ROI -> Light/Heavy Rain
    rainy_frame = clear_frame.copy()
    for row in range(3):
        for col in range(6):
            cx = 160 + col * 95
            cy = 100 + row * 70
            cv2.circle(rainy_frame, (cx, cy), 5, (215, 220, 225), -1)
            cv2.circle(rainy_frame, (cx, cy), 6, (50, 55, 60), 1)
    rain_res = detector.detect_windshield_raindrops(rainy_frame)
    assert rain_res["raindrop_count"] >= 14
    assert rain_res["condition"] == "Heavy Rain"

    # Night scene with bright streetlights/headlights -> Clear (no false rain)
    night_frame = np.full((480, 854, 3), (18, 20, 26), dtype=np.uint8)
    for col in range(10):
        cv2.circle(night_frame, (150 + col * 60, 120 + (col % 3) * 40), 4, (250, 250, 255), -1)
    night_res = detector.detect_windshield_raindrops(night_frame)
    assert night_res["condition"] == "Clear"


def test_rider_on_scooter_does_not_self_collide_with_own_scooter():
    tracker = MultiObjectTracker(fps=12.0, frame_width=854, frame_height=480)
    collision = CollisionRiskAnalyzer(sensitivity=1.4)

    signals = []
    # Person sitting on top of a moving motorcycle/scooter (overlapping bounding boxes)
    for i in range(6):
        cx = 200 + i * 24
        dets = [
            Detection("motorcycle", 0.88, (cx - 25, 260, cx + 25, 330), "vehicle", "opencv_dnn"),
            Detection("person", 0.85, (cx - 16, 225, cx + 16, 295), "vru", "opencv_dnn"),
        ]
        t_sec = i / 12.0
        tracks = tracker.update(dets, frame_idx=i, timestamp_sec=t_sec)
        signals.extend(collision.analyze(tracks, dets, i, t_sec, 854, 480))

    assert not any(s.event_type == "Pedestrian Hazard" for s in signals)


def test_animal_standing_in_center_lane_triggers_animal_hazard():
    tracker = MultiObjectTracker(fps=12.0, frame_width=854, frame_height=480)
    collision = CollisionRiskAnalyzer(sensitivity=1.0)

    signals = []
    # Dog standing in the center ego travel lane
    for i in range(6):
        dets = [
            Detection("dog", 0.84, (400, 240, 455, 310), "vru", "opencv_dnn"),
        ]
        t_sec = i / 12.0
        tracks = tracker.update(dets, frame_idx=i, timestamp_sec=t_sec)
        signals.extend(collision.analyze(tracks, dets, i, t_sec, 854, 480))

    assert any(s.event_type == "Animal Hazard" for s in signals)
