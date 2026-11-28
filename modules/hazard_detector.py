"""Road Hazard Detection Module - Detects hazards from images/video.

Uses OpenCV DNN with YOLO or falls back to simulation mode.
"""
import time
import threading
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime
from pathlib import Path

from config.settings import get_settings
from core.schemas import (
    HazardSignal, HazardType, BoundingBox, SignalSource
)


# Try to import OpenCV
try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# COCO class names (for YOLO)
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
]

# Map COCO classes to our hazard types
COCO_TO_HAZARD = {
    "person": HazardType.PERSON,
    "bicycle": HazardType.BICYCLE,
    "car": HazardType.CAR,
    "motorcycle": HazardType.MOTORCYCLE,
    "bus": HazardType.BUS,
    "truck": HazardType.TRUCK,
    "traffic light": HazardType.TRAFFIC_LIGHT,
    "stop sign": HazardType.STOP_SIGN,
}


class HazardDetector:
    """Road hazard detection using object detection."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings().hazard_detection
        self.net = None
        self.classes = COCO_CLASSES
        self.model_loaded = False
        self.demo_mode = False
        self.demo_frame_count = 0

        # Try to load model
        self._load_model()

    def _load_model(self) -> bool:
        """Load YOLO model via OpenCV DNN."""
        if not CV2_AVAILABLE:
            return False

        # Try to find model files
        model_dir = Path("models")
        possible_configs = [
            model_dir / "yolov4-tiny.cfg",
            model_dir / "yolov3-tiny.cfg",
            model_dir / "yolov4.cfg",
            model_dir / "yolov3.cfg",
        ]
        possible_weights = [
            model_dir / "yolov4-tiny.weights",
            model_dir / "yolov3-tiny.weights",
            model_dir / "yolov4.weights",
            model_dir / "yolov3.weights",
        ]

        config_path = None
        weights_path = None

        for c in possible_configs:
            if c.exists():
                config_path = c
                break

        for w in possible_weights:
            if w.exists():
                weights_path = w
                break

        if config_path and weights_path:
            try:
                self.net = cv2.dnn.readNetFromDarknet(str(config_path), str(weights_path))
                # Use CPU (OpenCV DNN defaults to CPU)
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self.model_loaded = True
                print(f"Loaded YOLO model: {config_path.name}")
                return True
            except Exception as e:
                print(f"Failed to load YOLO model: {e}")

        # Try ONNX model
        onnx_paths = [
            model_dir / "yolov5n.onnx",
            model_dir / "yolov8n.onnx",
        ]
        for onnx_path in onnx_paths:
            if onnx_path.exists():
                try:
                    self.net = cv2.dnn.readNetFromONNX(str(onnx_path))
                    self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    self.model_loaded = True
                    print(f"Loaded ONNX model: {onnx_path.name}")
                    return True
                except Exception as e:
                    print(f"Failed to load ONNX model: {e}")

        print("No YOLO model found. Using simulation mode.")
        return False

    def detect_from_image(self, image) -> List[HazardSignal]:
        """Detect hazards from a single image (numpy array or path)."""
        if isinstance(image, str):
            if not CV2_AVAILABLE:
                return self._get_simulated_detections()
            image = cv2.imread(image)
            if image is None:
                return []

        if not self.model_loaded:
            return self._get_simulated_detections()

        return self._run_detection(image)

    def detect_from_frame(self, frame) -> List[HazardSignal]:
        """Detect hazards from a video frame."""
        if not self.model_loaded:
            return self._get_simulated_detections()

        return self._run_detection(frame)

    def _run_detection(self, frame) -> List[HazardSignal]:
        """Run YOLO detection on frame."""
        if not CV2_AVAILABLE or self.net is None:
            return self._get_simulated_detections()

        h, w = frame.shape[:2]

        # Create blob
        blob = cv2.dnn.blobFromImage(
            frame,
            1/255.0,
            self.settings.input_size,
            swapRB=True,
            crop=False
        )

        self.net.setInput(blob)

        # Get output layer names
        layer_names = self.net.getLayerNames()
        output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]

        # Forward pass
        outputs = self.net.forward(output_layers)

        # Parse detections
        boxes = []
        confidences = []
        class_ids = []

        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > self.settings.confidence_threshold:
                    # YOLO format: center_x, center_y, width, height (normalized)
                    center_x = int(detection[0] * w)
                    center_y = int(detection[1] * h)
                    width = int(detection[2] * w)
                    height = int(detection[3] * h)

                    x = int(center_x - width / 2)
                    y = int(center_y - height / 2)

                    boxes.append([x, y, width, height])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        # Non-maximum suppression
        indices = cv2.dnn.NMSBoxes(
            boxes, confidences,
            self.settings.confidence_threshold,
            self.settings.nms_threshold
        )

        hazards = []
        if len(indices) > 0:
            for i in indices.flatten():
                class_name = self.classes[class_ids[i]]
                if class_name not in COCO_TO_HAZARD:
                    continue

                hazard_type = COCO_TO_HAZARD[class_name]
                confidence = confidences[i]
                box = boxes[i]

                # Create normalized bounding box
                bbox = BoundingBox(
                    x=(box[0] + box[2]/2) / w,
                    y=(box[1] + box[3]/2) / h,
                    width=box[2] / w,
                    height=box[3] / h,
                    confidence=confidence,
                )

                # Get base severity from settings
                base_severity = self.settings.hazard_severity.get(class_name, 50)

                # Adjust severity by confidence
                severity = base_severity * confidence

                # Estimate distance (rough approximation based on bounding box size)
                # Larger box = closer
                box_area = box[2] * box[3]
                frame_area = w * h
                relative_size = box_area / frame_area

                # Very rough distance estimate
                if relative_size > 0.1:
                    distance = 5 + (0.1 / relative_size) * 20
                else:
                    distance = 50

                hazard = HazardSignal(
                    hazard_type=hazard_type,
                    severity=min(100, severity),
                    confidence=confidence,
                    bbox=bbox,
                    distance_estimate_m=distance,
                    simulated=False,
                    is_vulnerable_road_user=hazard_type in (
                        HazardType.PERSON, HazardType.BICYCLE, HazardType.MOTORCYCLE
                    ),
                    is_static=hazard_type in (HazardType.POTHOLE, HazardType.DEBRIS, HazardType.CONSTRUCTION),
                )
                hazards.append(hazard)

        return hazards

    def _get_simulated_detections(self) -> List[HazardSignal]:
        """Generate simulated hazard detections for demo."""
        self.demo_frame_count += 1

        # Simulate different hazard scenarios
        cycle = self.demo_frame_count % 200

        hazards = []

        if cycle < 50:
            # No hazards
            pass
        elif cycle < 100:
            # Pedestrian crossing
            hazards.append(HazardSignal(
                hazard_type=HazardType.PERSON,
                severity=85,
                confidence=0.92,
                bbox=BoundingBox(x=0.5, y=0.6, width=0.15, height=0.3, confidence=0.92),
                distance_estimate_m=15 - (cycle - 50) * 0.3,
                simulated=True,
                is_vulnerable_road_user=True,
                time_to_collision_s=3.5 if cycle > 70 else None,
            ))
        elif cycle < 150:
            # Vehicle braking ahead
            hazards.append(HazardSignal(
                hazard_type=HazardType.CAR,
                severity=60,
                confidence=0.88,
                bbox=BoundingBox(x=0.45, y=0.4, width=0.25, height=0.2, confidence=0.88),
                distance_estimate_m=25,
                relative_velocity_kmh=-10,
                simulated=True,
                is_static=False,
            ))
        else:
            # Multiple hazards
            hazards.append(HazardSignal(
                hazard_type=HazardType.MOTORCYCLE,
                severity=70,
                confidence=0.85,
                bbox=BoundingBox(x=0.3, y=0.55, width=0.1, height=0.15, confidence=0.85),
                distance_estimate_m=20,
                simulated=True,
                is_vulnerable_road_user=True,
            ))
            hazards.append(HazardSignal(
                hazard_type=HazardType.POTHOLE,
                severity=75,
                confidence=0.78,
                bbox=BoundingBox(x=0.7, y=0.65, width=0.12, height=0.08, confidence=0.78),
                distance_estimate_m=10,
                simulated=True,
                is_static=True,
            ))

        return hazards

    def enable_demo_mode(self, enabled: bool = True) -> None:
        """Enable/disable demo simulation mode."""
        self.demo_mode = enabled
        self.demo_frame_count = 0

    def draw_detections(self, frame, hazards: List[HazardSignal]) -> Any:
        """Draw detection bounding boxes on frame."""
        if not CV2_AVAILABLE:
            return frame

        annotated = frame.copy()
        h, w = annotated.shape[:2]

        for hazard in hazards:
            if hazard.bbox is None:
                continue

            # Convert normalized bbox to pixel coordinates
            x1 = int((hazard.bbox.x - hazard.bbox.width/2) * w)
            y1 = int((hazard.bbox.y - hazard.bbox.height/2) * h)
            x2 = int((hazard.bbox.x + hazard.bbox.width/2) * w)
            y2 = int((hazard.bbox.y + hazard.bbox.height/2) * h)

            # Color based on severity and simulation
            if hazard.simulated:
                color = (255, 255, 0)  # Cyan for simulated
                thickness = 2
                line_type = cv2.LINE_AA
            elif hazard.severity >= 80:
                color = (0, 0, 255)  # Red for critical
                thickness = 3
                line_type = cv2.LINE_AA
            elif hazard.severity >= 60:
                color = (0, 165, 255)  # Orange for high
                thickness = 2
                line_type = cv2.LINE_AA
            else:
                color = (0, 255, 255)  # Yellow for moderate
                thickness = 2
                line_type = cv2.LINE_AA

            # Draw bounding box
            if hazard.simulated:
                # Dashed line for simulated
                self._draw_dashed_rect(annotated, (x1, y1), (x2, y2), color, thickness)
            else:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness, line_type)

            # Label
            label = f"{hazard.hazard_type.value.replace('_', ' ').title()}"
            if hazard.simulated:
                label += " [SIM]"
            label += f" {hazard.confidence:.0%}"

            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(
                annotated,
                (x1, y1 - label_size[1] - 5),
                (x1 + label_size[0], y1),
                color, -1
            )
            cv2.putText(
                annotated, label, (x1, y1 - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
            )

            # Distance info
            if hazard.distance_estimate_m:
                dist_text = f"{hazard.distance_estimate_m:.0f}m"
                cv2.putText(
                    annotated, dist_text, (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
                )

        return annotated

    def _draw_dashed_rect(self, img, pt1, pt2, color, thickness):
        """Draw a dashed rectangle."""
        x1, y1 = pt1
        x2, y2 = pt2
        dash_length = 10
        gap_length = 5

        # Top and bottom
        for x in range(x1, x2, dash_length + gap_length):
            cv2.line(img, (x, y1), (min(x + dash_length, x2), y1), color, thickness)
            cv2.line(img, (x, y2), (min(x + dash_length, x2), y2), color, thickness)

        # Left and right
        for y in range(y1, y2, dash_length + gap_length):
            cv2.line(img, (x1, y), (x1, min(y + dash_length, y2)), color, thickness)
            cv2.line(img, (x2, y), (x2, min(y + dash_length, y2)), color, thickness)


def create_hazard_detector() -> HazardDetector:
    """Create a HazardDetector instance."""
    return HazardDetector()