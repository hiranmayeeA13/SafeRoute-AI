"""Pretrained AI Object Detection & Road Surface Hazard Detection."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# Standard COCO classes relevant to traffic & road safety (vehicles, humans, animals, infrastructure)
TRAFFIC_COCO_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
}

ALL_COCO_NAMES = [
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
    "toothbrush",
]


@dataclass
class Detection:
    """Single object or road-hazard detection in pixel coordinates."""
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    category: str  # 'vehicle' | 'vru' | 'infrastructure' | 'road_anomaly'
    source: str    # 'yolov8n' | 'opencv_dnn' | 'opencv_road_hazard'


def _classify_category(class_name: str) -> str:
    if class_name in {"person", "bicycle", "cat", "dog", "horse", "sheep", "cow"}:
        return "vru"
    if class_name in {"car", "motorcycle", "bus", "truck"}:
        return "vehicle"
    if class_name in {"traffic light", "stop sign"}:
        return "infrastructure"
    return "road_anomaly"


class RoadObjectDetector:
    """Runs pretrained YOLO object detection plus OpenCV road-surface anomaly checks."""

    def __init__(self, models_dir: Path, conf_threshold: float = 0.40):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.conf_threshold = conf_threshold
        self.yolo_model = None
        self.dnn_net = None
        self.dnn_output_layers: List[str] = []
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=120, varThreshold=36, detectShadows=True
        )
        self._zero_yolo_streak = 0
        self.backend_name = "uninitialized"
        self._load_pretrained_detector()

    def _load_pretrained_detector(self) -> None:
        # 1. Preferred: Ultralytics YOLOv8n pretrained on COCO
        try:
            from ultralytics import YOLO  # type: ignore

            local_pt = self.models_dir / "yolov8n.pt"
            model_target = str(local_pt) if local_pt.exists() else "yolov8n.pt"
            self.yolo_model = YOLO(model_target)
            self.backend_name = "Ultralytics YOLOv8n (COCO Pretrained)"
            return
        except Exception as exc:
            print(f"[ObjectDetector] Ultralytics YOLOv8n unavailable ({exc}); checking OpenCV DNN...")

        # 2. Fallback: OpenCV DNN Darknet / ONNX if local weights exist
        candidates = [
            (self.models_dir / "yolov4-tiny.cfg", self.models_dir / "yolov4-tiny.weights", "OpenCV DNN YOLOv4-tiny"),
            (self.models_dir / "yolov3-tiny.cfg", self.models_dir / "yolov3-tiny.weights", "OpenCV DNN YOLOv3-tiny"),
        ]
        for cfg_path, weights_path, label in candidates:
            if cfg_path.exists() and weights_path.exists():
                try:
                    net = cv2.dnn.readNetFromDarknet(str(cfg_path), str(weights_path))
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    layer_names = net.getLayerNames()
                    out_idx = net.getUnconnectedOutLayers()
                    self.dnn_net = net
                    self.dnn_output_layers = [layer_names[int(i) - 1] for i in out_idx.flatten()]
                    self.backend_name = label
                    return
                except Exception as exc:
                    print(f"[ObjectDetector] Failed loading {label}: {exc}")

        # 3. Last-resort fallback: OpenCV HOG pedestrian + motion/appearance contour detector
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=32, detectShadows=True)
        self.backend_name = "OpenCV HOG + MOG2 Motion Detector (No YOLO weights)"

    def detect(self, frame: np.ndarray, conf_override: Optional[float] = None) -> List[Detection]:
        """Detect traffic participants, vehicles, signs, and road surface hazards in a frame."""
        conf = conf_override if conf_override is not None else self.conf_threshold
        detections: List[Detection] = []

        if self.yolo_model is not None:
            results = self.yolo_model.predict(
                source=frame,
                conf=conf,
                iou=0.45,
                classes=list(TRAFFIC_COCO_CLASSES.keys()),
                verbose=False,
            )
            if results:
                boxes = results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    clss = boxes.cls.cpu().numpy().astype(int)
                    for (x1, y1, x2, y2), score, cls_id in zip(xyxy, confs, clss):
                        name = TRAFFIC_COCO_CLASSES.get(int(cls_id))
                        if not name:
                            continue
                        detections.append(
                            Detection(
                                class_name=name,
                                confidence=round(float(score), 3),
                                bbox=(int(x1), int(y1), int(x2), int(y2)),
                                category=_classify_category(name),
                                source="yolov8n",
                            )
                        )
        elif self.dnn_net is not None:
            rain_preview = self.detect_windshield_raindrops(frame)
            gray_luma = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
            is_night_frame = gray_luma < 65.0
            infer_frame = frame
            if is_night_frame:
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                l_ch, a_ch, b_ch = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
                l_eq = clahe.apply(l_ch)
                infer_frame = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

            eff_conf = min(conf, 0.30) if (rain_preview["condition"] != "Clear" or is_night_frame) else conf
            yolo_dets = self._detect_dnn(infer_frame, eff_conf)
            detections.extend(yolo_dets)
            yolo_vehicles = sum(1 for d in yolo_dets if d.category in {"vehicle", "vru"})
            if yolo_vehicles == 0:
                self._zero_yolo_streak += 1
            else:
                self._zero_yolo_streak = 0
            # Only augment with MOG2 on synthetic uniform-background clips (never when raindrops or rich real-world texture exist)
            if self._zero_yolo_streak >= 6 and rain_preview["raindrop_count"] == 0 and not is_night_frame:
                gray_chk = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                bg_texture = float(cv2.Laplacian(gray_chk, cv2.CV_64F).var())
                if bg_texture < 120.0:
                    detections.extend(self._detect_moving_contours(frame, existing=detections))
        else:
            detections.extend(self._detect_opencv_fallback(frame))

        # Road surface damage / pothole / static road obstruction check in lower-road ROI
        detections.extend(self._detect_road_surface_hazards(frame, detections))
        return detections

    def _detect_dnn(self, frame: np.ndarray, conf: float) -> List[Detection]:
        h, w = frame.shape[:2]
        dnn_size = (416, 416) if os.getenv("RENDER") else (512, 512)
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, dnn_size, swapRB=True, crop=False)
        self.dnn_net.setInput(blob)
        outputs = self.dnn_net.forward(self.dnn_output_layers)

        boxes, confidences, class_ids = [], [], []
        for out in outputs:
            for det in out:
                scores = det[5:]
                cls_id = int(np.argmax(scores))
                score = float(scores[cls_id])
                if score >= conf and cls_id in TRAFFIC_COCO_CLASSES:
                    cx, cy, bw, bh = det[0] * w, det[1] * h, det[2] * w, det[3] * h
                    x1, y1 = int(cx - bw / 2), int(cy - bh / 2)
                    x2, y2 = int(x1 + bw), int(y1 + bh)
                    area_ratio = (max(1.0, bw) * max(1.0, bh)) / max(1.0, float(w * h))
                    # Filter out implausible oversized sky/windshield boxes and pure sky or dashboard-only boxes
                    if area_ratio > 0.45 or y2 < h * 0.22 or y1 > h * 0.86:
                        continue
                    name = TRAFFIC_COCO_CLASSES[cls_id]
                    # Filter out wide horizontal dashboard reflections misclassified as person
                    if name == "person" and bw > bh * 1.6 and y2 > h * 0.88:
                        continue
                    boxes.append([x1, y1, int(bw), int(bh)])
                    confidences.append(score)
                    class_ids.append(cls_id)

        out_dets: List[Detection] = []
        if boxes:
            indices = cv2.dnn.NMSBoxes(boxes, confidences, conf, 0.45)
            for idx in np.array(indices).flatten():
                x, y, bw, bh = boxes[idx]
                name = TRAFFIC_COCO_CLASSES[class_ids[idx]]
                out_dets.append(
                    Detection(
                        class_name=name,
                        confidence=round(confidences[idx], 3),
                        bbox=(max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)),
                        category=_classify_category(name),
                        source="opencv_dnn",
                    )
                )
        return out_dets

    def _detect_moving_contours(
        self, frame: np.ndarray, existing: Optional[List[Detection]] = None
    ) -> List[Detection]:
        h, w = frame.shape[:2]
        out: List[Detection] = []
        existing = existing or []

        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        fg = self.bg_subtractor.apply(gray)
        _, thresh = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cleaned = cv2.dilate(cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2), kernel, iterations=1)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if (w * h * 0.0025) < area < (w * h * 0.35):
                x, y, bw, bh = cv2.boundingRect(cnt)
                aspect = bw / max(1, bh)
                if 0.35 < aspect < 3.4 and y > h * 0.06:
                    gx1, gy1, gx2, gy2 = x, y, x + bw, y + bh
                    overlaps = False
                    for d in existing:
                        dx1, dy1, dx2, dy2 = d.bbox
                        ix1, iy1 = max(gx1, dx1), max(gy1, dy1)
                        ix2, iy2 = min(gx2, dx2), min(gy2, dy2)
                        if ix2 > ix1 and iy2 > iy1:
                            inter = (ix2 - ix1) * (iy2 - iy1)
                            if inter / max(1, bw * bh) > 0.25:
                                overlaps = True
                                break
                    if overlaps:
                        continue
                    cls_name = "truck" if area > (w * h * 0.06) else "car"
                    out.append(
                        Detection(
                            class_name=cls_name,
                            confidence=0.62,
                            bbox=(gx1, gy1, gx2, gy2),
                            category="vehicle",
                            source="opencv_mog2",
                        )
                    )
        return out

    def _detect_opencv_fallback(self, frame: np.ndarray) -> List[Detection]:
        out: List[Detection] = []

        # Pedestrian HOG
        rects, weights = self.hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.08)
        for (x, y, rw, rh), wt in zip(rects, weights):
            conf = float(min(0.95, max(0.35, wt * 0.55)))
            out.append(
                Detection(
                    class_name="person",
                    confidence=round(conf, 3),
                    bbox=(int(x), int(y), int(x + rw), int(y + rh)),
                    category="vru",
                    source="opencv_hog",
                )
            )

        out.extend(self._detect_moving_contours(frame, existing=out))
        return out

    def _detect_road_surface_hazards(
        self, frame: np.ndarray, existing: List[Detection]
    ) -> List[Detection]:
        """Detect localized dark/high-contrast road surface anomalies (potential potholes/debris)
        outside already-detected vehicle/pedestrian bounding boxes."""
        h, w = frame.shape[:2]
        roi_y1 = int(h * 0.52)
        roi_y2 = int(h * 0.94)
        roi_x1 = int(w * 0.14)
        roi_x2 = int(w * 0.86)
        if roi_y2 <= roi_y1 or roi_x2 <= roi_x1:
            return []

        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (9, 9), 0)
        # Local dark depressions compared to surrounding road brightness (strict threshold to ignore lane shadows)
        local_mean = cv2.blur(blur, (51, 51))
        diff = cv2.subtract(local_mean, blur)
        _, mask = cv2.threshold(diff, 48, 255, cv2.THRESH_BINARY)

        # Require strong textural irregularity (cracked/rough surface) to ignore smooth shadows
        edges = cv2.Canny(blur, 80, 180)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        hazards: List[Detection] = []
        min_area = max(900, int((w * h) * 0.0035))
        max_area = int((w * h) * 0.032)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (min_area <= area <= max_area):
                continue
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            aspect = rw / max(1, rh)
            if aspect < 0.5 or aspect > 3.2:
                continue

            edge_density = float(np.mean(edges[ry:ry + rh, rx:rx + rw] > 0))
            if edge_density < 0.14:
                continue

            gx1, gy1 = roi_x1 + rx, roi_y1 + ry
            gx2, gy2 = gx1 + rw, gy1 + rh

            # Skip if overlapping an existing vehicle/person detection
            overlaps_object = False
            for d in existing:
                dx1, dy1, dx2, dy2 = d.bbox
                ix1, iy1 = max(gx1, dx1), max(gy1, dy1)
                ix2, iy2 = min(gx2, dx2), min(gy2, dy2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    if inter / max(1, rw * rh) > 0.25:
                        overlaps_object = True
                        break
            if overlaps_object:
                continue

            conf = float(min(0.86, 0.48 + edge_density * 1.4))
            hazards.append(
                Detection(
                    class_name="road_damage_or_debris",
                    confidence=round(conf, 3),
                    bbox=(gx1, gy1, gx2, gy2),
                    category="road_anomaly",
                    source="opencv_road_hazard",
                )
            )
            if len(hazards) >= 3:
                break

        return hazards

    def detect_windshield_raindrops(
        self, frame: np.ndarray, existing: Optional[List[Detection]] = None
    ) -> Dict[str, Any]:
        """Detect localized refractive raindrop lenses on the windshield ROI using morphological top-hat/black-hat
        filtering and circularity checks (ignores straight edges like wipers, buildings, and lane lines)."""
        h, w = frame.shape[:2]
        y1, y2 = int(h * 0.12), int(h * 0.56)
        x1, x2 = int(w * 0.12), int(w * 0.88)
        if y2 <= y1 or x2 <= x1:
            return {"raindrop_count": 0, "condition": "Clear", "confidence": 0.0}

        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi_lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        roi_median = float(np.median(gray))
        is_night = roi_median < 70.0
        blur = cv2.GaussianBlur(gray, (3, 3), 0)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        tophat = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, kernel)
        blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, kernel)
        combined = cv2.add(tophat, blackhat)

        _, mask = cv2.threshold(combined, 26, 255, cv2.THRESH_BINARY)
        small_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small_k, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(14.0, (w * h) * 0.00003)
        max_area = max(140.0, (w * h) * 0.0022)
        existing = existing or []

        droplet_boxes: List[Tuple[int, int, int, int]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (min_area <= area <= max_area):
                continue
            perim = cv2.arcLength(cnt, True)
            if perim <= 0:
                continue
            circularity = (4.0 * np.pi * area) / (perim * perim)
            if circularity < 0.42:
                continue
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            aspect = rw / max(1, rh)
            if not (0.45 <= aspect <= 2.2):
                continue

            # Reject tree leaves, building clutter, and road-line edges by checking surrounding ring texture
            pad = 8
            py1, py2 = max(0, ry - pad), min(gray.shape[0], ry + rh + pad)
            px1, px2 = max(0, rx - pad), min(gray.shape[1], rx + rw + pad)
            patch = gray[py1:py2, px1:px2]
            if patch.size > 0:
                ring_mask = np.ones(patch.shape, dtype=bool)
                oy1, oy2 = ry - py1, ry - py1 + rh
                ox1, ox2 = rx - px1, rx - px1 + rw
                ring_mask[oy1:oy2, ox1:ox2] = False
                if np.any(ring_mask) and float(np.std(patch[ring_mask])) >= 11.5:
                    continue

            # Reject night-time streetlights / headlights / taillights (bright pinpoints without dark refractive rim)
            if is_night:
                blob_gray = gray[ry:ry + rh, rx:rx + rw]
                blob_top = float(np.mean(tophat[ry:ry + rh, rx:rx + rw])) if tophat[ry:ry + rh, rx:rx + rw].size else 0.0
                blob_blk = float(np.mean(blackhat[ry:ry + rh, rx:rx + rw])) if blackhat[ry:ry + rh, rx:rx + rw].size else 0.0
                if blob_gray.size > 0 and float(np.max(blob_gray)) > 175.0 and blob_blk < blob_top * 0.45:
                    continue

            gx, gy = x1 + rx + rw * 0.5, y1 + ry + rh * 0.5
            inside_obj = any(
                d.bbox[0] <= gx <= d.bbox[2] and d.bbox[1] <= gy <= d.bbox[3]
                for d in existing
            )
            if inside_obj:
                continue
            droplet_boxes.append((x1 + rx, y1 + ry, x1 + rx + rw, y1 + ry + rh))

        droplet_count = len(droplet_boxes)
        light_thresh = 10 if is_night else 4
        heavy_thresh = 20 if is_night else 10
        if droplet_count >= heavy_thresh:
            condition = "Heavy Rain"
            conf = min(0.94, 0.68 + droplet_count * 0.01)
        elif droplet_count >= light_thresh:
            condition = "Light Rain"
            conf = min(0.86, 0.56 + droplet_count * 0.02)
        else:
            condition = "Clear"
            conf = 0.0

        return {
            "raindrop_count": droplet_count,
            "condition": condition,
            "confidence": round(float(conf), 2),
            "droplet_boxes": droplet_boxes[:30],
        }
