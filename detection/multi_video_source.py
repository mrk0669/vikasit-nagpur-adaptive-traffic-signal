"""
One independent video feed PER LANE (not one video split into 4 ROI
regions, like LiveLaneSource) -- this is what a real deployment with 4
separate lane cameras (or, for tonight's demo, 4 separately-uploaded clips)
looks like. Each lane's whole frame IS that lane, so there's no ROI/polygon
step -- every detected vehicle in a lane's frame counts toward that lane.

Reuses the exact same detection recipe already proven in lane_detector.py
(YOLOv8 .track() with tracker='bytetrack.yaml', imgsz=1280) and produces the
same LaneObservation shape everything else in the project already consumes
-- the signal-timing engine, dashboard patterns, etc. don't need to know or
care whether counts came from one multi-ROI video or four independent ones.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from traffic_core.models import LaneObservation
from detection.lane_detector import VEHICLE_CLASS_IDS, _LANE_COLORS_BGR

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit(f"ultralytics is not installed. Run:\n    pip install ultralytics\n({exc})")


def _draw_lane_frame(frame: "np.ndarray", boxes, lane_id: int, label: str) -> "np.ndarray":
    """Draws detection boxes + a lane label onto a copy of this lane's own
    frame -- no ROI polygon needed since the whole frame belongs to this lane."""
    annotated = frame.copy()
    color = _LANE_COLORS_BGR.get(lane_id, (0, 200, 0))
    for x1, y1, x2, y2, cls_name in boxes:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(annotated, p1, p2, color, 2)
        cv2.putText(annotated, cls_name or "?", (p1[0], max(0, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.putText(annotated, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return annotated


class MultiVideoLaneSource:
    """4 (or more) independent video feeds, one per lane. Same interface
    shape as LiveLaneSource: step(dt) -> List[LaneObservation],
    trigger_emergency(lane_id) / clear_emergency() -- so it's a drop-in
    swap wherever a lane-observation source is expected."""

    def __init__(
        self,
        lane_videos: Dict[int, str],
        lane_labels: Optional[Dict[int, str]] = None,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.25,
        imgsz: int = 1280,
        meters_per_pixel: float = 0.05,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.meters_per_pixel = meters_per_pixel
        self.lane_labels = lane_labels or {lid: f"Lane {lid}" for lid in lane_videos}

        self.caps: Dict[int, cv2.VideoCapture] = {}
        self.fps: Dict[int, float] = {}
        for lane_id, path in lane_videos.items():
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video for lane {lane_id}: {path}")
            self.caps[lane_id] = cap
            self.fps[lane_id] = cap.get(cv2.CAP_PROP_FPS) or 25.0

        self._last_position: Dict[Tuple[int, int], Tuple[float, float, float]] = {}  # (lane_id, track_id) -> (x,y,t)
        self.t = 0.0
        self._emergency_lane: Optional[int] = None
        self.last_annotated_frames: Dict[int, "np.ndarray"] = {}

    def trigger_emergency(self, lane_id: int) -> None:
        self._emergency_lane = lane_id

    def clear_emergency(self) -> None:
        self._emergency_lane = None

    def replace_lane_video(self, lane_id: int, path: str) -> None:
        """Swap a lane's video source live (e.g. after an on-the-spot
        upload during the demo) without rebuilding the whole source."""
        if lane_id in self.caps:
            self.caps[lane_id].release()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for lane {lane_id}: {path}")
        self.caps[lane_id] = cap
        self.fps[lane_id] = cap.get(cv2.CAP_PROP_FPS) or 25.0

    def step(self, dt: float = 1.0) -> List[LaneObservation]:
        observations = []
        for lane_id, cap in self.caps.items():
            frames_to_read = max(1, round(self.fps[lane_id] * dt))
            speed_samples: List[float] = []
            last_count = 0
            last_classes: Dict[str, int] = {}
            last_frame = None
            last_boxes = []

            for _ in range(frames_to_read):
                ok, frame = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop -- keeps a short clip running through the whole demo
                    ok, frame = cap.read()
                    if not ok:
                        break

                self.t += 1.0 / self.fps[lane_id]

                results = self.model.track(
                    frame, persist=True, conf=self.conf_threshold, imgsz=self.imgsz,
                    classes=list(VEHICLE_CLASS_IDS.keys()), tracker="bytetrack.yaml", verbose=False,
                )[0]

                count = 0
                classes: Dict[str, int] = defaultdict(int)
                boxes_draw = []
                if results.boxes is not None and results.boxes.id is not None:
                    boxes = results.boxes.xyxy.cpu().numpy()
                    track_ids = results.boxes.id.cpu().numpy().astype(int)
                    cls_ids = results.boxes.cls.cpu().numpy().astype(int)
                    for (x1, y1, x2, y2), track_id, cls_id in zip(boxes, track_ids, cls_ids):
                        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                        cls_name = VEHICLE_CLASS_IDS.get(int(cls_id))
                        if cls_name:
                            classes[cls_name] += 1
                        count += 1
                        boxes_draw.append((x1, y1, x2, y2, cls_name))

                        key = (lane_id, int(track_id))
                        prev = self._last_position.get(key)
                        if prev is not None:
                            px, py, pt = prev
                            dt_frame = self.t - pt
                            if dt_frame > 0:
                                pixel_dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
                                speed_kmh = (pixel_dist * self.meters_per_pixel / dt_frame) * 3.6
                                speed_samples.append(speed_kmh)
                        self._last_position[key] = (cx, cy, self.t)

                last_count = count
                last_classes = dict(classes)
                last_frame = frame
                last_boxes = boxes_draw

            if last_frame is not None:
                self.last_annotated_frames[lane_id] = _draw_lane_frame(
                    last_frame, last_boxes, lane_id, self.lane_labels.get(lane_id, f"Lane {lane_id}")
                )

            avg_speed = sum(speed_samples) / len(speed_samples) if speed_samples else 0.0
            observations.append(LaneObservation(
                lane_id=lane_id,
                vehicle_count=last_count,
                class_counts=last_classes,
                avg_speed_kmph=round(avg_speed, 1),
                emergency_present=(lane_id == self._emergency_lane),
                timestamp=round(self.t, 1),
            ))
        return observations

    def release(self) -> None:
        for cap in self.caps.values():
            cap.release()
