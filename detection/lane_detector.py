"""
Step 1 + 2: vehicle detection, per-lane counting, and speed estimation.

This is the piece that turns a raw video (file or webcam) into the
`LaneObservation` objects the signal-logic engine and dashboard already
consume (see traffic_core/models.py and README_INTEGRATION.md at the repo
root -- read that file first, it's the contract this script has to satisfy).

WHAT THIS FILE DOES, IN PLAIN LANGUAGE
----------------------------------------
1. Loads a pretrained YOLOv8 model (no training needed -- it already knows
   what a car/bus/truck/motorcycle looks like from the COCO dataset).
2. For every video frame, asks YOLOv8 to both detect vehicles AND track them
   across frames (this second part is ByteTrack, bundled inside ultralytics
   -- it assigns a stable ID to each vehicle so we can tell "car #17 in this
   frame" is the same car as "car #17 two frames ago", which is what lets us
   measure speed).
3. You draw 4 lane regions (polygons) once, by hand, to match your camera's
   view of the intersection. Every detected vehicle's center point is
   checked against these polygons to decide which lane it's "in".
4. Speed per vehicle = how many pixels its center moved between frames,
   converted to real-world meters using a calibration factor you provide
   (see `calibrate_meters_per_pixel` docstring below), divided by the time
   between frames.
5. Every `dt` seconds of video, this bundles up the current per-lane counts
   (broken down by COCO vehicle class) and per-lane average speed into a
   list of `LaneObservation`s -- exactly what dashboard.py expects.

HOW TO USE IT
----------------------------------------
    python detection/lane_detector.py path/to/intersection.mp4

This runs standalone and just prints per-lane counts/speeds to the console
every second, so you (Sanket) can validate detection + lane assignment +
speed numbers look sane BEFORE wiring it into the Streamlit dashboard.

To wire it into the dashboard, see the `LiveLaneSource` class below --
it has the exact same `step()` / `trigger_emergency()` / `clear_emergency()`
shape as `SyntheticTrafficSource` in traffic_core/simulator.py, so swapping
it in is a one-line change in dashboard.py (see README_INTEGRATION.md).
"""

import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Make the sibling traffic_core package importable when this file is run
# directly (`python detection/lane_detector.py ...`) instead of as part of
# an installed package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from traffic_core.models import LaneObservation  # noqa: E402

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover - guidance for first-time setup
    raise SystemExit(
        "ultralytics is not installed. Run:\n    pip install ultralytics\n"
        f"(original error: {exc})"
    )

# COCO class IDs (fixed by the pretrained weights) that count as "vehicles".
# We intentionally ignore everything else (person, traffic light, dog, ...).
VEHICLE_CLASS_IDS = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Default 4-lane ROI polygons, in pixel coordinates, for a 1280x720 frame
# laid out like a "+" intersection viewed from above/an elevated camera:
# lane 1 = coming from the left, lane 2 = from the top, lane 3 = from the
# right, lane 4 = from the bottom. THESE ARE PLACEHOLDERS -- replace them
# with polygons that match your actual camera angle; see `pick_lane_rois.py`
# note at the bottom of this file for how to find good coordinates quickly.
DEFAULT_LANE_POLYGONS: Dict[int, List[Tuple[int, int]]] = {
    1: [(0, 260), (560, 260), (560, 460), (0, 460)],        # left lane, entering rightward
    2: [(560, 0), (760, 0), (760, 260), (560, 260)],          # top lane, entering downward
    3: [(760, 260), (1280, 260), (1280, 460), (760, 460)],   # right lane, entering leftward
    4: [(560, 460), (760, 460), (760, 720), (560, 720)],      # bottom lane, entering upward
}


def calibrate_meters_per_pixel(pixel_distance: float, real_world_meters: float) -> float:
    """
    Simple calibration: pick two points in your camera frame whose real-world
    distance you know (e.g. the painted lane-width markings, usually ~3m in
    India, or two points spaced a known distance apart on the road), measure
    the pixel distance between them in the image, and pass both in here.

    meters_per_pixel = real_world_meters / pixel_distance

    Multiply any pixel displacement by this factor to get meters. This is a
    flat/linear approximation -- it assumes the road is roughly perpendicular
    to the camera and ignores perspective distortion (objects further from
    the camera appear to move fewer pixels for the same real distance). For
    a hackathon demo this is an accepted simplification; call it out
    explicitly as a known limitation in the write-up.
    """
    if pixel_distance <= 0:
        raise ValueError("pixel_distance must be > 0")
    return real_world_meters / pixel_distance


def _point_in_lane(x: float, y: float, lane_polygons: Dict[int, List[Tuple[int, int]]]) -> Optional[int]:
    """Which lane polygon (if any) contains this pixel point."""
    for lane_id, polygon in lane_polygons.items():
        contour = np.array(polygon, dtype=np.int32)
        if cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0:
            return lane_id
    return None


# BGR (OpenCV's native color order, not RGB) -- one distinct color per lane ROI
_LANE_COLORS_BGR = {
    1: (255, 120, 0),    # blue
    2: (0, 210, 255),    # yellow
    3: (255, 0, 220),    # magenta
    4: (0, 200, 0),      # green
}
_UNCOUNTED_BOX_COLOR = (140, 140, 140)  # gray -- detected, but outside every lane ROI
_EMERGENCY_COLOR = (0, 0, 255)          # red


def _draw_annotations(
    frame: "np.ndarray",
    lane_polygons: Dict[int, List[Tuple[int, int]]],
    boxes: List[Tuple[float, float, float, float, Optional[int], Optional[str]]],
    emergency_lane: Optional[int],
) -> "np.ndarray":
    """Draws the 4 lane ROI outlines and every detection box onto a COPY of
    the frame -- this is the actual visual proof of what the pipeline is
    doing, not just the numbers it produces. Never mutates the input frame
    (OpenCV reuses frame buffers internally; drawing on the original could
    corrupt what the next read() call hands back)."""
    annotated = frame.copy()

    # lane ROI outlines + labels, drawn first so detection boxes sit on top
    for lane_id, polygon in lane_polygons.items():
        color = _EMERGENCY_COLOR if lane_id == emergency_lane else _LANE_COLORS_BGR.get(lane_id, (200, 200, 200))
        pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        thickness = 4 if lane_id == emergency_lane else 2
        cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=thickness)
        label_pt = polygon[0]
        label = f"Lane {lane_id}" + (" - EMERGENCY" if lane_id == emergency_lane else "")
        cv2.putText(annotated, label, (label_pt[0] + 6, label_pt[1] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    # every detection box, colored by which lane it counted toward (or gray if none)
    for x1, y1, x2, y2, lane_id, cls_name in boxes:
        color = _LANE_COLORS_BGR.get(lane_id, _UNCOUNTED_BOX_COLOR) if lane_id else _UNCOUNTED_BOX_COLOR
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(annotated, p1, p2, color, 2)
        label = cls_name or "?"
        cv2.putText(annotated, label, (p1[0], max(0, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    return annotated


class LiveLaneSource:
    """Drop-in replacement for SyntheticTrafficSource (traffic_core/simulator.py)
    backed by a real video file or webcam index, using YOLOv8 + ByteTrack.

    Matches the interface the dashboard already calls:
        step(dt) -> List[LaneObservation]
        trigger_emergency(lane_id) / clear_emergency()   (still manual for the demo)
    """

    def __init__(
        self,
        video_source,                      # path string, or 0/1/... for a webcam
        lane_polygons: Dict[int, List[Tuple[int, int]]] = None,
        meters_per_pixel: float = 0.05,    # placeholder -- replace via calibrate_meters_per_pixel()
        model_path: str = "yolov8n.pt",    # "n" = nano: smallest/fastest, plenty for a demo, CPU-friendly
        conf_threshold: float = 0.2,       # lower than YOLO's usual 0.25-0.35 default: vehicles are
                                            # small from an elevated/aerial angle, so we trade a few more
                                            # false positives for recall we'd otherwise lose entirely
        imgsz: int = 1280,                 # IMPORTANT: YOLO's default imgsz=640 downsamples an elevated
                                            # traffic-camera frame enough that small/distant vehicles
                                            # vanish before inference even runs -- measured on our own
                                            # sample footage: imgsz=640 -> 0 detections, imgsz=1280 -> real
                                            # detections appear. Always keep this at 1280+ for this use case.
    ):
        self.lane_polygons = lane_polygons or DEFAULT_LANE_POLYGONS
        self.meters_per_pixel = meters_per_pixel
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz

        self.model = YOLO(model_path)  # downloads pretrained COCO weights on first run
        self.cap = cv2.VideoCapture(video_source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {video_source}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        # track_id -> (last_x_px, last_y_px, last_seen_t)
        self._last_position: Dict[int, Tuple[float, float, float]] = {}
        self.t = 0.0
        self._emergency_lane: Optional[int] = None
        # last processed frame, with lane ROIs + detection boxes drawn on it (BGR,
        # OpenCV's native order) -- this is what lets the dashboard actually SHOW
        # the video being detected, not just the numbers that come out of it.
        self.last_annotated_frame = None

    def trigger_emergency(self, lane_id: int) -> None:
        self._emergency_lane = lane_id

    def clear_emergency(self) -> None:
        self._emergency_lane = None

    def step(self, dt: float = 1.0) -> List[LaneObservation]:
        """Advance through roughly `dt` seconds of video, tracking vehicles
        frame by frame, and return one LaneObservation per lane summarizing
        that window."""
        frames_to_read = max(1, round(self.fps * dt))

        # speed is legitimately averaged across every frame in this window, but
        # counts (vehicle_count and its class breakdown) must both come from the
        # SAME single frame -- the last one processed -- or they go inconsistent
        # with each other (e.g. a class breakdown summed across ~24 frames next
        # to a vehicle_count from only the final frame).
        speed_samples: Dict[int, List[float]] = {lid: [] for lid in self.lane_polygons}
        last_frame_lane_counts: Dict[int, int] = {lid: 0 for lid in self.lane_polygons}
        last_frame_class_counts: Dict[int, Dict[str, int]] = {lid: {} for lid in self.lane_polygons}
        last_raw_frame = None
        last_frame_boxes: List[Tuple[float, float, float, float, Optional[int], Optional[str]]] = []

        for _ in range(frames_to_read):
            ok, frame = self.cap.read()
            if not ok:
                # video ended -- loop back to the start so a short demo clip
                # can run continuously during the live pitch
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
                if not ok:
                    break

            self.t += 1.0 / self.fps

            # model.track (not model.predict) is what enables ByteTrack:
            # persist=True keeps the tracker's internal state between calls
            # so IDs stay consistent frame-to-frame instead of resetting.
            # tracker='bytetrack.yaml' MUST be passed explicitly -- verified against
            # this codebase's ultralytics 8.4.120: omitting it silently returns
            # boxes.id=None / is_track=False on every frame (detections still work,
            # but every vehicle looks "untracked", so lane counts came back zero
            # everywhere this file's counting logic gates on id being present).
            results = self.model.track(
                frame, persist=True, conf=self.conf_threshold, imgsz=self.imgsz,
                classes=list(VEHICLE_CLASS_IDS.keys()), tracker="bytetrack.yaml", verbose=False,
            )[0]

            frame_lane_counts = {lid: 0 for lid in self.lane_polygons}
            frame_class_counts: Dict[int, Dict[str, int]] = {lid: defaultdict(int) for lid in self.lane_polygons}
            frame_boxes: List[Tuple[float, float, float, float, Optional[int], Optional[str]]] = []

            if results.boxes is not None and results.boxes.id is not None:
                boxes = results.boxes.xyxy.cpu().numpy()
                track_ids = results.boxes.id.cpu().numpy().astype(int)
                cls_ids = results.boxes.cls.cpu().numpy().astype(int)

                for (x1, y1, x2, y2), track_id, cls_id in zip(boxes, track_ids, cls_ids):
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0  # detection center point
                    lane_id = _point_in_lane(cx, cy, self.lane_polygons)
                    cls_name = VEHICLE_CLASS_IDS.get(int(cls_id))
                    # keep every detection for drawing (even ones outside all lane
                    # ROIs) so the frame shows the whole truth of what YOLO found,
                    # not just what got counted
                    frame_boxes.append((float(x1), float(y1), float(x2), float(y2), lane_id, cls_name))

                    if lane_id is None:
                        continue  # vehicle detected but not inside any lane ROI -- not counted

                    if cls_name:
                        frame_class_counts[lane_id][cls_name] += 1
                    frame_lane_counts[lane_id] += 1

                    # speed: pixel displacement since we last saw this track_id.
                    # This IS meant to accumulate across the whole window -- more
                    # samples makes for a more stable average speed per lane.
                    prev = self._last_position.get(int(track_id))
                    if prev is not None:
                        px, py, pt = prev
                        dt_frame = self.t - pt
                        if dt_frame > 0:
                            pixel_dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
                            meters = pixel_dist * self.meters_per_pixel
                            speed_mps = meters / dt_frame
                            speed_samples[lane_id].append(speed_mps * 3.6)  # -> km/h
                    self._last_position[int(track_id)] = (cx, cy, self.t)

            # overwrite (not accumulate) every frame -- we only want the LAST
            # frame's snapshot for counts/drawing, kept consistent with each other
            last_frame_lane_counts = frame_lane_counts
            last_frame_class_counts = {lid: dict(counts) for lid, counts in frame_class_counts.items()}
            last_raw_frame = frame
            last_frame_boxes = frame_boxes

        observations = []
        for lane_id in self.lane_polygons:
            speeds = speed_samples[lane_id]
            avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
            observations.append(LaneObservation(
                lane_id=lane_id,
                vehicle_count=last_frame_lane_counts.get(lane_id, 0),
                class_counts=last_frame_class_counts.get(lane_id, {}),
                avg_speed_kmph=round(avg_speed, 1),
                emergency_present=(lane_id == self._emergency_lane),
                timestamp=round(self.t, 1),
            ))

        if last_raw_frame is not None:
            self.last_annotated_frame = _draw_annotations(
                last_raw_frame, self.lane_polygons, last_frame_boxes, self._emergency_lane
            )
        return observations

    def release(self) -> None:
        self.cap.release()


def _run_cli(video_path: str) -> None:
    """Standalone smoke-test: run detection on a video file and print
    per-lane counts/speeds to the console once a second, so results can be
    sanity-checked before wiring this into the dashboard."""
    source = LiveLaneSource(video_path)
    print(f"Opened {video_path!r} at ~{source.fps:.1f} fps. Press Ctrl+C to stop.\n")
    try:
        while True:
            obs_list = source.step(dt=1.0)
            line = " | ".join(
                f"Lane {o.lane_id}: {o.vehicle_count} veh, {o.avg_speed_kmph:.0f} km/h"
                for o in obs_list
            )
            print(f"t={source.t:6.1f}s  {line}")
    except KeyboardInterrupt:
        pass
    finally:
        source.release()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detection/lane_detector.py <path_to_video_or_webcam_index>")
        sys.exit(1)
    arg = sys.argv[1]
    video_arg = int(arg) if arg.isdigit() else arg
    _run_cli(video_arg)
