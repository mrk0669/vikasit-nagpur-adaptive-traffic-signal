"""
Shared data contract between the CV pipeline (Sanket: detection + tracking)
and the signal-timing logic / dashboard (Keshav: this package).

WHY THIS FILE EXISTS
---------------------
Sanket's YOLOv8 + ByteTrack code and this signal-logic/dashboard code are being
built in parallel by two people. To integrate them at the end without a painful
merge, we agree up front on exactly one shape of data that flows between them:
one `LaneObservation` per lane, produced once per "update cycle" (every ~1-2s
of video, or every N frames).

Sanket's detection script should end up producing a list of 4 of these
(one per lane) every cycle -- however he generates it internally (frame loop,
ROI polygons, ByteTrack IDs, etc.) is entirely his call. As long as he hands
this dashboard something that matches this shape, it plugs straight in.
"""

from dataclasses import dataclass, field
from typing import Dict

# COCO class names (from YOLOv8 pretrained weights) that count as "vehicles".
# Grouped into the three buckets the pitch talks about:
#   two-wheeler   -> motorcycle, bicycle
#   four-wheeler  -> car
#   heavy/transport -> bus, truck
VEHICLE_CLASS_GROUPS = {
    "motorcycle": "two_wheeler",
    "bicycle": "two_wheeler",
    "car": "four_wheeler",
    "bus": "heavy_transport",
    "truck": "heavy_transport",
}


@dataclass
class LaneObservation:
    """One snapshot of a single lane's traffic state at a point in time.

    lane_id            : 1-4, matches the 4 ROI boxes drawn on the intersection frame.
    vehicle_count      : total vehicles currently sitting in this lane's ROI.
    class_counts       : raw per-COCO-class counts, e.g. {"car": 8, "motorcycle": 3, "bus": 1}.
                          (grouped totals are derived automatically, see `grouped_counts`)
    avg_speed_kmph     : mean estimated speed of tracked vehicles in this lane right now.
    emergency_present  : True if an ambulance/fire-truck is flagged in this lane.
                          For the demo this is set by a manual trigger button in the
                          dashboard, not by a trained classifier (see README_INTEGRATION.md).
    timestamp          : seconds elapsed since the session/video started.
    """
    lane_id: int
    vehicle_count: int
    class_counts: Dict[str, int] = field(default_factory=dict)
    avg_speed_kmph: float = 0.0
    emergency_present: bool = False
    timestamp: float = 0.0

    @property
    def grouped_counts(self) -> Dict[str, int]:
        """Roll raw COCO class counts up into two_wheeler / four_wheeler / heavy_transport."""
        groups = {"two_wheeler": 0, "four_wheeler": 0, "heavy_transport": 0}
        for cls_name, count in self.class_counts.items():
            bucket = VEHICLE_CLASS_GROUPS.get(cls_name)
            if bucket:
                groups[bucket] += count
        return groups


@dataclass
class SignalDecision:
    """Output of the signal-logic engine for one lane in one cycle."""
    lane_id: int
    green_seconds: int
    reason: str              # human-readable one-liner for the dashboard/judges
    is_emergency: bool = False
    congestion_building: bool = False
