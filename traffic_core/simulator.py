"""
Synthetic traffic generator -- lets the dashboard and signal logic be built,
tested, and demoed WITHOUT waiting on Sanket's YOLOv8/ByteTrack pipeline.

Once his detection script is ready, it just needs to produce the same
`LaneObservation` shape (see models.py / README_INTEGRATION.md) each cycle,
and it drops in as a straight replacement for `SyntheticTrafficSource` in
dashboard.py -- no other code changes needed.

Also doubles as the reliable fallback demo if the live camera/video feed
misbehaves on stage.
"""

import math
import random
from typing import Dict, List

from traffic_core.models import LaneObservation

VEHICLE_CLASSES = ["motorcycle", "car", "bus", "truck"]


class SyntheticTrafficSource:
    def __init__(self, lane_ids: List[int], seed: int = 42):
        self.lane_ids = lane_ids
        self.rng = random.Random(seed)
        self.t = 0.0
        # each lane gets its own base load + phase offset so lanes don't all
        # peak at the same time -- more realistic and more interesting demo
        self._base_load = {lid: self.rng.uniform(4, 10) for lid in lane_ids}
        self._phase = {lid: self.rng.uniform(0, math.pi * 2) for lid in lane_ids}
        self._emergency_lane: int = None  # set externally by the dashboard's manual trigger

    def trigger_emergency(self, lane_id: int) -> None:
        self._emergency_lane = lane_id

    def clear_emergency(self) -> None:
        self._emergency_lane = None

    def step(self, dt: float = 1.0) -> List[LaneObservation]:
        """Advance simulated time by dt seconds and return one observation per lane."""
        self.t += dt
        observations = []
        for lid in self.lane_ids:
            # a slow sine wave gives each lane a "rush" period, plus noise
            wave = 1.0 + 0.6 * math.sin(self.t / 30.0 + self._phase[lid])
            count = max(0, int(self._base_load[lid] * wave + self.rng.uniform(-2, 2)))

            # rough real-world pattern: denser lane -> slower average speed
            speed = max(4.0, 32.0 - count * 1.3 + self.rng.uniform(-3, 3))

            class_counts: Dict[str, int] = {c: 0 for c in VEHICLE_CLASSES}
            remaining = count
            for c, share in zip(VEHICLE_CLASSES, [0.45, 0.40, 0.08, 0.07]):  # rough Indian mixed-traffic split
                n = int(round(count * share))
                n = min(n, remaining)
                class_counts[c] = n
                remaining -= n
            if remaining > 0:
                class_counts["car"] += remaining

            observations.append(LaneObservation(
                lane_id=lid,
                vehicle_count=count,
                class_counts=class_counts,
                avg_speed_kmph=round(speed, 1),
                emergency_present=(lid == self._emergency_lane),
                timestamp=self.t,
            ))
        return observations
