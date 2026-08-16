"""
Step 3b: the "before" side of the before/after comparison.

A traditional fixed-timer controller: every lane gets the same green
duration, round-robin, completely ignoring vehicle count/speed/emergencies.
Run on the exact same observation stream as the adaptive engine so the
comparison is apples-to-apples.

METRIC: vehicle-seconds of waiting
--------------------------------------------------------
At every tick, for every lane that is NOT currently green, we add
`vehicle_count * dt` to a running total. This is a simplified version of the
"time wasted waiting at red" metric used in traffic-signal-optimization
literature (e.g. arXiv:1912.07134) -- lower total = less aggregate queuing.

Summing this separately for the adaptive engine and the fixed-timer baseline
over the same simulated/recorded traffic gives a direct, explainable
% improvement number for the pitch.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from traffic_core.models import LaneObservation, SignalDecision


@dataclass
class FixedTimerConfig:
    green_seconds: int = 20  # equal green time for every lane, no matter what


class FixedTimerBaseline:
    """Deliberately dumb: cycles lanes in fixed order for a fixed duration."""

    def __init__(self, lane_ids: List[int], config: FixedTimerConfig = None):
        self.cfg = config or FixedTimerConfig()
        self.lane_ids = lane_ids
        self._order_idx = 0
        self.current_lane: Optional[int] = None
        self.current_green_until: float = 0.0

    def is_mid_cycle(self, now: float) -> bool:
        return self.current_lane is not None and now < self.current_green_until

    def decide(self, now: float) -> Optional[SignalDecision]:
        if self.is_mid_cycle(now):
            return None
        chosen = self.lane_ids[self._order_idx % len(self.lane_ids)]
        self._order_idx += 1
        self.current_lane = chosen
        self.current_green_until = now + self.cfg.green_seconds
        return SignalDecision(
            lane_id=chosen,
            green_seconds=self.cfg.green_seconds,
            reason=f"Lane {chosen}: {self.cfg.green_seconds}s — fixed round-robin timer (baseline).",
        )


def accumulate_wait_seconds(observations: List[LaneObservation], green_lane_id: Optional[int], dt: float) -> float:
    """Vehicle-seconds of queuing added in one tick of length `dt`: every
    lane that is red contributes its current vehicle_count * dt."""
    return sum(obs.vehicle_count * dt for obs in observations if obs.lane_id != green_lane_id)


class WaitTimeTracker:
    """Small running-total helper so the dashboard can show a live-updating
    'total vehicle-seconds wasted' number for both engines side by side."""

    def __init__(self):
        self.total_adaptive: float = 0.0
        self.total_fixed: float = 0.0

    def tick(self, observations: List[LaneObservation], adaptive_green_lane: Optional[int],
              fixed_green_lane: Optional[int], dt: float) -> None:
        self.total_adaptive += accumulate_wait_seconds(observations, adaptive_green_lane, dt)
        self.total_fixed += accumulate_wait_seconds(observations, fixed_green_lane, dt)

    @property
    def improvement_pct(self) -> float:
        if self.total_fixed <= 0:
            return 0.0
        return 100.0 * (self.total_fixed - self.total_adaptive) / self.total_fixed
