"""
Step 3: the adaptive signal-timing engine.

Pure Python, no ML/CV dependency -- this only consumes `LaneObservation`
objects (see models.py) and decides which lane gets green next and for how
long. That means it can be developed and unit-tested completely independently
of Sanket's detection pipeline, using synthetic data from simulator.py.

CORE FORMULA (per lane, when it is picked to go green)
--------------------------------------------------------
green_seconds = clamp(
    BASE_GREEN
    + SECONDS_PER_VEHICLE * vehicle_count
    + (SPEED_BUFFER if avg_speed_kmph >= HIGH_SPEED_KMPH else 0),
    MIN_GREEN, MAX_GREEN
)

- Denser lanes get more time (SECONDS_PER_VEHICLE * count).
- Fast-moving lanes get a flat safety buffer added on top, instead of being
  throttled to a short green: vehicles already moving at speed shouldn't be
  cut off mid-flow, and a fast lane clears more cars per green-second anyway.

WHICH LANE GOES NEXT (priority / starvation prevention)
--------------------------------------------------------
priority_score = W_DENSITY * vehicle_count + W_WAIT * seconds_since_last_green

The lane with the highest score goes next -- BUT if any lane has been skipped
STARVATION_CYCLE_CAP times in a row, it is forced to go next regardless of
score. This guarantees no lane waits forever even if it's consistently the
least crowded one.

EMERGENCY OVERRIDE
--------------------------------------------------------
If any lane reports `emergency_present=True`, it preempts everything: it gets
immediate green for EMERGENCY_GREEN_SECONDS, interrupting whatever was
running, regardless of the priority formula above.

CONGESTION TREND FLAG
--------------------------------------------------------
Each lane keeps a short rolling history of vehicle_count. If the count has
been strictly increasing across the last TREND_WINDOW observations, the lane
is flagged "building congestion" -- surfaced to the dashboard as an early
warning even if that lane isn't the most crowded yet.
"""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional

from traffic_core.models import LaneObservation, SignalDecision


@dataclass
class EngineConfig:
    min_green: int = 10
    max_green: int = 60
    base_green: int = 15
    seconds_per_vehicle: float = 1.5
    high_speed_kmph: float = 25.0
    speed_buffer_seconds: int = 8
    w_density: float = 1.0
    w_wait: float = 0.5
    starvation_cycle_cap: int = 3         # force-pick a lane after being skipped this many times
    trend_window: int = 3                  # how many recent counts to look at for "building congestion"
    emergency_green_seconds: int = 20


class AdaptiveSignalEngine:
    """Stateful engine: call `record()` every tick to keep history warm, and
    `decide()` at the moment a decision is needed (current green expired, or
    an emergency just appeared)."""

    def __init__(self, lane_ids: List[int], config: EngineConfig = None):
        self.cfg = config or EngineConfig()
        self.lane_ids = lane_ids
        self.history: Dict[int, deque] = {lid: deque(maxlen=self.cfg.trend_window) for lid in lane_ids}
        self.wait_since: Dict[int, float] = {lid: 0.0 for lid in lane_ids}
        self.skip_streak: Dict[int, int] = {lid: 0 for lid in lane_ids}
        self.current_lane: Optional[int] = None
        self.current_green_until: float = 0.0
        self.log: List[SignalDecision] = []

    # ---------- bookkeeping ----------

    def record(self, observations: List[LaneObservation]) -> None:
        """Update rolling history for trend-flagging. Call this every tick,
        independent of whether a new signal decision is being made."""
        for obs in observations:
            self.history[obs.lane_id].append(obs.vehicle_count)

    def congestion_flags(self) -> Dict[int, bool]:
        """Which lanes have strictly-increasing vehicle counts over the last
        `trend_window` observations -> 'building congestion' badge."""
        flags = {}
        for lid, hist in self.history.items():
            flags[lid] = len(hist) == self.cfg.trend_window and all(
                hist[i] < hist[i + 1] for i in range(len(hist) - 1)
            )
        return flags

    def is_mid_cycle(self, now: float) -> bool:
        return self.current_lane is not None and now < self.current_green_until

    def remaining_green(self, now: float) -> float:
        return max(0.0, self.current_green_until - now)

    # ---------- decision ----------

    def decide(self, observations: List[LaneObservation], now: float) -> Optional[SignalDecision]:
        """Returns a new SignalDecision if it's time to switch (or an
        emergency preempts), otherwise None (dashboard should just keep
        showing the current lane's countdown)."""
        by_lane = {o.lane_id: o for o in observations}

        # 1. Emergency override beats everything, even mid-cycle.
        emergency_lanes = [o.lane_id for o in observations if o.emergency_present]
        if emergency_lanes:
            chosen = emergency_lanes[0]
            decision = SignalDecision(
                lane_id=chosen,
                green_seconds=self.cfg.emergency_green_seconds,
                reason=f"Lane {chosen}: {self.cfg.emergency_green_seconds}s — "
                       f"🚨 emergency vehicle detected, immediate priority override.",
                is_emergency=True,
            )
            self._commit(chosen, now, decision.green_seconds)
            self.log.append(decision)
            return decision

        # 2. Otherwise, only decide when the current green has run out.
        if self.is_mid_cycle(now):
            return None

        # 3. Pick next lane: starvation cap forces a pick; otherwise highest priority score.
        forced = [lid for lid in self.lane_ids if self.skip_streak[lid] >= self.cfg.starvation_cycle_cap]
        if forced:
            chosen = forced[0]
            forced_by_starvation = True
        else:
            def score(lid):
                obs = by_lane.get(lid)
                count = obs.vehicle_count if obs else 0
                waited = now - self.wait_since[lid]
                return self.cfg.w_density * count + self.cfg.w_wait * waited
            chosen = max(self.lane_ids, key=score)
            forced_by_starvation = False

        obs = by_lane.get(chosen)
        count = obs.vehicle_count if obs else 0
        speed = obs.avg_speed_kmph if obs else 0.0

        green = self.cfg.base_green + self.cfg.seconds_per_vehicle * count
        speed_buffer_applied = speed >= self.cfg.high_speed_kmph
        if speed_buffer_applied:
            green += self.cfg.speed_buffer_seconds
        green = int(max(self.cfg.min_green, min(self.cfg.max_green, round(green))))

        reason_bits = [f"density ({count} vehicles)"]
        if speed_buffer_applied:
            reason_bits.append(f"safety buffer for high-speed traffic ({speed:.0f} km/h)")
        if forced_by_starvation:
            reason_bits.append("starvation prevention — skipped too many cycles")
        if self.congestion_flags().get(chosen):
            reason_bits.append("building congestion trend")

        reason = f"Lane {chosen}: {green}s — " + " + ".join(reason_bits) + "."

        decision = SignalDecision(
            lane_id=chosen,
            green_seconds=green,
            reason=reason,
            congestion_building=self.congestion_flags().get(chosen, False),
        )
        self._commit(chosen, now, green)
        self.log.append(decision)
        return decision

    def _commit(self, chosen: int, now: float, duration: int) -> None:
        self.current_lane = chosen
        self.current_green_until = now + duration
        self.wait_since[chosen] = now
        for lid in self.lane_ids:
            self.skip_streak[lid] = 0 if lid == chosen else self.skip_streak[lid] + 1
