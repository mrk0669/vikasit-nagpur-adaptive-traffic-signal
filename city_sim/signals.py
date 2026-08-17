"""Part B: per-intersection signal state, phase grouping, and the PID
smoother that keeps signal-timing changes gradual instead of abrupt.

Every signalized node runs a simple 2-phase cycle (matches how most real
intersections actually work: "N-S flows" / "E-W flows"), which approach
belongs to which phase is worked out automatically from road geometry.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List

from city_sim.network import RoadNetwork


@dataclass
class SignalState:
    node_id: int
    phase: int = 0                 # which approach group currently has green: 0 or 1
    phase_elapsed_s: float = 0.0
    green_duration_s: Dict[int, float] = field(default_factory=lambda: {0: 20.0, 1: 20.0})
    approach_groups: List[List[int]] = field(default_factory=list)  # [[edge_ids phase0], [edge_ids phase1]]
    ambulance_override: bool = False


def partition_approaches(network: RoadNetwork, node_id: int) -> List[List[int]]:
    """Split a node's incoming edges into two phase groups by movement axis
    (roughly-horizontal roads vs roughly-vertical roads) -- the standard
    2-phase intersection layout. Works for both the synthetic grid and real
    OSM geometry (approximately, for non-grid-aligned real streets)."""
    group0, group1 = [], []  # 0 = horizontal-ish movement, 1 = vertical-ish movement
    for edge_id in network.in_edges.get(node_id, []):
        edge = network.edges[edge_id]
        a, b = network.nodes[edge.from_node], network.nodes[edge.to_node]
        dx, dy = b.x - a.x, b.y - a.y
        if abs(dx) >= abs(dy):
            group0.append(edge_id)
        else:
            group1.append(edge_id)
    return [group0, group1]


class SignalController:
    """Holds live signal state for every intersection in the network and
    answers the one question the simulator actually needs: is this edge
    green right now."""

    MIN_PHASE_S = 8.0   # never switch faster than this -- avoids flicker, matches real min-green rules

    def __init__(self, network: RoadNetwork):
        self.network = network
        self.states: Dict[int, SignalState] = {
            nid: SignalState(node_id=nid, approach_groups=partition_approaches(network, nid))
            for nid in network.signal_nodes()
        }

    def is_green(self, node_id: int, edge_id: int) -> bool:
        st = self.states.get(node_id)
        if st is None:
            return True  # boundary node, no signal -- always passable
        return edge_id in st.approach_groups[st.phase]

    def step(self, dt: float, targets: Dict[int, Dict[int, float]]) -> None:
        """Advance every signal's phase clock, switching phase (and applying
        that phase's green_duration) once its current phase has run its
        course. `targets` is node_id -> {0: target_green_s, 1: target_green_s}
        from whichever controller is currently in charge (rule engine, RL
        policy, or ambulance override) -- already PID-smoothed by the caller."""
        for nid, st in self.states.items():
            if nid in targets:
                st.green_duration_s = targets[nid]
            st.phase_elapsed_s += dt
            current_green = st.green_duration_s.get(st.phase, 20.0)
            if st.phase_elapsed_s >= max(self.MIN_PHASE_S, current_green):
                st.phase = 1 - st.phase
                st.phase_elapsed_s = 0.0


class PIDController:
    """Textbook PID, used here to steer a signal's *actual* applied green
    time toward whatever the policy (rule engine or RL) says the *target*
    green time should be -- one instance per (intersection, phase) pair.

    This is what makes deployment changes gradual: instead of a phase
    jumping from 15s to 45s in a single cycle because the policy suddenly
    wants more green somewhere, the PID output is rate-limited so it moves
    toward the target a bit more each cycle, matching how a real deployment
    would be rolled out cautiously rather than snapping to a new plan.
    """

    def __init__(self, kp: float = 0.6, ki: float = 0.05, kd: float = 0.1,
                 max_step_per_update: float = 6.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.max_step = max_step_per_update
        self._integral = 0.0
        self._prev_error = 0.0
        self.value = 20.0  # current smoothed output, starts at a neutral default

    def update(self, target: float) -> float:
        error = target - self.value
        self._integral = max(-50.0, min(50.0, self._integral + error))
        derivative = error - self._prev_error
        self._prev_error = error
        raw_step = self.kp * error + self.ki * self._integral + self.kd * derivative
        step = max(-self.max_step, min(self.max_step, raw_step))  # rate-limit -> gradual, not abrupt
        self.value = max(8.0, min(90.0, self.value + step))
        return self.value
