"""Part B: the controllers that decide what each intersection's signal
should do. Three layers, composed together every simulation tick:

1. A base policy (rule-based here, or an RL policy -- see gym_env.py /
   train_rl.py) decides a *target* green duration per phase per
   intersection, from live queue/density observations. Same idea as Part A's
   density formula, generalized from 4 lanes at one junction to N
   intersections across the city.
2. A PID smoother (signals.PIDController, one instance per intersection per
   phase) steers the *actual applied* green time toward that target
   gradually, instead of snapping to it -- this is the "changes are slow and
   gradual" requirement.
3. The ambulance router (below) can override step 2 for specific
   intersections on an active ambulance's path, giving it an immediate green
   wave -- deliberately bypassing the smoothing, because an ambulance is
   exactly the case where "gradual" is the wrong behavior. Once the
   ambulance clears an intersection, that intersection's control reverts to
   steps 1-2 automatically.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from city_sim.network import RoadNetwork
from city_sim.sim_engine import CitySimulation, LaneObservationCity
from city_sim.signals import PIDController
from city_sim.vehicle import VehicleType

BASE_GREEN_S = 15.0
SECONDS_PER_VEHICLE = 1.6
MAX_GREEN_S = 75.0


class RuleBasedCityController:
    """Density-based target green time per phase per intersection --
    the same spirit as traffic_core/signal_logic.py's formula, generalized
    from "4 lanes, pick 1" to "2 phases per intersection, weight both"."""

    def __init__(self, network: RoadNetwork):
        self.network = network
        self.pids: Dict[int, Dict[int, PIDController]] = {
            nid: {0: PIDController(), 1: PIDController()} for nid in network.signal_nodes()
        }

    def decide(self, observations: List[LaneObservationCity]) -> Dict[int, Dict[int, float]]:
        by_node: Dict[int, List[LaneObservationCity]] = {}
        for o in observations:
            by_node.setdefault(o.node_id, []).append(o)

        targets: Dict[int, Dict[int, float]] = {}
        for nid, obs_list in by_node.items():
            from city_sim.signals import partition_approaches
            groups = partition_approaches(self.network, nid)
            phase_targets = {}
            for phase, edge_ids in enumerate(groups):
                phase_obs = [o for o in obs_list if o.edge_id in edge_ids]
                count = sum(o.vehicle_count for o in phase_obs)
                raw_target = BASE_GREEN_S + SECONDS_PER_VEHICLE * count
                raw_target = max(BASE_GREEN_S, min(MAX_GREEN_S, raw_target))
                # PID-smoothed: don't let this phase's actual green jump straight
                # to raw_target, ramp toward it a bit more each tick instead
                smoothed = self.pids[nid][phase].update(raw_target)
                phase_targets[phase] = smoothed
            targets[nid] = phase_targets
        return targets


@dataclass
class AmbulanceRouter:
    """Watches an active ambulance's remaining route and forces a green wave
    ahead of it, node by node, releasing each intersection back to the base
    controller once the ambulance has passed through."""

    network: RoadNetwork
    lookahead_nodes: int = 2       # how many intersections ahead to start clearing a path
    override_green_s: float = 60.0

    def compute_overrides(self, sim: CitySimulation) -> Dict[int, Dict[int, float]]:
        if sim.ambulance_id is None or sim.ambulance_id not in sim.vehicles:
            return {}
        amb = sim.vehicles[sim.ambulance_id]
        upcoming = amb.route[amb.route_idx: amb.route_idx + 1 + self.lookahead_nodes]

        overrides: Dict[int, Dict[int, float]] = {}
        for i, nid in enumerate(upcoming):
            if nid not in self.network.signal_nodes():
                continue
            # which phase serves the ambulance's approach into this node?
            approach_edge = _edge_into(self.network, amb.route, nid)
            if approach_edge is None:
                continue
            from city_sim.signals import partition_approaches
            groups = partition_approaches(self.network, nid)
            amb_phase = 0 if approach_edge in groups[0] else 1
            other_phase = 1 - amb_phase
            # immediate, un-smoothed override: ambulance's phase gets a long
            # green, the cross phase gets clamped short -- "minimal resistance"
            overrides[nid] = {amb_phase: self.override_green_s, other_phase: 8.0}
        return overrides


def _edge_into(network: RoadNetwork, route: List[int], node_id: int) -> Optional[int]:
    """Which edge on `route` leads INTO node_id (i.e. is node_id's approach
    the ambulance will actually use)."""
    for i in range(len(route) - 1):
        if route[i + 1] == node_id:
            for eid in network.out_edges.get(route[i], []):
                e = network.edges[eid]
                if e.to_node == node_id:
                    return eid
    return None


def merge_targets(base: Dict[int, Dict[int, float]], override: Dict[int, Dict[int, float]]) -> Dict[int, Dict[int, float]]:
    """Override wins wherever it applies; base controls everything else."""
    merged = dict(base)
    merged.update(override)
    return merged


class FixedTimerCityController:
    """The 'before' side of the comparison: every intersection just
    alternates phases on an equal, fixed duration -- no density awareness,
    no ambulance override, no smoothing needed since there's no target to
    chase. Same traffic stream as the rule-based/RL controllers get, for an
    apples-to-apples comparison."""

    def __init__(self, network: RoadNetwork, green_s: float = 25.0):
        self.network = network
        self.green_s = green_s

    def decide(self, observations: List[LaneObservationCity]) -> Dict[int, Dict[int, float]]:
        return {nid: {0: self.green_s, 1: self.green_s} for nid in self.network.signal_nodes()}
