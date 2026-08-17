"""Part B: the core city-wide simulation loop.

Deliberately a *lightweight* microsimulation, not a SUMO-grade one: vehicles
move along their edge, capped by the vehicle ahead of them (no overtaking)
and by a hard stop-line cap when their next signal is red. No acceleration/
deceleration curves, no lane-changing. This is an intentional simplification
for a hackathon build timeline -- documented as such (see PART_B_WRITEUP.md)
-- the same honesty pattern as Part A's detection-limitations write-up. A
production version would swap this engine for SUMO (TraCI), which the
signal-control logic (controllers.py, signals.py) doesn't need to know
about, since it only ever sees per-intersection queue/wait observations.
"""

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from city_sim.network import RoadNetwork
from city_sim.routing import shortest_path
from city_sim.signals import SignalController
from city_sim.vehicle import Vehicle, VehicleType, spawn_vehicle

STOP_LINE_OFFSET_M = 6.0   # vehicles stop this far short of the intersection on red
MIN_GAP_M = 8.0            # following distance -- no overtaking, no bumper-to-bumper


@dataclass
class LaneObservationCity:
    """Per-approach snapshot, same spirit as Part A's LaneObservation but for
    one approach of one intersection in the city network."""
    node_id: int
    edge_id: int
    vehicle_count: int
    avg_speed_kmph: float
    waiting_count: int
    has_ambulance: bool = False


class CitySimulation:
    def __init__(self, network: RoadNetwork, spawn_rate_per_boundary_s: float = 0.1,
                 seed: int = 7):
        self.network = network
        self.signals = SignalController(network)
        self.rng = random.Random(seed)
        self.t = 0.0
        self.spawn_rate = spawn_rate_per_boundary_s

        self.vehicles: Dict[int, Vehicle] = {}
        self.edge_queue: Dict[int, List[int]] = {eid: [] for eid in network.edges}

        self.completed_trips = 0
        self.total_wait_time_s = 0.0
        self._boundary_nodes = network.boundary_nodes() or list(network.nodes.keys())
        self.edge_lookup = {(e.from_node, e.to_node): eid for eid, e in network.edges.items()}

        # per-boundary-node spawn weight, defaults to uniform (symmetric demand).
        # set_rush_hour_bias() below overrides this to model realistic directional
        # commuter flow -- e.g. more traffic entering from the north, heading south.
        self.spawn_weight: Dict[int, float] = {nid: 1.0 for nid in self._boundary_nodes}
        # destination weight -- which boundary nodes traffic tends to head TOWARD
        self.dest_weight: Dict[int, float] = {nid: 1.0 for nid in self._boundary_nodes}

        self.ambulance_id: Optional[int] = None
        self.ambulance_history: List[Tuple[float, float, float]] = []  # (t, x, y) trail for the demo view

    # ---------------- spawning ----------------

    def set_rush_hour_bias(self, source_bias: Dict[int, float], dest_bias: Dict[int, float]) -> None:
        """Model directional/asymmetric demand (e.g. a morning commute toward
        downtown) instead of uniform random traffic -- this is also what lets
        an adaptive controller actually show an advantage over a fixed timer,
        since a fixed timer can't be the equally-right answer for stronger
        or weaker directions at once."""
        self.spawn_weight.update(source_bias)
        self.dest_weight.update(dest_bias)

    def _weighted_choice(self, weights: Dict[int, float], exclude: Optional[int] = None):
        items = [(n, w) for n, w in weights.items() if n != exclude and w > 0]
        if not items:
            return None
        nodes, ws = zip(*items)
        return self.rng.choices(nodes, weights=ws, k=1)[0]

    def _random_route(self, source: Optional[int] = None) -> Optional[List[int]]:
        if len(self._boundary_nodes) < 2:
            return None
        src = source if source is not None else self._weighted_choice(self.spawn_weight)
        dst = self._weighted_choice(self.dest_weight, exclude=src)
        if src is None or dst is None:
            return None
        return shortest_path(self.network, src, dst)

    def maybe_spawn(self, dt: float) -> None:
        for node_id in self._boundary_nodes:
            weight = self.spawn_weight.get(node_id, 1.0)
            if self.rng.random() < self.spawn_rate * weight * dt:
                route = self._random_route(source=node_id)
                if route and len(route) >= 2:
                    v = spawn_vehicle(self.network, route, rng=self.rng)
                    self.vehicles[v.id] = v
                    first_edge = self.edge_lookup.get((route[0], route[1]))
                    if first_edge is not None:
                        self.edge_queue[first_edge].append(v.id)

    def spawn_ambulance(self, source: Optional[int] = None, dest: Optional[int] = None) -> Optional[int]:
        """Explicitly spawn an ambulance with a known route -- this is the
        'ambulance gives the system its path' trigger from the spec. Returns
        the new vehicle's id, or None if no route could be found."""
        src = source if source is not None else self.rng.choice(self._boundary_nodes)
        dst = dest if dest is not None else self.rng.choice([n for n in self._boundary_nodes if n != src])
        route = shortest_path(self.network, src, dst)
        if not route or len(route) < 2:
            return None
        v = spawn_vehicle(self.network, route, vtype=VehicleType.AMBULANCE, rng=self.rng)
        self.vehicles[v.id] = v
        first_edge = self.edge_lookup.get((route[0], route[1]))
        if first_edge is not None:
            self.edge_queue[first_edge].insert(0, v.id)  # ambulance goes to the front of its starting queue
        self.ambulance_id = v.id
        self.ambulance_history = []
        return v.id

    # ---------------- stepping ----------------

    def step(self, dt: float, phase_targets: Optional[Dict[int, Dict[int, float]]] = None) -> None:
        if phase_targets:
            self.signals.step(dt, phase_targets)
        else:
            self.signals.step(dt, {})

        self.maybe_spawn(dt)

        for edge_id, queue in self.edge_queue.items():
            if not queue:
                continue
            edge = self.network.edges[edge_id]
            to_signal_green = self.signals.is_green(edge.to_node, edge_id)
            hard_cap = edge.length_m if to_signal_green else max(0.0, edge.length_m - STOP_LINE_OFFSET_M)

            ahead_progress = None  # progress of the vehicle immediately ahead in this queue
            for vid in queue:  # front of queue (closest to intersection) first
                v = self.vehicles[vid]
                max_speed = edge.speed_limit_mps * _speed_factor(v.vtype)
                allowed = hard_cap if ahead_progress is None else min(hard_cap, ahead_progress - MIN_GAP_M)
                new_progress = min(v.progress_m + max_speed * dt, max(v.progress_m, allowed))

                moved = new_progress - v.progress_m
                v.speed_mps = moved / dt if dt > 0 else 0.0
                if v.speed_mps < max_speed * 0.15:
                    v.wait_time_s += dt
                v.progress_m = new_progress
                ahead_progress = new_progress

                t_frac = min(1.0, v.progress_m / edge.length_m) if edge.length_m > 0 else 1.0
                a, b = self.network.nodes[edge.from_node], self.network.nodes[edge.to_node]
                v.x = a.x + t_frac * (b.x - a.x)
                v.y = a.y + t_frac * (b.y - a.y)

            # advance anyone who reached the end of this edge onto their next edge (or finish their trip)
            still_here = []
            for vid in queue:
                v = self.vehicles[vid]
                if v.progress_m >= edge.length_m - 0.5:
                    v.route_idx += 1
                    v.progress_m = 0.0
                    nxt = v.current_edge_nodes
                    if nxt is None:
                        v.finished = True
                        self.completed_trips += 1
                        self.total_wait_time_s += v.wait_time_s
                        if vid == self.ambulance_id:
                            self.ambulance_id = None
                        del self.vehicles[vid]
                    else:
                        next_edge = self.edge_lookup.get(nxt)
                        if next_edge is not None:
                            self.edge_queue[next_edge].append(vid)
                else:
                    still_here.append(vid)
            self.edge_queue[edge_id] = still_here

        if self.ambulance_id is not None and self.ambulance_id in self.vehicles:
            av = self.vehicles[self.ambulance_id]
            self.ambulance_history.append((self.t, av.x, av.y))

        self.t += dt

    # ---------------- observations for controllers/RL ----------------

    def observe(self) -> List[LaneObservationCity]:
        obs = []
        for edge_id, queue in self.edge_queue.items():
            edge = self.network.edges[edge_id]
            if not self.network.nodes[edge.to_node].is_signal:
                continue
            speeds = [self.vehicles[vid].speed_mps * 3.6 for vid in queue]
            waiting = sum(1 for vid in queue if self.vehicles[vid].speed_mps < 0.5)
            has_amb = any(self.vehicles[vid].vtype == VehicleType.AMBULANCE for vid in queue)
            obs.append(LaneObservationCity(
                node_id=edge.to_node, edge_id=edge_id, vehicle_count=len(queue),
                avg_speed_kmph=(sum(speeds) / len(speeds)) if speeds else 0.0,
                waiting_count=waiting, has_ambulance=has_amb,
            ))
        return obs

    def avg_wait_time_per_completed_trip(self) -> float:
        """Cleaner metric than blending in brand-new spawns (which have
        ~0 wait by definition and would otherwise dilute the average):
        only counts vehicles that actually finished their trip."""
        if self.completed_trips == 0:
            return 0.0
        return self.total_wait_time_s / self.completed_trips

    def current_queue_length(self) -> int:
        """Live gauge: how many vehicles are stopped/crawling right now."""
        return sum(1 for v in self.vehicles.values() if v.speed_mps < 0.5)


def _speed_factor(vtype: VehicleType) -> float:
    from city_sim.vehicle import SPEED_FACTOR
    return SPEED_FACTOR.get(vtype, 1.0)
