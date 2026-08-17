"""Part B: vehicles moving through the city network.

Each vehicle carries a GPS-style (x, y) position (meters, same coordinate
space as the network's nodes) that's recomputed every simulation step by
interpolating along whichever road segment it's currently on -- that (x, y)
is exactly what the dot-on-a-map visualization plots.
"""

import itertools
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from city_sim.network import RoadNetwork


class VehicleType(str, Enum):
    TWO_WHEELER = "two_wheeler"
    FOUR_WHEELER = "four_wheeler"
    HEAVY_TRANSPORT = "heavy_transport"
    AMBULANCE = "ambulance"


# rough Indian urban traffic composition (mirrors traffic_core/simulator.py's
# split for consistency with Part A) -- used when spawning regular traffic
VEHICLE_TYPE_WEIGHTS = {
    VehicleType.TWO_WHEELER: 0.55,
    VehicleType.FOUR_WHEELER: 0.35,
    VehicleType.HEAVY_TRANSPORT: 0.10,
}

# max speed as a fraction of the road's posted speed limit -- two-wheelers
# can thread through traffic slightly faster, heavy transport is capped lower
SPEED_FACTOR = {
    VehicleType.TWO_WHEELER: 1.05,
    VehicleType.FOUR_WHEELER: 1.0,
    VehicleType.HEAVY_TRANSPORT: 0.8,
    VehicleType.AMBULANCE: 1.15,  # allowed to push closer to the limit when the way is clear
}

_id_counter = itertools.count(1)


@dataclass
class Vehicle:
    id: int
    vtype: VehicleType
    route: List[int]          # sequence of node ids from spawn to destination
    route_idx: int = 0        # currently traversing edge (route[route_idx] -> route[route_idx+1])
    progress_m: float = 0.0   # distance covered along the current edge
    speed_mps: float = 0.0
    x: float = 0.0
    y: float = 0.0
    wait_time_s: float = 0.0  # cumulative time spent stopped/crawling at red lights
    finished: bool = False

    @property
    def current_edge_nodes(self):
        if self.route_idx + 1 >= len(self.route):
            return None
        return self.route[self.route_idx], self.route[self.route_idx + 1]

    @property
    def next_signal_node(self) -> Optional[int]:
        """The intersection this vehicle is currently approaching (its edge's
        end node) -- this is what it checks the signal state of."""
        edge_nodes = self.current_edge_nodes
        return edge_nodes[1] if edge_nodes else None


def spawn_vehicle(network: RoadNetwork, route: List[int], vtype: Optional[VehicleType] = None,
                   rng=None) -> Vehicle:
    import random
    rng = rng or random
    if vtype is None:
        vtype = rng.choices(list(VEHICLE_TYPE_WEIGHTS.keys()), weights=list(VEHICLE_TYPE_WEIGHTS.values()))[0]
    v = Vehicle(id=next(_id_counter), vtype=vtype, route=route)
    n0 = network.nodes[route[0]]
    v.x, v.y = n0.x, n0.y
    return v
