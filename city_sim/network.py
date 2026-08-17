"""
Part B: the road network the whole city simulation runs on.

A network is just a graph: intersections (nodes) connected by road segments
(edges). Every node with 3+ connections gets a traffic signal; boundary
nodes (degree 1-2, the edge of the map) are where traffic enters/exits the
simulated area, no signal needed there.

Two ways to build one:
  - `synthetic_grid()` -- always works, no external data, good enough to
    demonstrate multi-intersection coordination honestly.
  - `from_osm()` -- best-effort, pulls a REAL city's road graph via osmnx +
    OpenStreetMap (tries Nagpur first, falls back to another city if Nagpur's
    OSM coverage or the network connection doesn't cooperate -- see
    city_sim/README.md for exactly what happened when this was built).

Both produce the same `RoadNetwork` shape, so the simulator, the RL
environment, and the visualization don't care which one they're given.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Node:
    id: int
    x: float  # position in meters, arbitrary local origin (or projected lon/lat for OSM)
    y: float
    is_signal: bool = True  # False for boundary/spawn-despawn nodes


@dataclass
class Edge:
    id: int
    from_node: int
    to_node: int
    length_m: float
    speed_limit_kmph: float
    lanes: int = 1

    @property
    def speed_limit_mps(self) -> float:
        return self.speed_limit_kmph / 3.6


@dataclass
class RoadNetwork:
    nodes: Dict[int, Node] = field(default_factory=dict)
    edges: Dict[int, Edge] = field(default_factory=dict)
    # adjacency: node_id -> list of outgoing edge ids (this is what lets a
    # vehicle at a node know which roads it could take next)
    out_edges: Dict[int, List[int]] = field(default_factory=dict)
    in_edges: Dict[int, List[int]] = field(default_factory=dict)
    name: str = "synthetic"

    def add_node(self, node: Node) -> None:
        self.nodes[node.id] = node
        self.out_edges.setdefault(node.id, [])
        self.in_edges.setdefault(node.id, [])

    def add_edge(self, edge: Edge) -> None:
        self.edges[edge.id] = edge
        self.out_edges[edge.from_node].append(edge.id)
        self.in_edges[edge.to_node].append(edge.id)

    def signal_nodes(self) -> List[int]:
        return [nid for nid, n in self.nodes.items() if n.is_signal]

    def boundary_nodes(self) -> List[int]:
        return [nid for nid, n in self.nodes.items() if not n.is_signal]

    def approaches(self, node_id: int) -> List[int]:
        """Edge ids that feed INTO this intersection -- these are the 'lanes'
        a signal at this node is actually controlling."""
        return self.in_edges.get(node_id, [])


def synthetic_grid(rows: int = 4, cols: int = 4, block_m: float = 180.0,
                    speed_kmph: float = 40.0, lanes: int = 2,
                    name: str = "Synthetic city grid") -> RoadNetwork:
    """
    A rows x cols lattice of intersections, `block_m` meters apart -- a
    stand-in city when we don't have (or can't reach) a real map. Every
    interior node is a 4-way signalized intersection; edge-of-grid nodes are
    boundary spawn/despawn points with no signal, same as a real city's
    traffic just continuing off the mapped area.
    """
    net = RoadNetwork(name=name)
    node_id_of = {}

    for r in range(rows):
        for c in range(cols):
            nid = r * cols + c
            is_interior = 0 < r < rows - 1 and 0 < c < cols - 1
            node_id_of[(r, c)] = nid
            net.add_node(Node(id=nid, x=c * block_m, y=r * block_m, is_signal=is_interior))

    edge_id = 0
    for r in range(rows):
        for c in range(cols):
            here = node_id_of[(r, c)]
            # connect right and down neighbors, both directions -- a real
            # road always carries traffic both ways
            for dr, dc in [(0, 1), (1, 0)]:
                nr, nc = r + dr, c + dc
                if nr >= rows or nc >= cols:
                    continue
                there = node_id_of[(nr, nc)]
                for a, b in [(here, there), (there, here)]:
                    net.add_edge(Edge(id=edge_id, from_node=a, to_node=b,
                                       length_m=block_m, speed_limit_kmph=speed_kmph, lanes=lanes))
                    edge_id += 1
    return net


def from_osm(place_name: str = "Nagpur, Maharashtra, India",
             fallback_places: Optional[List[str]] = None,
             max_nodes: int = 60) -> Tuple[RoadNetwork, str]:
    """
    Best-effort real-city network via OpenStreetMap. Tries `place_name`
    first, then each of `fallback_places` in order. Returns (network,
    place_actually_used) so the caller/UI can be honest about which city's
    data is actually in play.

    Requires `osmnx` (pip install osmnx) and a working internet connection
    to OSM's servers -- if either is unavailable, raises RuntimeError and
    the caller should fall back to synthetic_grid() instead.
    """
    try:
        import osmnx as ox
    except ImportError as exc:
        raise RuntimeError(f"osmnx not installed: {exc}")

    candidates = [place_name] + (fallback_places or [])
    last_err = None
    for place in candidates:
        try:
            g = ox.graph_from_place(place, network_type="drive", simplify=True)
        except Exception as exc:  # noqa: BLE001 - genuinely any of several osmnx/network errors here
            last_err = exc
            continue

        # keep it to a manageable, demo-able size: take the largest connected
        # component, then truncate to max_nodes closest to the centroid
        import networkx as nx
        g = g.subgraph(max(nx.weakly_connected_components(g), key=len)).copy()
        if g.number_of_nodes() > max_nodes:
            cx = sum(d["x"] for _, d in g.nodes(data=True)) / g.number_of_nodes()
            cy = sum(d["y"] for _, d in g.nodes(data=True)) / g.number_of_nodes()
            closest = sorted(g.nodes(data=True), key=lambda nd: (nd[1]["x"] - cx) ** 2 + (nd[1]["y"] - cy) ** 2)
            keep = {nid for nid, _ in closest[:max_nodes]}
            g = g.subgraph(keep).copy()

        net = RoadNetwork(name=place)
        id_map = {osm_id: i for i, osm_id in enumerate(g.nodes())}
        for osm_id, data in g.nodes(data=True):
            degree = g.degree(osm_id)
            # project lon/lat to a rough local meters grid (equirectangular,
            # fine at city scale) so the rest of the sim can treat it like
            # any other network
            lat0 = sum(d["y"] for _, d in g.nodes(data=True)) / g.number_of_nodes()
            x_m = data["x"] * 111320 * 0.9995  # crude deg->m at mid-latitudes; good enough for a demo map
            y_m = data["y"] * 110540
            net.add_node(Node(id=id_map[osm_id], x=x_m, y=y_m, is_signal=degree >= 3))

        edge_id = 0
        for u, v, data in g.edges(data=True):
            if u not in id_map or v not in id_map:
                continue
            length_m = float(data.get("length", 50.0))
            speed_kmph = _parse_osm_speed(data.get("maxspeed"))
            lanes = _parse_osm_lanes(data.get("lanes"))
            net.add_edge(Edge(id=edge_id, from_node=id_map[u], to_node=id_map[v],
                               length_m=max(20.0, length_m), speed_limit_kmph=speed_kmph, lanes=lanes))
            edge_id += 1

        if net.edges:
            return net, place
        last_err = RuntimeError(f"{place}: graph had no usable edges after filtering")

    raise RuntimeError(f"Could not build a network from any candidate place. Last error: {last_err}")


def _parse_osm_speed(raw) -> float:
    if raw is None:
        return 40.0
    if isinstance(raw, list):
        raw = raw[0]
    try:
        return float(str(raw).split()[0])
    except (ValueError, IndexError):
        return 40.0


def _parse_osm_lanes(raw) -> int:
    if raw is None:
        return 1
    if isinstance(raw, list):
        raw = raw[0]
    try:
        return max(1, int(raw))
    except ValueError:
        return 1
