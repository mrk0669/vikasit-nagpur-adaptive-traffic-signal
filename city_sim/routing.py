"""Shortest-path routing on the city network -- plain Dijkstra, no external
graph library dependency (keeps this working even if networkx/osmnx aren't
installed). Used both for regular traffic (random origin/destination) and
for the ambulance (route the user's system is meant to clear a path for)."""

import heapq
from typing import List, Optional

from city_sim.network import RoadNetwork


def shortest_path(network: RoadNetwork, source: int, target: int) -> Optional[List[int]]:
    """Dijkstra over edge length_m. Returns a list of node ids from source to
    target (inclusive), or None if unreachable."""
    if source == target:
        return [source]

    dist = {source: 0.0}
    prev = {}
    visited = set()
    heap = [(0.0, source)]

    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        if u == target:
            break
        for edge_id in network.out_edges.get(u, []):
            edge = network.edges[edge_id]
            v = edge.to_node
            nd = d + edge.length_m
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))

    if target not in dist:
        return None

    path = [target]
    while path[-1] != source:
        path.append(prev[path[-1]])
    path.reverse()
    return path
