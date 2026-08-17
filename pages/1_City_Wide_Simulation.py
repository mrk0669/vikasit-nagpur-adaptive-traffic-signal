"""
Part B: city-wide simulation dashboard -- streamlit auto-discovers this as a
second page alongside dashboard.py's single-intersection view (run with
`streamlit run dashboard.py`, then use the sidebar page picker).

Shows: a real (Nagpur, via OpenStreetMap) or synthetic road network, vehicles
as GPS-positioned dots colored by class, signal phase per intersection, an
ambulance-priority demo, and a live rule-based-vs-fixed-timer comparison --
the city-scale counterpart to Part A's single-intersection dashboard.
"""

import time

import plotly.graph_objects as go
import streamlit as st

from city_sim.controllers import AmbulanceRouter, FixedTimerCityController, RuleBasedCityController, merge_targets
from city_sim.network import synthetic_grid
from city_sim.sim_engine import CitySimulation
from city_sim.vehicle import VehicleType

st.set_page_config(page_title="City-Wide Traffic Simulation", layout="wide")

VEHICLE_COLORS = {
    VehicleType.TWO_WHEELER: "#F9A826",
    VehicleType.FOUR_WHEELER: "#028090",
    VehicleType.HEAVY_TRANSPORT: "#6D2E46",
    VehicleType.AMBULANCE: "#E63946",
}
VEHICLE_LABELS = {
    VehicleType.TWO_WHEELER: "Two-wheeler",
    VehicleType.FOUR_WHEELER: "Four-wheeler",
    VehicleType.HEAVY_TRANSPORT: "Heavy transport",
    VehicleType.AMBULANCE: "Ambulance",
}

st.title("🏙️ City-Wide Adaptive Traffic Simulation — Part B")
st.caption(
    "Multi-intersection control: density-based signal timing (PID-smoothed for gradual, not abrupt, "
    "changes), ambulance priority override, vehicle-class breakdown, benchmarked live against a "
    "fixed-timer baseline on the same traffic."
)


# ---------------- sidebar: network + controller selection ----------------

st.sidebar.title("Setup")

network_choice = st.sidebar.radio(
    "Road network",
    ["Synthetic grid (fast, always available)", "Real city via OpenStreetMap"],
)

if network_choice.startswith("Real"):
    place = st.sidebar.text_input("City", value="Nagpur, Maharashtra, India")
    fallback = st.sidebar.text_input("Fallback city if unavailable", value="Pune, Maharashtra, India")
else:
    grid_size = st.sidebar.slider("Grid size (rows = cols)", 3, 6, 4)

rush_hour = st.sidebar.checkbox("Rush-hour bias (directional demand)", value=True,
                                 help="Uniform random traffic gives an adaptive controller nothing "
                                      "asymmetric to exploit -- this models a realistic commute pattern instead.")

if st.sidebar.button("🔄 Build / rebuild simulation", type="primary"):
    with st.spinner("Building network..."):
        if network_choice.startswith("Real"):
            from city_sim.network import from_osm
            try:
                net, used_place = from_osm(place, fallback_places=[fallback], max_nodes=50)
                st.session_state.network_label = f"Real network: {used_place}"
            except Exception as exc:
                st.warning(f"Could not load a real network ({exc}) — falling back to synthetic grid.")
                net = synthetic_grid(rows=4, cols=4)
                st.session_state.network_label = "Synthetic grid (OSM fetch failed)"
        else:
            net = synthetic_grid(rows=grid_size, cols=grid_size)
            st.session_state.network_label = f"Synthetic grid ({grid_size}x{grid_size})"

    sim = CitySimulation(net, spawn_rate_per_boundary_s=0.15, seed=1)
    sim_fixed = CitySimulation(net, spawn_rate_per_boundary_s=0.15, seed=1)  # same seed = same traffic stream
    if rush_hour:
        ys = [n.y for n in net.nodes.values()]
        north = [nid for nid in net.boundary_nodes() if net.nodes[nid].y == min(ys)]
        south = [nid for nid in net.boundary_nodes() if net.nodes[nid].y == max(ys)]
        for s in (sim, sim_fixed):
            s.set_rush_hour_bias({n: 4.0 for n in north}, {n: 4.0 for n in south})

    st.session_state.net = net
    st.session_state.sim = sim
    st.session_state.sim_fixed = sim_fixed
    st.session_state.controller = RuleBasedCityController(net)
    st.session_state.fixed_controller = FixedTimerCityController(net)
    st.session_state.amb_router = AmbulanceRouter(net)
    st.session_state.running = False

if "sim" not in st.session_state:
    st.info("Pick a network on the left and click **Build / rebuild simulation** to start.")
    st.stop()


# ---------------- sidebar: run controls ----------------

st.sidebar.divider()
play = st.sidebar.toggle("▶ Auto-run", value=st.session_state.get("running", False))
st.session_state.running = play
manual_tick = st.sidebar.button("⏭ Advance 1s", disabled=play)
ticks_per_click = st.sidebar.slider("Seconds per refresh", 1, 5, 1)

st.sidebar.divider()
st.sidebar.subheader("🚨 Ambulance")
if st.sidebar.button("Spawn ambulance with a random route"):
    amb_id = st.session_state.sim.spawn_ambulance()
    if amb_id:
        st.sidebar.success(f"Ambulance #{amb_id} dispatched — {len(st.session_state.sim.vehicles[amb_id].route)} intersections on its route.")
    else:
        st.sidebar.error("Could not find a route (network may be too small/disconnected).")


# ---------------- advance simulation ----------------

def advance(n_seconds: int):
    net = st.session_state.net
    sim, sim_fixed = st.session_state.sim, st.session_state.sim_fixed
    controller, fixed_controller = st.session_state.controller, st.session_state.fixed_controller
    amb_router = st.session_state.amb_router

    for _ in range(n_seconds):
        obs = sim.observe()
        base_targets = controller.decide(obs)
        overrides = amb_router.compute_overrides(sim)
        targets = merge_targets(base_targets, overrides)
        sim.step(dt=1.0, phase_targets=targets)

        obs_fixed = sim_fixed.observe()
        sim_fixed.step(dt=1.0, phase_targets=fixed_controller.decide(obs_fixed))


if manual_tick or play:
    advance(ticks_per_click)


# ---------------- render ----------------

net = st.session_state.net
sim = st.session_state.sim
st.caption(f"Network: **{st.session_state.get('network_label', '?')}**  ·  "
           f"{len(net.nodes)} nodes, {len(net.signal_nodes())} signalized intersections  ·  "
           f"t = {sim.t:.0f}s")

col_map, col_metrics = st.columns([2.3, 1])

with col_map:
    fig = go.Figure()

    # roads
    edge_x, edge_y = [], []
    for e in net.edges.values():
        a, b = net.nodes[e.from_node], net.nodes[e.to_node]
        edge_x += [a.x, b.x, None]
        edge_y += [a.y, b.y, None]
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines",
                              line=dict(color="rgba(150,150,150,0.5)", width=2), hoverinfo="skip", showlegend=False))

    # signal nodes, colored by active phase
    for phase_val, color, label in [(0, "#028090", "Phase 0 green"), (1, "#F9A826", "Phase 1 green")]:
        xs = [net.nodes[nid].x for nid in net.signal_nodes() if sim.signals.states[nid].phase == phase_val]
        ys = [net.nodes[nid].y for nid in net.signal_nodes() if sim.signals.states[nid].phase == phase_val]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=label,
                                  marker=dict(size=14, color=color, symbol="square", line=dict(width=1, color="white"))))

    # boundary (non-signal) nodes
    bx = [net.nodes[nid].x for nid in net.boundary_nodes()]
    by = [net.nodes[nid].y for nid in net.boundary_nodes()]
    fig.add_trace(go.Scatter(x=bx, y=by, mode="markers", name="Boundary",
                              marker=dict(size=6, color="rgba(150,150,150,0.6)"), showlegend=False))

    # vehicles, colored by class
    for vtype, color in VEHICLE_COLORS.items():
        vs = [v for v in sim.vehicles.values() if v.vtype == vtype]
        if not vs:
            continue
        size = 13 if vtype == VehicleType.AMBULANCE else 7
        fig.add_trace(go.Scatter(
            x=[v.x for v in vs], y=[v.y for v in vs], mode="markers",
            name=VEHICLE_LABELS[vtype],
            marker=dict(size=size, color=color, line=dict(width=1, color="white") if vtype == VehicleType.AMBULANCE else None),
        ))

    # ambulance trail
    if sim.ambulance_history:
        tx = [p[1] for p in sim.ambulance_history]
        ty = [p[2] for p in sim.ambulance_history]
        fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines", name="Ambulance trail",
                                  line=dict(color="#E63946", width=2, dash="dot"), showlegend=True))

    fig.update_layout(
        height=640, margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(visible=False, scaleanchor="y"), yaxis=dict(visible=False, autorange="reversed"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

with col_metrics:
    st.subheader("Live metrics")
    st.metric("Active vehicles", len(sim.vehicles))
    st.metric("Completed trips", sim.completed_trips)
    st.metric("Currently queued", sim.current_queue_length())
    st.metric("Avg wait / completed trip", f"{sim.avg_wait_time_per_completed_trip():.1f}s")

    st.divider()
    st.subheader("Adaptive vs. fixed-timer")
    sim_fixed = st.session_state.sim_fixed
    rule_wait = sim.avg_wait_time_per_completed_trip()
    fixed_wait = sim_fixed.avg_wait_time_per_completed_trip()
    improvement = 100 * (fixed_wait - rule_wait) / fixed_wait if fixed_wait > 0 else 0.0
    st.metric("Rule-based avg wait", f"{rule_wait:.1f}s")
    st.metric("Fixed-timer avg wait", f"{fixed_wait:.1f}s")
    st.metric("Improvement", f"{improvement:.1f}%")
    st.caption("Both controllers run on the identical seeded traffic stream in parallel for a fair comparison "
               "(fixed-timer sim isn't rendered on the map — same idea as Part A's baseline).")

    if sim.ambulance_id is not None:
        st.success(f"🚨 Ambulance #{sim.ambulance_id} en route")
    elif sim.ambulance_history:
        st.info("🚨 Last ambulance run completed.")

if play:
    time.sleep(0.4)
    st.rerun()
