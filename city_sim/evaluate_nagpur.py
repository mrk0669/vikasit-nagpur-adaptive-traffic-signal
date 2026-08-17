"""
Same fair comparison as evaluate.py, but on the real Nagpur road network
(the same 12-node/8-signal subgraph the Nagpur PPO model was trained on)
instead of the synthetic grid -- this is the "deploy it in Nagpur and see"
check.

Run: python -m city_sim.evaluate_nagpur
"""

import numpy as np

from city_sim.controllers import FixedTimerCityController, RuleBasedCityController
from city_sim.gym_env import ACTION_TABLE
from city_sim.network import from_osm
from city_sim.sim_engine import CitySimulation
from city_sim.signals import PIDController, partition_approaches


def _rush_hour(sim, net):
    ys = [n.y for n in net.nodes.values()]
    north = [n for n in net.boundary_nodes() if net.nodes[n].y == min(ys)]
    south = [n for n in net.boundary_nodes() if net.nodes[n].y == max(ys)]
    if north and south:
        sim.set_rush_hour_bias({n: 4.0 for n in north}, {n: 4.0 for n in south})


def run_rule_or_fixed(controller_cls, net, seed=1, steps=300):
    sim = CitySimulation(net, spawn_rate_per_boundary_s=0.15, seed=seed)
    _rush_hour(sim, net)
    controller = controller_cls(net)
    for _ in range(steps):
        obs = sim.observe()
        sim.step(dt=1.0, phase_targets=controller.decide(obs))
    return sim


def run_ppo(net, model_path="city_sim/models/ppo_nagpur_city_traffic.zip", seed=1, steps=300):
    from stable_baselines3 import PPO

    sim = CitySimulation(net, spawn_rate_per_boundary_s=0.15, seed=seed)
    _rush_hour(sim, net)
    signal_nodes = net.signal_nodes()
    pids = {nid: {0: PIDController(), 1: PIDController()} for nid in signal_nodes}
    model = PPO.load(model_path)

    for _ in range(steps):
        obs_list = sim.observe()
        by_node = {}
        for o in obs_list:
            by_node.setdefault(o.node_id, []).append(o)
        vec = []
        for nid in signal_nodes:
            groups = partition_approaches(net, nid)
            node_obs = by_node.get(nid, [])
            c0 = sum(o.vehicle_count for o in node_obs if o.edge_id in groups[0])
            c1 = sum(o.vehicle_count for o in node_obs if o.edge_id in groups[1])
            st = sim.signals.states[nid]
            vec.extend([c0, c1, float(st.phase), st.phase_elapsed_s])
        action, _ = model.predict(np.array(vec, dtype=np.float32), deterministic=True)

        targets = {}
        for i, nid in enumerate(signal_nodes):
            p0_target, p1_target = ACTION_TABLE[int(action[i])]
            targets[nid] = {0: pids[nid][0].update(p0_target), 1: pids[nid][1].update(p1_target)}
        sim.step(dt=1.0, phase_targets=targets)
    return sim


def main():
    print("Fetching the same real Nagpur subgraph the model was trained on...")
    net, place = from_osm("Nagpur, Maharashtra, India", max_nodes=12)
    print(f"Using {place}: {len(net.nodes)} nodes, {len(net.signal_nodes())} signalized intersections\n")

    print("Running fixed-timer, rule-based, and PPO (Nagpur-trained) on identical seeded traffic (300s each)...\n")
    sim_fixed = run_rule_or_fixed(FixedTimerCityController, net)
    sim_rule = run_rule_or_fixed(RuleBasedCityController, net)
    sim_ppo = run_ppo(net)

    rows = [
        ("Fixed-timer (baseline)", sim_fixed),
        ("Rule-based (Part A formula, generalized)", sim_rule),
        ("PPO (trained ON Nagpur, this run)", sim_ppo),
    ]
    fixed_wait = sim_fixed.avg_wait_time_per_completed_trip()
    print(f"{'Controller':45s} {'completed':>10s} {'avg wait/trip':>15s} {'vs fixed':>10s}")
    for name, sim in rows:
        wait = sim.avg_wait_time_per_completed_trip()
        pct = 100 * (fixed_wait - wait) / fixed_wait if fixed_wait > 0 else 0.0
        print(f"{name:45s} {sim.completed_trips:10d} {wait:14.1f}s {pct:9.1f}%")


if __name__ == "__main__":
    main()
