"""Part B: Gymnasium environment wrapping the city simulation, so PPO/DQN
(via stable-baselines3) can be trained on it directly.

Design choices, and why:

- Observation: per signal node, [phase0_count, phase1_count, current_phase,
  phase_elapsed_s] -- everything the rule-based controller already uses,
  so the RL agent has no informational advantage or disadvantage over the
  baseline it's being compared against.
- Action: MultiDiscrete, one small discrete choice per signal node, each
  mapping to a (phase0_target, phase1_target) preset pair (see ACTION_TABLE)
  -- deliberately a small action space so training actually converges to
  something visible in the time available, rather than a huge continuous
  space that would need far more than a hackathon's worth of training time.
- The SAME PID smoothing used by the rule-based controller sits between this
  environment's action and the simulator -- so the RL agent is learning
  which *targets* to request, not fighting the smoothing layer, and its
  behavior stays "gradual, not abrupt" for the same reason the rule-based
  controller's does.
- Reward: negative of total queued vehicles across all approaches this
  step, so the agent is directly rewarded for keeping the city moving.
- The ambulance case is deliberately OUT of scope for this environment --
  see city_sim/controllers.py's AmbulanceRouter docstring for why that's a
  separate, non-learned module rather than folded into the RL policy.
"""

from typing import Dict, List, Optional

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"gymnasium not installed: pip install gymnasium ({exc})")

from city_sim.network import RoadNetwork, synthetic_grid
from city_sim.sim_engine import CitySimulation
from city_sim.signals import PIDController, partition_approaches

# each action index -> (phase0_target_s, phase1_target_s)
ACTION_TABLE = [
    (15.0, 15.0),   # balanced, low
    (35.0, 15.0),   # favor phase 0
    (15.0, 35.0),   # favor phase 1
    (45.0, 25.0),   # strongly favor phase 0
    (25.0, 45.0),   # strongly favor phase 1
]


class CityTrafficEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, network: Optional[RoadNetwork] = None, spawn_rate: float = 0.15,
                 episode_seconds: int = 300, dt: float = 1.0, seed: int = 0,
                 rush_hour: bool = True):
        super().__init__()
        self.network = network or synthetic_grid(rows=4, cols=4)
        self.signal_nodes = self.network.signal_nodes()
        self.n_signals = len(self.signal_nodes)
        self.spawn_rate = spawn_rate
        self.episode_seconds = episode_seconds
        self.dt = dt
        self._seed = seed
        self.rush_hour = rush_hour

        self.action_space = spaces.MultiDiscrete([len(ACTION_TABLE)] * self.n_signals)
        # obs per node: [phase0_count, phase1_count, phase, phase_elapsed_s] -- 4 floats
        self.observation_space = spaces.Box(low=0.0, high=200.0, shape=(self.n_signals * 4,), dtype=np.float32)

        self.sim: Optional[CitySimulation] = None
        self.pids: Dict[int, Dict[int, PIDController]] = {}
        self._elapsed = 0.0

    def _build_sim(self) -> CitySimulation:
        sim = CitySimulation(self.network, spawn_rate_per_boundary_s=self.spawn_rate, seed=self._seed)
        if self.rush_hour:
            ys = [n.y for n in self.network.nodes.values()]
            north = [nid for nid in self.network.boundary_nodes() if self.network.nodes[nid].y == min(ys)]
            south = [nid for nid in self.network.boundary_nodes() if self.network.nodes[nid].y == max(ys)]
            if north and south:
                sim.set_rush_hour_bias({n: 4.0 for n in north}, {n: 4.0 for n in south})
        return sim

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed
        self.sim = self._build_sim()
        self.pids = {nid: {0: PIDController(), 1: PIDController()} for nid in self.signal_nodes}
        self._elapsed = 0.0
        return self._observe(), {}

    def _observe(self) -> np.ndarray:
        obs_list = self.sim.observe()
        by_node = {}
        for o in obs_list:
            by_node.setdefault(o.node_id, []).append(o)

        vec = []
        for nid in self.signal_nodes:
            groups = partition_approaches(self.network, nid)
            node_obs = by_node.get(nid, [])
            c0 = sum(o.vehicle_count for o in node_obs if o.edge_id in groups[0])
            c1 = sum(o.vehicle_count for o in node_obs if o.edge_id in groups[1])
            st = self.sim.signals.states[nid]
            vec.extend([c0, c1, float(st.phase), st.phase_elapsed_s])
        return np.array(vec, dtype=np.float32)

    def step(self, action):
        targets = {}
        for i, nid in enumerate(self.signal_nodes):
            p0_target, p1_target = ACTION_TABLE[int(action[i])]
            smoothed0 = self.pids[nid][0].update(p0_target)
            smoothed1 = self.pids[nid][1].update(p1_target)
            targets[nid] = {0: smoothed0, 1: smoothed1}

        self.sim.step(self.dt, phase_targets=targets)
        self._elapsed += self.dt

        queued = self.sim.current_queue_length()
        reward = -float(queued)

        terminated = False
        truncated = self._elapsed >= self.episode_seconds
        info = {"completed_trips": self.sim.completed_trips, "queue": queued}
        return self._observe(), reward, terminated, truncated, info
