"""A single-intersection variant of CityTrafficEnv, with a plain Discrete
action space instead of MultiDiscrete.

Why this exists: stable-baselines3's DQN only supports gym.spaces.Discrete
action spaces, not MultiDiscrete -- so it cannot train directly on the
multi-intersection CityTrafficEnv (that would need either a combinatorial
flattened action space, which blows up as 5^n_signals, or a separate
per-intersection agent architecture, which is a real but bigger undertaking
than a hackathon timeline allows). This environment gives DQN a fair,
correctly-scoped problem instead: one intersection, same reward/observation
philosophy as the city-scale environment, same underlying simulator --
so the comparison to Part A's single-intersection result and to PPO's
city-scale result are both apples-to-apples with what each algorithm
actually solves well.
"""

from typing import Optional

import numpy as np

import gymnasium as gym
from gymnasium import spaces

from city_sim.network import RoadNetwork, synthetic_grid
from city_sim.sim_engine import CitySimulation
from city_sim.signals import PIDController, partition_approaches
from city_sim.gym_env import ACTION_TABLE


class SingleIntersectionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, spawn_rate: float = 0.2, episode_seconds: int = 300, dt: float = 1.0, seed: int = 0):
        super().__init__()
        # a 3x3 grid has exactly one interior (signalized) node at its center
        # -- a clean single-intersection network built from the same code
        # path as the city-scale one, rather than a bespoke one-off.
        self.network: RoadNetwork = synthetic_grid(rows=3, cols=3, block_m=150.0)
        self.node_id = self.network.signal_nodes()[0]
        self.spawn_rate = spawn_rate
        self.episode_seconds = episode_seconds
        self.dt = dt
        self._seed = seed

        self.action_space = spaces.Discrete(len(ACTION_TABLE))
        self.observation_space = spaces.Box(low=0.0, high=200.0, shape=(4,), dtype=np.float32)

        self.sim: Optional[CitySimulation] = None
        self.pid0 = PIDController()
        self.pid1 = PIDController()
        self._elapsed = 0.0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed
        self.sim = CitySimulation(self.network, spawn_rate_per_boundary_s=self.spawn_rate, seed=self._seed)
        self.pid0, self.pid1 = PIDController(), PIDController()
        self._elapsed = 0.0
        return self._observe(), {}

    def _observe(self) -> np.ndarray:
        groups = partition_approaches(self.network, self.node_id)
        obs_list = self.sim.observe()
        c0 = sum(o.vehicle_count for o in obs_list if o.edge_id in groups[0])
        c1 = sum(o.vehicle_count for o in obs_list if o.edge_id in groups[1])
        st = self.sim.signals.states[self.node_id]
        return np.array([c0, c1, float(st.phase), st.phase_elapsed_s], dtype=np.float32)

    def step(self, action):
        p0_target, p1_target = ACTION_TABLE[int(action)]
        smoothed0 = self.pid0.update(p0_target)
        smoothed1 = self.pid1.update(p1_target)
        self.sim.step(self.dt, phase_targets={self.node_id: {0: smoothed0, 1: smoothed1}})
        self._elapsed += self.dt

        queued = self.sim.current_queue_length()
        reward = -float(queued)
        terminated = False
        truncated = self._elapsed >= self.episode_seconds
        info = {"completed_trips": self.sim.completed_trips, "queue": queued}
        return self._observe(), reward, terminated, truncated, info
