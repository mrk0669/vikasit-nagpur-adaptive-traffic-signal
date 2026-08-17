"""
Train PPO (or DQN) on the city traffic environment, and save both the model
and a reward-curve plot as evidence the agent is actually learning -- not
just claiming it trained.

Parallelism note: this simulator is pure-Python/CPU logic (vehicle queues,
graph routing) -- there is no "run 4096 environments on the GPU" for it,
because there's no per-step tensor math in the environment to batch onto a
GPU (that's how IsaacGym/Brax-style massive parallelism works, and would
require rewriting the whole simulation as vectorized tensor ops, a
substantially larger project than this hackathon's timeline). What *is*
real and available: this machine has 16 CPU cores, so `--n_envs` spins up
that many true OS-process-parallel environment copies via SB3's
SubprocVecEnv, and the resulting throughput gain is spent on more total
training timesteps in the same wall-clock budget -- same goal (bigger,
better-converged training run), honest mechanism.

Run:
    python -m city_sim.train_rl --algo ppo --timesteps 500000 --n_envs 16
"""

import argparse
import os

import numpy as np

from city_sim.gym_env import CityTrafficEnv
from city_sim.network import RoadNetwork, synthetic_grid
from city_sim.single_intersection_env import SingleIntersectionEnv


def make_env_fn(algo: str, network: RoadNetwork = None, seed: int = 0, grid_size: int = 4):
    """Returns a thunk (zero-arg callable) that builds one env instance --
    the shape SB3's vectorized env constructors want, so each of the
    n_envs subprocesses can build its own independent copy.

    `network` is built ONCE in the main process (see main()) and captured
    by closure here -- each subprocess worker gets it via pickling, so a
    real-city network (e.g. Nagpur via OSM) is only fetched from the
    network once, not once per worker."""
    def _thunk():
        if algo == "dqn":
            # DQN needs Discrete actions -- SB3 doesn't support MultiDiscrete for
            # it, so DQN trains on the single-intersection variant (see
            # single_intersection_env.py docstring for why), PPO trains
            # city-scale on CityTrafficEnv.
            return SingleIntersectionEnv(spawn_rate=0.2, episode_seconds=300, seed=seed)
        net = network if network is not None else synthetic_grid(rows=grid_size, cols=grid_size)
        return CityTrafficEnv(network=net, spawn_rate=0.15, episode_seconds=300, seed=seed, rush_hour=True)
    return _thunk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--n_envs", type=int, default=1, help="parallel environment copies (bounded by real CPU cores)")
    parser.add_argument("--network", choices=["synthetic", "nagpur"], default="synthetic",
                         help="'nagpur' trains directly on a real Nagpur OSM road subgraph instead of the synthetic grid")
    parser.add_argument("--max_nodes", type=int, default=16,
                         help="cap on Nagpur subgraph size -- more signalized intersections means a bigger "
                              "MultiDiscrete action space, which needs more timesteps to learn well")
    parser.add_argument("--grid_size", type=int, default=4, help="rows=cols for the synthetic grid network")
    parser.add_argument("--out", default="city_sim/models")
    parser.add_argument("--checkpoint_every", type=int, default=50_000,
                         help="save the model + reward curve every N timesteps, so a long run's progress "
                              "survives being interrupted instead of only saving at the very end")
    parser.add_argument("--tag", default=None,
                         help="explicit output filename tag -- ALWAYS set this for anything other than a final "
                              "run, so smoke tests/experiments can never silently overwrite a good saved model "
                              "(this bit us twice already this session)")
    parser.add_argument("--resume", action="store_true",
                         help="continue training the existing saved model at this tag's path instead of starting "
                              "a fresh one from scratch -- --timesteps is ADDITIONAL steps on top of what it "
                              "already has, and the reward curve keeps its full history rather than resetting")
    args = parser.parse_args()

    n_cores = os.cpu_count() or 1
    if args.n_envs > n_cores:
        print(f"Requested --n_envs {args.n_envs} exceeds this machine's {n_cores} CPU cores; "
              f"clamping to {n_cores} (more processes than cores just adds context-switch overhead, "
              f"not real parallelism).")
        args.n_envs = n_cores

    os.makedirs(args.out, exist_ok=True)

    network = None
    if args.network == "nagpur" and args.algo == "ppo":
        from city_sim.network import from_osm
        print(f"Fetching real Nagpur road network (max_nodes={args.max_nodes})...")
        network, place = from_osm("Nagpur, Maharashtra, India", max_nodes=args.max_nodes)
        print(f"Using {place}: {len(network.nodes)} nodes, {len(network.signal_nodes())} signalized intersections "
              f"-> action space is MultiDiscrete([5] * {len(network.signal_nodes())})")

    if args.n_envs > 1:
        from stable_baselines3.common.vec_env import SubprocVecEnv
        env = SubprocVecEnv([make_env_fn(args.algo, network=network, seed=i, grid_size=args.grid_size)
                              for i in range(args.n_envs)])
    else:
        from stable_baselines3.common.vec_env import DummyVecEnv
        env = DummyVecEnv([make_env_fn(args.algo, network=network, seed=0, grid_size=args.grid_size)])

    rewards_log = []

    # Filename tag -- explicit --tag always wins. Otherwise: keep the
    # original bare name only for the exact proven-good default (synthetic,
    # 4x4) so existing references (evaluate.py, the write-up) still resolve;
    # anything else (a bigger grid, Nagpur, ...) gets a name that describes
    # it, so it can never silently collide with or overwrite a different run.
    if args.tag:
        tag = args.tag
    elif args.network == "synthetic" and args.grid_size == 4:
        tag = args.algo
    elif args.network == "synthetic":
        tag = f"{args.algo}_grid{args.grid_size}"
    else:
        tag = f"{args.algo}_nagpur"
    model_path = os.path.join(args.out, f"{tag}_city_traffic")

    if args.resume:
        # keep prior reward history so the plotted curve is continuous
        # across the resume point instead of restarting from episode 0
        log_path = os.path.join(args.out, f"{tag}_reward_log.npy")
        if os.path.exists(log_path):
            rewards_log.extend(np.load(log_path).tolist())
            print(f"Resuming: loaded {len(rewards_log)} prior episodes of reward history from {log_path}")

    from stable_baselines3.common.callbacks import BaseCallback

    class RewardLogger(BaseCallback):
        """Tracks per-episode total reward, per parallel env slot, so we can
        plot a real learning curve even with n_envs > 1 running at once.
        Also checkpoints the model + curve periodically -- a long run that
        gets interrupted (or that we want to peek at mid-flight) still has
        real, usable, up-to-date artifacts on disk rather than only the
        very first smoke-test save, which is exactly what bit us earlier
        this session."""
        def __init__(self, n_envs: int, checkpoint_every: int):
            super().__init__()
            self._ep_reward = np.zeros(n_envs)
            self.checkpoint_every = checkpoint_every
            self._last_checkpoint = 0

        def _on_step(self) -> bool:
            self._ep_reward += self.locals["rewards"]
            for i, done in enumerate(self.locals["dones"]):
                if done:
                    rewards_log.append(self._ep_reward[i])
                    self._ep_reward[i] = 0.0

            if self.num_timesteps - self._last_checkpoint >= self.checkpoint_every:
                self._last_checkpoint = self.num_timesteps
                self.model.save(model_path)
                if rewards_log:
                    np.save(os.path.join(args.out, f"{tag}_reward_log.npy"), np.array(rewards_log))
                    _plot_rewards(rewards_log, os.path.join(args.out, f"{tag}_reward_curve.png"), args.algo)
                print(f"[checkpoint] saved at {self.num_timesteps} timesteps "
                      f"({len(rewards_log)} completed episodes)")
            return True

    algo_cls_name = "PPO" if args.algo == "ppo" else "DQN"
    if args.resume:
        from stable_baselines3 import PPO, DQN
        algo_cls = PPO if args.algo == "ppo" else DQN
        model = algo_cls.load(model_path, env=env, device="auto")
        print(f"Resumed {algo_cls_name} from {model_path}.zip at {model.num_timesteps} prior timesteps")
    elif args.algo == "ppo":
        from stable_baselines3 import PPO
        model = PPO("MlpPolicy", env, verbose=1, device="auto",
                     n_steps=512, batch_size=64, learning_rate=3e-4)
    else:
        from stable_baselines3 import DQN
        model = DQN("MlpPolicy", env, verbose=1, device="auto",
                     learning_rate=1e-3, buffer_size=50_000, learning_starts=1000)

    print(f"Training {algo_cls_name} for {args.timesteps} MORE timesteps across "
          f"{args.n_envs} parallel env(s) on {model.device}, checkpointing every "
          f"{args.checkpoint_every} timesteps to {model_path}.zip ...")
    model.learn(total_timesteps=args.timesteps, callback=RewardLogger(args.n_envs, args.checkpoint_every),
                reset_num_timesteps=not args.resume)

    # final save/plot -- the checkpoint callback already does this periodically,
    # this just guarantees the very last bit of training (since the last
    # checkpoint boundary) is captured too
    model.save(model_path)
    print(f"Saved final model to {model_path}.zip")
    if rewards_log:
        np.save(os.path.join(args.out, f"{tag}_reward_log.npy"), np.array(rewards_log))
        _plot_rewards(rewards_log, os.path.join(args.out, f"{tag}_reward_curve.png"), args.algo)


def _plot_rewards(rewards, out_path, algo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(rewards, alpha=0.35, color="#028090", label="per-episode reward")
    if len(rewards) >= 5:
        window = max(3, len(rewards) // 15)
        smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(range(window - 1, len(rewards)), smoothed, color="#02C39A", linewidth=2.5, label=f"moving avg ({window} ep)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward (negative total queue-seconds)")
    ax.set_title(f"{algo.upper()} training on CityTrafficEnv — learning curve")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)  # a long checkpointed run calls this dozens of times -- without closing,
                     # matplotlib accumulates every figure in memory for the life of the process
    print(f"Saved reward curve to {out_path}")


if __name__ == "__main__":
    main()
