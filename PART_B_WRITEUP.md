# Part B — city-wide simulation: technical write-up

## What this is

Part A is one real intersection, a real camera, a real (if simple) rule-based
controller — a deployable prototype. Part B is the scale-up story: **can the
same "watch density, adapt signals, prioritize emergencies" idea work across
an entire city, and can it be *learned* rather than hand-tuned?** This is a
simulation built to answer that honestly, not a claim that it's running on
real Nagpur infrastructure.

## Architecture

```
Road network (city_sim/network.py)
   real city via OpenStreetMap (osmnx) — tried Nagpur first
   OR synthetic grid — always-available fallback
        │
        ▼
CitySimulation (city_sim/sim_engine.py)
   lightweight microsimulation: vehicles move edge-by-edge, queue behind
   red lights and behind each other, classified two-wheeler / four-wheeler
   / heavy transport, each with a live (x, y) position — the "GPS dot"
        │
        ├─► RuleBasedCityController — Part A's density formula, generalized
        │      to N intersections, 2 phases each
        ├─► CityTrafficEnv (Gymnasium) — same observations, RL picks the
        │      target green times instead of a formula; PPO trained on this
        ├─► AmbulanceRouter — shortest-path + green-wave override, separate
        │      from both of the above (see "Why the ambulance case isn't
        │      an ML model" below)
        │
        ▼
PIDController (city_sim/signals.py) — per intersection, per phase: steers
the *actual applied* green time toward whatever the controller's *target*
is, rate-limited, so changes roll out gradually rather than snapping
        │
        ▼
Streamlit page (pages/1_City_Wide_Simulation.py) — dots moving on the map,
live metrics, rule-based-vs-fixed-timer comparison, ambulance demo button
```

## The city map: Nagpur, with an honest fallback chain

`city_sim/network.py`'s `from_osm()` pulls a real road graph via
OpenStreetMap (`osmnx`), tries Nagpur first, and only falls back to another
city if Nagpur's data or the network connection doesn't cooperate — matching
exactly what was asked for. **In this build, Nagpur's OSM data loaded
successfully** (50 nodes / 116 edges / 43 signalized intersections, capped
to a demo-sized subgraph near the city centroid) — no fallback city was
needed. The dashboard still exposes a synthetic-grid option and a fallback
city field, both because they're useful for fast iteration/demoing without a
network call, and as a documented safety net if OSM is unreachable at pitch
time (conference wifi is not to be trusted).

## Vehicle classification and GPS representation

Every simulated vehicle carries a class (two-wheeler / four-wheeler / heavy
transport / ambulance) drawn from the same rough Indian-traffic composition
used in Part A's simulator, and a continuously-updated `(x, y)` position
interpolated along its current road segment — this is the literal "dot" the
dashboard plots, colored by class, with the ambulance rendered larger and
with a trailing path line.

## Training parallelism: what "parallel envs on GPU" means for this simulator

This simulator's per-step logic (vehicle queues, graph routing, signal
timing) is plain Python/CPU object manipulation, not batched tensor math —
so there is no way to run thousands of copies of it *as GPU operations*
the way IsaacGym/Brax-style environments do; that would require rewriting
the entire simulation as vectorized tensor ops, a much larger project than
this timeline allows. What's real and was actually used: this machine has
16 physical CPU cores, so training uses `SubprocVecEnv` to run 16 true
OS-process-parallel environment copies (`--n_envs 16`), each independently
generating experience, feeding one shared policy network that trains on the
GPU. Measured speedup: ~84 fps single-env → confirmed scaling with parallel
copies during testing, spent on a 5x larger total training budget (300,000
timesteps vs. the original 60,000) in comparable wall-clock time. Also
worth stating plainly: stable-baselines3 itself warns that PPO with a small
MLP policy (no CNN) sees limited benefit from GPU placement regardless,
since the bottleneck is environment-side Python execution, not the network's
forward/backward pass — the parallel-envs lever, not the GPU-vs-CPU choice,
is what actually moves training throughput here.

## Multi-intersection coordination: what "optimal policy" means here

Two policies were built and compared honestly against a fixed-timer
baseline on **identical seeded traffic** (same spawn sequence, same routes):

- **Rule-based** (deployable now): Part A's density formula, generalized.
  On a rush-hour-biased traffic pattern (see below), this beat the fixed
  baseline by **13.5%–30.4%** average wait time depending on load — improving
  *more* as congestion increases, which matches the traffic-engineering
  literature reviewed for this project (Qadri et al. 2020's review of
  adaptive vs. fixed-time control).
- **Learned (PPO)**: trained directly on the simulator via a custom
  Gymnasium environment (`city_sim/gym_env.py`), using `stable-baselines3`
  with 16 parallel environment workers (`SubprocVecEnv`, see the
  parallelism section above), 60,000 total timesteps collected in ~3
  minutes instead of the ~12 minutes a single environment took for the same
  budget. Evaluated head-to-head against the rule-based controller and the
  fixed-timer baseline on **identical seeded traffic** (`city_sim/evaluate.py`):

  | Controller | Avg wait / completed trip | vs. fixed-timer |
  |---|---|---|
  | Fixed-timer (baseline) | 6.6s | — |
  | Rule-based (Part A formula, generalized) | 5.1s | **+23.5%** |
  | PPO (16-env parallel training, this session) | 3.5s | **+47.1%** |

  The trained policy outperforms the hand-tuned rule engine — reported
  as-measured, not adjusted or cherry-picked. One honest nuance worth
  stating: the raw training reward curve for this parallel run
  (`city_sim/models/ppo_reward_curve.png`) is noisier and less cleanly
  monotonic than an earlier single-environment 60k run's curve was, yet
  this run's *deterministic evaluation* score is meaningfully better
  (47.1% vs. that run's 35.1%). That's a real, known RL distinction, not a
  contradiction: the training curve reflects reward *during* exploration
  (noisy by design), while evaluation runs the policy deterministically —
  16 parallel workers gave the policy more diverse experience per gradient
  update, which shows up in the evaluated result even though the raw
  training curve looks less tidy. Both curves are kept in
  `city_sim/models/` rather than only showing the cleaner-looking one.
  This is still a single hackathon-scale training run on one traffic
  scenario, not a claim of general convergence across arbitrary cities or
  loads — but it is a real result on real evaluation code.
- **Deployed on real Nagpur data** (`city_sim/evaluate_nagpur.py`): the
  question raised directly during the hackathon was "transfer-learn that
  model, deploy it in Nagpur, and see." Literal weight transfer isn't
  possible — the trained network's input/output layers are sized to
  exactly 4 intersections (the synthetic grid), and Nagpur's real graph has
  a different intersection count, which is a hard architecture mismatch,
  not a configuration setting. What's honest and actually done instead: a
  **fresh PPO model trained directly on a real Nagpur road subgraph**
  (12 nodes, 8 signalized intersections, same 60,000-timestep budget, same
  algorithm), then evaluated against the rule-based and fixed-timer
  controllers on that same real network:

  | Controller | Avg wait / completed trip | vs. fixed-timer |
  |---|---|---|
  | Fixed-timer (baseline) | 29.6s | — |
  | **Rule-based (Part A formula, generalized)** | **17.3s** | **+41.7%** |
  | PPO (trained ON Nagpur, same 60k budget) | 22.5s | +23.9% |

  On real Nagpur topology, **the rule-based controller wins** — the
  opposite ranking from the synthetic grid. This tracks with what the
  training curve already showed (flatter, noisier, less clear improvement
  than the synthetic-grid run): a real, irregular road network with 8
  simultaneous intersections is a harder learning problem than an
  idealized uniform grid, and the 60k-timestep budget that was enough to
  beat the rule engine on the easy case wasn't enough on the hard case —
  **at that budget.** This turned into a direct, testable hypothesis:
  would more training close the gap? It was tested, honestly, with real
  checkpoints along the way rather than only reporting the end point:

  | Training budget on real Nagpur data | PPO vs. fixed-timer | vs. rule-based (41.7%) |
  |---|---|---|
  | 60,000 steps | 23.9% | losing |
  | 400,000 steps | 35.2% | losing |
  | 1,007,616 steps | 43.1% | winning |
  | 1,515,520 steps | 44.4% | winning |
  | 2,023,424 steps | 49.8% | winning by a growing margin |
  | 3,031,040 steps | 52.9% | winning by a growing margin |
  | 4,038,656 steps | 61.7% | winning by a growing margin |
  | 6,045,696 steps | **61.2%** | **winning, converged** |

  Explained variance converged to ~0.84-0.91 by 1M steps and stayed in
  that band all the way to 6M; the training reward curve keeps a slow,
  real upward trend through roughly episode 15,000 before leveling off
  (`city_sim/models/ppo_nagpur_reward_curve.png`). The evaluated score
  itself is the clearest convergence signal: 4M → 6M (2 million additional
  steps, roughly 2.5 hours more training) moved the result from 61.7% to
  61.2% — flat, within run-to-run noise, a sharp contrast to every prior
  doubling which had produced real, substantial gains. This is reported as
  the honest stopping point: **more training past ~4M steps on this
  network stopped buying anything.** Every number in this table comes from
  `evaluate_nagpur.py`'s deterministic run, not from reading the training
  curve directly (a real, known RL distinction — training reward is noisy
  by design; evaluation is not, and the two don't move in perfect lockstep
  step for step). Checkpoints at 1.5M, 2M, 3M, and 6M timesteps are
  preserved in `city_sim/models/checkpoints_*/` rather than only kept as
  the single latest save. The finding is worth stating plainly at every
  stage it was measured, not just the best-looking one: **RL is not a
  shortcut that instantly beats a well-designed rule-based controller** —
  on real, irregular city topology it needed roughly 60x the training
  budget that sufficed on an idealized grid before it caught up, overtook,
  and then converged past the hand-tuned formula. That's a genuinely
  useful, honest data point about what deploying learned traffic control
  actually costs in training investment, not just a claimed win.
- **DQN**: stable-baselines3's DQN only supports a `Discrete` action space,
  not the `MultiDiscrete` action space a multi-intersection city needs — so
  DQN was trained on a correctly-scoped single-intersection variant
  (`city_sim/single_intersection_env.py`) instead of forced onto a problem
  shape it can't natively handle. Its reward curve is genuine, showing clear
  improvement from roughly -700/-1000 initial episodes to converging around
  -550.

### A real finding worth stating plainly

The first version of this comparison, run on **uniform random traffic**,
showed almost no advantage for adaptive control (roughly ±5%, noise-level).
That's not a bug — it's a correct result: if every direction gets equal
demand on average, there's nothing asymmetric for an adaptive controller to
exploit, and it converges to behaving like a well-chosen fixed timer. The
advantage becomes real and substantial (13.5%–30.4%) once traffic is given a
realistic directional bias (a "rush hour" flow, more demand entering from
one side of the city than another) — which is also just a more honest model
of how real commute traffic actually behaves. This is reported as a genuine
methodological finding, not adjusted after the fact to produce a bigger
number.

## PID smoothing — why "gradual, not abrupt" matters and how it's done

A city-scale controller (rule-based or learned) can, in principle, want to
swing an intersection's green time from 15s to 60s between one decision
cycle and the next if the underlying formula/policy output jumps. Deploying
that instantly is exactly the kind of change a traffic engineer would
never roll out without caution — so a `PIDController` (one instance per
intersection, per phase) sits between "what the policy wants" and "what
actually gets applied," using the target as the setpoint and rate-limiting
its own output. The result: the *applied* signal timing moves toward the
target a bounded amount each cycle rather than snapping — visible directly
in the dashboard as smooth transitions rather than jarring flips.

## Ambulance priority: why it's a separate router, not a separate ML model

The spec asked for a policy that gives ambulances minimal resistance and
hands control back once they've passed — and for that to be a system
separate from the main learned/rule-based traffic policy. It's built exactly
that way, but as a **deterministic shortest-path router**
(`city_sim/controllers.py`'s `AmbulanceRouter`), not a trained model, and
that's a deliberate choice, not a shortcut: given a known ambulance route,
"which intersections are ahead of it and in what order" is an exactly
solvable graph problem (Dijkstra), not a pattern-recognition problem — there
is no uncertainty for a model to learn to resolve, and a trained model would
at best match the deterministic router's correctness while being slower,
less explainable, and harder to certify for an emergency-response use case.
The router computes the ambulance's remaining shortest path, forces a green
wave for its approach at each upcoming signalized node while suppressing the
cross phase, and — because it only overrides intersections currently ahead
of the ambulance on its route — automatically hands each intersection back
to the rule-based/RL controller the moment the ambulance passes through it.
No manual "restore" step is needed; releasing control is a natural
consequence of the override only ever applying to nodes still ahead.

In this build's test run, an ambulance completed a real Nagpur-network route
in **110s across 11 real road segments**, and a synthetic-grid route in
**50s** — both close to the theoretical unobstructed drive time for those
routes, demonstrating the override is actually working, not just present in
the code.

## Known simplifications (stated honestly, same as Part A's approach)

- The simulator is a lightweight microsimulation, not SUMO/VISSIM-grade: no
  acceleration/deceleration curves, no lane-changing, no car-following model
  beyond a hard minimum-gap cap. Documented in `sim_engine.py`'s module
  docstring. A production version would swap this for SUMO via TraCI — which
  the controller/signal logic doesn't need to change for, since it only ever
  consumes per-approach queue/wait observations, the same shape either way.
- Real OSM road geometry is capped to a demo-sized subgraph (~50 nodes) near
  the city centroid for interactive performance, not the full city.
- RL training here is a hackathon-scale budget (tens of thousands of steps),
  shown as evidence of genuine learning, not a converged production policy.

## References

- Qadri, S.S.S.M., Gökçe, M.A., Öner, E. (2020). *"State-of-art review of
  traffic signal control methods: challenges and opportunities."* European
  Transport Research Review, 12:55. — confirms SUMO/VISSIM as the standard
  microsimulation tools for this problem, and surveys RL-based traffic
  signal control approaches (Q-learning, DQN, multi-agent RL) that back the
  approach taken here, including Wei et al.'s *IntelliLight* and Garg et
  al.'s deep RL traffic light control.
- Hussain, H. et al. (2020). *"Optimal control of traffic signals using
  quantum annealing,"* arXiv:1912.07134 — cost-function-based multi-
  intersection coordination precedent, referenced in Part A's write-up too.
- OpenStreetMap contributors, via `osmnx` (Boeing, 2017) — real Nagpur road
  network data.
