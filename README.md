# Elevator Control with Reinforcement Learning

![tests](https://github.com/kashishxshah/elevatorcontrol-/actions/workflows/tests.yml/badge.svg)

Reinforcement Learning course project by **Kashish Shah** and **Munashe Nyagono**.

A building has several elevators. Whenever someone presses a hall button, a
dispatcher has to decide which elevator answers. Each car then serves its own
stops with the classical LOOK rule (keep going while there are stops ahead, then
turn). We learn the dispatcher with reinforcement learning and compare it with the
industry rule **ETA** (send the car with the shortest estimated arrival time).

The project has two parts:

| Part | Question | Where |
|---|---|---|
| Midterm | When does tabular Q-learning beat classical dispatching rules? | `run_single.py`, `run_experiments.py`, [`docs/MIDTERM_README.md`](docs/MIDTERM_README.md) |
| **Final** | Can model-free, coordinated RL agents beat ETA in every traffic pattern, under uncertainty, while keeping waits fair? | `run_final.py`, `make_final_report.py`, `results/final/` |

Slides and the speaker script for the final are in [`presentation/`](presentation/).

## The model in one paragraph

**Decision moment:** a new hall call appears (so this is a semi-Markov decision
process: decisions come at irregular times). **Action:** which car takes the call.
**State:** what each car looks like relative to the call (arrival time, stops
planned, load, direction, people it would delay) plus building-wide numbers
(open calls, people waiting, longest wait, recent traffic mix). **Reward:** minus
the number of people waiting, added up every tick until the next decision, so the
sum of all rewards is minus the total waiting time. **Discount:** `gamma^tau`, with
`tau` the number of ticks between two decisions and `gamma = 0.98`. One tick is
the time to travel one floor (about 2 s); a stop takes 2 ticks.

## What is new in the final

1. **Five model-free learners, no transition matrix.** Monte Carlo, SARSA and
   Q-learning on exactly the midterm table (so only the learning rule differs),
   plus a Dueling Double DQN and an Actor-Critic (A2C).
2. **Coordinated agents.** In DQN and A2C every car is an agent: it describes
   itself with 11 numbers, adds 9 building numbers, and the *same* small network
   (shared weights) turns that into a bid. The call goes to the best bid. All cars
   share one team reward, so cooperation is built in, and the model works for any
   number of cars.
3. **Uncertainty.** A whole-day scenario (15 floors, 4 cars): morning up-peak,
   lunchtime interfloor, evening down-peak in one episode; a random traffic level
   per day (x0.7 to x1.3); 30% of stops take an extra tick. The agent is never told
   the phase or the level.
4. **Fairness.** A squared waiting cost (`lambda`) and a new **fairness shield**:
   a call that has waited more than 30 ticks (about 1 minute) is reassigned once to
   the car that can now reach it soonest.
5. **Robustness tests.** Busier days than seen in training and buildings with a
   different number of cars, without retraining.

## Try it in one minute

```
pip install -r requirements.txt
python demo.py            # trains a small Actor-Critic for ~15 s and compares it with ETA
python demo.py --watch    # also shows the cars moving, tick by tick
python tests/test_elevator.py
```

## Main results (final)

Mean wait in ticks, mean of 3 training seeds, each tested on the same 20 unseen
days. "% vs ETA" > 0 means a shorter mean wait than ETA. Full tables:
[`results/final/summary.md`](results/final/summary.md).

| Scenario | ETA | Q-learning (table) | Monte Carlo (table) | Dueling DQN | A2C |
|---|---|---|---|---|---|
| Up-peak (10 floors, 3 cars) | 6.70 | 5.88 (+12%) | 6.07 (+9%) | **4.44 (+34%)** | 5.76 (+14%) |
| Down-peak | **6.71** | 9.50 (-42%) | 7.41 (-11%) | 6.84 (-2%) | 7.13 (-6%) |
| Interfloor | 8.41 | 11.59 (-38%) | 9.56 (-14%) | 8.94 (-6%) | **7.31 (+13%)** |
| Whole day, uncertain (15 floors, 4 cars) | 24.06 | 25.51 (-6%) | 15.92 (+34%) | 13.33 (+45%) | **13.17 (+45%)** |

* With the same table, **Monte Carlo beats TD** (Q-learning, SARSA) on the noisy
  whole day: TD bootstraps from its own, biased estimates.
* **Per-car features and a shared network** close most midterm gaps and nearly
  halve waiting on the uncertain day (95th percentile 95.3 -> 42.3 ticks for A2C).
* **Fairness:** the shield cuts ETA's 95th percentile from 95.3 to 68.0. For A2C,
  either the squared reward or the shield cuts the 95th percentile by 16 to 19%.
* **Robustness:** trained on 4 cars, A2C runs a 6-car building at 11.0 ticks vs
  ETA's 26.0; the Q-table cannot run there at all.

| Learning methods on all four scenarios | Fairness levers on the whole day |
|---|---|
| ![methods](results/final/figures/f1_methods.png) | ![fairness](results/final/figures/f2_fairness.png) |
| **Learning curves, whole day** | **Robustness: conditions never seen in training** |
| ![curves](results/final/figures/f1_curves_day.png) | ![robust](results/final/figures/f3_robust.png) |

## Quick start

```
pip install -r requirements.txt

# final project
python run_final.py --list            # show every job
python run_final.py --quick           # smoke test, a few minutes
python run_final.py                   # all jobs, ~2.5 CPU-hours, about 1.5 h on 2 cores (resumable)
python make_final_report.py           # tables + figures in results/final/

# midterm
python run_single.py                  # E0, one elevator, exact model
python run_experiments.py             # E1 to E5, tabular Q-learning
python make_report.py
```

`run_final.py` saves every finished job as its own JSON file in
`results/final/runs/` and skips jobs that already exist, so it can be stopped and
restarted. All randomness is seeded, so reruns give the same numbers.

## Files

| File | What it does |
|---|---|
| `elevator/simulator.py` | Building simulator. Cars run LOOK; a dispatcher assigns new hall calls. Waiting cost (reward), random door delays and the fairness shield. |
| `elevator/traffic.py` | Arrivals: up-peak, down-peak, interfloor, and the whole-day `DayTraffic`. |
| `elevator/dispatchers.py` | Baselines: Random, Nearest car, ETA. |
| `elevator/qlearning.py` | Midterm state encoding (car types) and Q-learning dispatcher. |
| `elevator/tabular.py` | Final: Monte Carlo, SARSA and Q-learning on the same table. |
| `elevator/features.py` | Final: the 11 per-car + 9 building features the networks see. |
| `elevator/nn.py` | A small MLP with Adam in plain numpy. |
| `elevator/deep.py` | Final: Dueling Double DQN and Actor-Critic (A2C) with a shared per-car network. |
| `elevator/metrics.py` | Mean, 95th percentile, max wait and Jain's index. |
| `elevator/single_elevator.py` | Midterm E0: exact 1,200-state single-elevator MDP. |
| `run_final.py` | Final experiments F1 (methods), F2 (fairness), F3 (robustness). |
| `make_final_report.py` | `results/final/summary.json`, `summary.md` and figures. |
| `run_experiments.py`, `make_report.py`, `run_single.py`, `single_report.py`, `analyze_policy.py` | Midterm experiments and report. |
| `demo.py` | One-minute demo: train a small A2C and compare it with ETA; `--watch` draws the building. |
| `tests/test_elevator.py` | 8 quick checks (reward = total waiting time, reproducibility, every learner trains, shared network works with any car count). Run on every push by GitHub Actions. |
| `presentation/` | Final slides (with speaker notes) and the speaker script. |
| `docs/MIDTERM_README.md` | The midterm README (experiments E0 to E5). |

## Limitations

Simulation only (fixed travel times, synthetic Poisson traffic); 3 seeds per
setting; down-peak is still not beaten; tested up to 15 floors and 6 cars. The
smaller effects (fairness levers, DQN vs A2C on the whole day) are within
seed-to-seed variation.

## Reference

X. Yuan, L. Busoniu, R. Babuska, "Reinforcement Learning for Elevator Control",
Proceedings of the 17th IFAC World Congress, 2008 (single-elevator model in E0).
