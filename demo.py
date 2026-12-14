"""
A one-minute demo of the project.

    python demo.py              # train a small Actor-Critic and compare it with ETA
    python demo.py --watch      # also print the building tick by tick

It trains the coordinated Actor-Critic dispatcher (one shared network, every
car is an agent) for a short time on the morning up-peak, then tests it and
ETA on the same 5 unseen days. The full experiments are in run_final.py.
"""

import argparse
import time

import numpy as np

from elevator.simulator import Building, UP
from elevator.traffic import Traffic, arrival_rate
from elevator.dispatchers import eta_dispatcher
from elevator.metrics import episode_waits, summarize
from elevator.deep import ActorCritic

FLOORS, CARS, TICKS = 10, 3, 800


def make(seed):
    return Building(FLOORS, CARS, Traffic("up_peak", arrival_rate(FLOORS, CARS, 2.4)), seed=seed)


def test(disp, n=5):
    res = []
    for i in range(n):
        b = make(100_000 + i)
        b.run(disp, TICKS)
        res.append(summarize(episode_waits(b, 100)))
    return {k: float(np.mean([r[k] for r in res])) for k in ("mean", "p95", "max")}


def draw(b):
    """Floors top to bottom. [n] = car with n riders, * = people waiting."""
    rows = []
    for f in range(b.F - 1, -1, -1):
        cells = []
        for c in b.cars:
            cells.append(f"[{len(c.riders)}]" if c.floor == f else " | ")
        up, down = len(b.waiting[f][UP]), len(b.waiting[f][1 - UP])
        rows.append(f"{f:2d} " + " ".join(cells) + "   " + "*" * (up + down))
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()

    print(f"Building: {FLOORS} floors, {CARS} cars, morning up-peak\n")
    eta_res = test(eta_dispatcher)
    print(f"ETA (industry rule)   mean wait {eta_res['mean']:5.2f}  95th pct {eta_res['p95']:5.1f}  ticks")

    agent = ActorCritic(CARS, seed=0)
    t0 = time.time()
    for ep in range(args.episodes):
        agent.start_episode()
        b = make(ep)
        b.run(agent, TICKS)
        agent.end_episode(b)
        if (ep + 1) % 100 == 0:
            print(f"  trained {ep + 1} days ({time.time() - t0:.0f}s)")
    agent.eval_mode()
    a2c = test(agent)
    gain = 100 * (eta_res["mean"] - a2c["mean"]) / eta_res["mean"]
    print(f"Actor-Critic (A2C)    mean wait {a2c['mean']:5.2f}  95th pct {a2c['p95']:5.1f}  ticks"
          f"   ({gain:+.0f}% vs ETA)")
    print("\n(1 tick = time to travel one floor, about 2 s. Short demo training;"
          " the full run uses 1,500 episodes and 3 seeds.)")

    if args.watch:
        b = make(42)
        b.run(agent, 150)
        for _ in range(15):
            b.run(agent, 1)
            print(f"\n--- tick {b.t} ---")
            print(draw(b))
            time.sleep(0.4)


if __name__ == "__main__":
    main()
