"""
Final project experiments.

    python run_final.py --list                  # show every job
    python run_final.py                         # run all missing jobs (resumable)
    python run_final.py --only F1 --workers 2   # one experiment
    python run_final.py --quick                 # smoke test

Every finished job is saved as its own file in results/final/runs/, so the
script can be stopped and restarted at any time; finished jobs are skipped.

Scenarios
---------
up     10 floors, 3 cars, morning up-peak            (midterm: Q-learning won)
down   10 floors, 3 cars, evening down-peak          (midterm: Q-learning lost)
inter  10 floors, 3 cars, interfloor / lunchtime     (midterm: Q-learning lost)
day    15 floors, 4 cars, a whole day under uncertainty:
       up-peak -> interfloor -> down-peak in one episode, the day's traffic
       level is random (x0.7 to x1.3), 30% of stops take an extra tick
       (someone holds the door). The controller is told none of this.

Experiments
-----------
F1  Learning methods: MC vs SARSA vs Q-learning (tabular) vs Dueling DQN vs
    Actor-Critic, against ETA and nearest-car, on all four scenarios.
F2  Fairness on 'day' with the best learner (A2C) and with ETA:
    fairness weight lambda (0 or 1) x shield (off / 30 ticks)
F3  Robustness on 'day': test the trained agents on busier days than they
    ever saw, and on buildings with a different number of cars.
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from elevator.simulator import Building
from elevator.traffic import Traffic, DayTraffic, arrival_rate
from elevator.dispatchers import BASELINES
from elevator.metrics import episode_waits, summarize
from elevator.tabular import TabularAgent
from elevator.deep import DuelingDQN, ActorCritic

INTENSITY = 2.4
WARMUP = 100
TEST_SEED0 = 100_000
LONG_WAIT = 30          # ticks; 1 tick ~ 2 s, so ~60 s, a common industry threshold
OUT = "results/final/runs"

SCENARIOS = {
    "up":    dict(floors=10, cars=3, traffic="up_peak", ticks=800),
    "down":  dict(floors=10, cars=3, traffic="down_peak", ticks=800),
    "inter": dict(floors=10, cars=3, traffic="interfloor", ticks=800),
    "day":   dict(floors=15, cars=4, traffic="day", ticks=900,
                  level=(0.7, 1.3), slow_door_p=0.3),
}

EPISODES = {"MC": 3000, "SARSA": 3000, "Q-learning": 3000, "DQN": 1500, "A2C": 1500}


def make_building(sc, seed, lam=0.0, wait_cap=None, cars=None, level=None):
    n_cars = cars or sc["cars"]
    rng = np.random.default_rng(seed + 12345)
    if level is None:
        lo, hi = sc.get("level", (1.0, 1.0))
        level = rng.uniform(lo, hi)
    rate = arrival_rate(sc["floors"], n_cars, INTENSITY) * level
    if sc["traffic"] == "day":
        tr = DayTraffic(rate)
    else:
        tr = Traffic(sc["traffic"], rate)
    return Building(sc["floors"], n_cars, tr, fairness_lambda=lam, seed=seed,
                    slow_door_p=sc.get("slow_door_p", 0.0), wait_cap=wait_cap)


def long_share(waits):
    return float((waits > LONG_WAIT).mean()) if len(waits) else 0.0


def evaluate(sc, disp, n_test, lam=0.0, wait_cap=None, cars=None, level=None):
    runs = []
    for i in range(n_test):
        b = make_building(sc, TEST_SEED0 + i, lam, wait_cap, cars, level)
        b.run(disp, sc["ticks"])
        w = episode_waits(b, WARMUP)
        m = summarize(w)
        m["long"] = long_share(w)
        m["reassign"] = b.n_reassign
        runs.append(m)
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


VARIANTS = {}   # name -> kwargs, used by pilots


def make_agent(method, n_cars, seed):
    if method in VARIANTS:
        cls, kw = VARIANTS[method]
        return cls(n_cars, seed=seed, **kw)
    if method == "MC":
        return TabularAgent("mc", seed=seed)
    if method == "SARSA":
        return TabularAgent("sarsa", seed=seed)
    if method == "Q-learning":
        return TabularAgent("q", seed=seed)
    if method == "DQN":
        return DuelingDQN(n_cars, seed=seed, eta_prior=0.3, train_every=4)
    if method == "A2C":
        return ActorCritic(n_cars, seed=seed)
    raise ValueError(method)


# ---------------------------------------------------------------------
def job_name(j):
    parts = [j["exp"], j["scenario"], j["method"].replace(" ", "_")]
    if j.get("lam"):
        parts.append(f"lam{j['lam']}")
    if j.get("cap"):
        parts.append(f"cap{j['cap']}")
    if j.get("seed") is not None:
        parts.append(f"s{j['seed']}")
    return "_".join(parts)


def run_job(j):
    path = os.path.join(OUT, job_name(j) + ".json")
    if os.path.exists(path):
        return None
    sc = SCENARIOS[j["scenario"]]
    lam, cap, n_test = j.get("lam", 0.0), j.get("cap"), j["tests"]
    t0 = time.time()
    rec = dict(job=j)
    if j["method"] in BASELINES:
        disp = BASELINES[j["method"]](np.random.default_rng(0))
        rec["metrics"] = evaluate(sc, disp, n_test, lam, cap)
        if j.get("robust"):
            rec["robust"] = robustness(sc, disp, n_test)
    else:
        episodes = j["episodes"]
        agent = make_agent(j["method"], sc["cars"], j["seed"])
        curve = []
        checkpoints = set(np.linspace(0, episodes, 8).astype(int)[1:])
        for ep in range(episodes):
            agent.set_progress(ep / episodes)
            agent.start_episode()
            b = make_building(sc, j["seed"] * 1_000_000 + ep, lam, cap)
            b.run(agent, sc["ticks"])
            agent.end_episode(b)
            if ep + 1 in checkpoints:
                agent.eval_mode()
                m = evaluate(sc, agent, 5, lam, cap)
                curve.append(dict(episode=ep + 1, mean=m["mean"], seconds=time.time() - t0))
                agent.train_mode()
        agent.eval_mode()
        rec["metrics"] = evaluate(sc, agent, n_test, lam, cap)
        rec["metrics"].update(agent.info())
        rec["curve"] = curve
        if j.get("robust"):
            rec["robust"] = robustness(sc, agent, n_test)
    rec["seconds"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1)
    return job_name(j), rec["metrics"]["mean"], rec["seconds"]


def robustness(sc, disp, n_test):
    """Busier days than in training, and a different number of cars."""
    out = {}
    for level in (1.0, 1.3, 1.5):
        out[f"level{level}"] = evaluate(sc, disp, n_test, level=level)
    if not hasattr(disp, "Q"):          # tabular state is tied to the car count
        for cars in (3, 5, 6):
            out[f"cars{cars}"] = evaluate(sc, disp, n_test, cars=cars)
    return out


def all_jobs(seeds_tab=3, seeds_deep=3, tests=20, quick=False):
    jobs = []
    for sc in SCENARIOS:
        for m in ("ETA", "Nearest car"):
            jobs.append(dict(exp="F1", scenario=sc, method=m, tests=tests,
                             robust=(sc == "day")))
        for m in ("MC", "SARSA", "Q-learning", "DQN", "A2C"):
            n = seeds_deep if m in ("DQN", "A2C") else seeds_tab
            for s in range(n):
                jobs.append(dict(exp="F1", scenario=sc, method=m, seed=s, tests=tests,
                                 episodes=EPISODES[m], robust=(sc == "day")))
    # F2 fairness on the day scenario (lam=0, no shield is F1 itself)
    for lam, cap in ((1.0, None), (0.0, 30), (1.0, 30)):
        jobs.append(dict(exp="F2", scenario="day", method="ETA", lam=lam, cap=cap, tests=tests))
        for s in range(seeds_deep):
            jobs.append(dict(exp="F2", scenario="day", method="A2C", lam=lam, cap=cap,
                             seed=s, tests=tests, episodes=EPISODES["A2C"]))
    if quick:
        for j in jobs:
            j["tests"] = 3
            if "episodes" in j:
                j["episodes"] = max(20, j["episodes"] // 30)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only", default=None, help="F1, F2, a scenario or a method")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-jobs", type=int, default=None)
    ap.add_argument("--deadline", type=float, default=None,
                    help="seconds; do not START a job that would not finish in time")
    args = ap.parse_args()
    global OUT
    if args.quick:
        OUT = "results/final/quick"
    jobs = all_jobs(quick=args.quick)
    if args.only:
        keys = args.only.split(",")
        jobs = [j for j in jobs if any(k in (j["exp"], j["scenario"], j["method"]) for k in keys)]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(OUT, job_name(j) + ".json"))]
    # longest jobs first
    jobs.sort(key=lambda j: -(j.get("episodes", 0) * (3 if j["method"] in ("DQN", "A2C") else 1)))
    if args.max_jobs:
        jobs = jobs[:args.max_jobs]
    if args.list:
        for j in jobs:
            print(job_name(j))
        print(len(jobs), "jobs")
        return
    t0 = time.time()
    if args.deadline is None:
        with Pool(args.workers) as pool:
            for r in pool.imap_unordered(run_job, jobs):
                if r:
                    print(f"{r[0]:40s} mean wait {r[1]:6.2f}  ({r[2]:.0f}s, total {time.time() - t0:.0f}s)",
                          flush=True)
        return
    # time-boxed mode (for machines where a session can only run N minutes)
    est = {"MC": 100, "SARSA": 100, "Q-learning": 100, "DQN": 330, "A2C": 150}
    pending, running = list(jobs), []
    with Pool(args.workers) as pool:
        while pending or running:
            while pending and len(running) < args.workers:
                j = pending[0]
                e = est.get(j["method"], 30) * (1.4 if j["scenario"] == "day" else 1.0)
                if time.time() - t0 + e > args.deadline:
                    pending.pop(0)
                    continue
                running.append(pool.apply_async(run_job, (pending.pop(0),)))
            time.sleep(1)
            for r in [r for r in running if r.ready()]:
                running.remove(r)
                out = r.get()
                if out:
                    print(f"{out[0]:40s} mean wait {out[1]:6.2f}  ({out[2]:.0f}s, total {time.time() - t0:.0f}s)",
                          flush=True)


if __name__ == "__main__":
    main()
