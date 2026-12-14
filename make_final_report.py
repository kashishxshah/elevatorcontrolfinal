"""
Collects every finished job in results/final/runs/ and writes

    results/final/summary.json    all numbers (mean over seeds, +/- std)
    results/final/summary.md      the tables used in the presentation
    results/final/figures/*.png   figures for the README

    python make_final_report.py
"""

import glob
import json
import os
import time
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = "results/final/runs"
OUT = "results/final"
FIG = os.path.join(OUT, "figures")
METRICS = ("mean", "p95", "max", "jain", "long", "reassign")
SCEN = ("up", "down", "inter", "day")
SCEN_NAME = {"up": "Up-peak", "down": "Down-peak", "inter": "Interfloor", "day": "Whole day (uncertain)"}
LEARNERS = ("MC", "SARSA", "Q-learning", "DQN", "A2C")
COL = {"ETA": "#2F5D6E", "Nearest car": "#9A9A9A", "MC": "#C9A27E", "SARSA": "#B98A62",
       "Q-learning": "#8C6A4F", "DQN": "#A8532A", "A2C": "#D9792B"}


def load():
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(RUNS, "*.json"))):
        r = json.load(open(f))
        j = r["job"]
        key = (j["exp"], j["scenario"], j["method"], j.get("lam") or 0.0, j.get("cap") or 0)
        groups[key].append(r)
    return groups


def agg(runs):
    out = {"seeds": len(runs), "train_seconds": float(np.mean([r["seconds"] for r in runs]))}
    for m in METRICS:
        v = [r["metrics"][m] for r in runs]
        out[m] = float(np.mean(v))
        out[m + "_std"] = float(np.std(v))
    for k in ("coverage", "states_visited"):
        if k in runs[0]["metrics"]:
            out[k] = float(np.mean([r["metrics"][k] for r in runs]))
    if "robust" in runs[0]:
        out["robust"] = {k: float(np.mean([r["robust"][k]["mean"] for r in runs]))
                         for k in runs[0]["robust"]}
        out["robust_p95"] = {k: float(np.mean([r["robust"][k]["p95"] for r in runs]))
                             for k in runs[0]["robust"]}
    if "curve" in runs[0]:
        eps = [c["episode"] for c in runs[0]["curve"]]
        out["curve"] = dict(episode=eps, mean=list(np.mean([[c["mean"] for c in r["curve"]]
                                                            for r in runs], axis=0)))
    return out


def decision_time():
    """Average time one dispatching decision takes (inference only)."""
    from run_final import SCENARIOS, make_building, make_agent
    from elevator.dispatchers import eta_dispatcher
    sc = SCENARIOS["day"]
    res = {}
    for name in ("ETA", "A2C", "DQN"):
        agent = eta_dispatcher if name == "ETA" else make_agent(name, sc["cars"], 0)
        if name != "ETA":
            agent.eval_mode()
        calls = []

        def timed(b, call, agent=agent):
            t0 = time.perf_counter()
            k = agent(b, call)
            calls.append(time.perf_counter() - t0)
            return k
        b = make_building(sc, 1)
        b.run(timed, sc["ticks"])
        res[name] = 1000 * float(np.median(calls))   # milliseconds
    return res


def pct(base, x):
    return 100.0 * (base - x) / base      # + = shorter wait than ETA


def main():
    os.makedirs(FIG, exist_ok=True)
    g = load()
    S = {"F1": {}, "F2": {}}
    for (exp, sc, m, lam, cap), runs in g.items():
        if exp == "F1":
            S["F1"].setdefault(sc, {})[m] = agg(runs)
        else:
            S["F2"][f"{m}|lam={lam}|cap={cap}"] = agg(runs)
    # F2 baseline rows (lam 0, no shield) are the F1 'day' results
    for m in ("ETA", "A2C"):
        S["F2"][f"{m}|lam=0.0|cap=0"] = S["F1"]["day"][m]
    S["decision_ms"] = decision_time()
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    # ---------------- markdown tables ----------------
    L = ["# Final project results", "",
         "Mean over 3 training seeds, each tested on the same 20 unseen passenger streams.",
         "Waits in ticks (1 tick ~ 2 s). '% vs ETA' > 0 means a shorter mean wait than ETA.", ""]
    L += ["## F1: learning methods", "",
          "| Scenario | Method | Mean wait | % vs ETA | p95 | Max | > 30 ticks | Jain |",
          "|---|---|---|---|---|---|---|---|"]
    for sc in SCEN:
        base = S["F1"][sc]["ETA"]["mean"]
        for m in ("ETA", "Nearest car") + LEARNERS:
            r = S["F1"][sc][m]
            L.append(f"| {SCEN_NAME[sc]} | {m} | {r['mean']:.2f} +/- {r['mean_std']:.2f} | "
                     f"{pct(base, r['mean']):+.0f}% | {r['p95']:.1f} | {r['max']:.1f} | "
                     f"{100 * r['long']:.1f}% | {r['jain']:.3f} |")
    L += ["", "## F2: fairness on the whole-day scenario", "",
          "| Controller | Reward | Shield | Mean | p95 | Max | > 30 ticks | Jain | Reassigned / day |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in ("ETA", "A2C"):
        for lam, cap in ((0.0, 0), (1.0, 0), (0.0, 30), (1.0, 30)):
            if m == "ETA" and lam:
                continue            # ETA has no reward, lambda changes nothing
            r = S["F2"][f"{m}|lam={lam}|cap={cap}"]
            rew = "squared (lambda=1)" if lam else "linear"
            if m == "ETA":
                rew = "(no reward)"
            L.append(f"| {m} | {rew} | {'30 ticks' if cap else 'off'} | {r['mean']:.2f} | {r['p95']:.1f} | "
                     f"{r['max']:.1f} | {100 * r['long']:.1f}% | {r['jain']:.3f} | {r['reassign']:.1f} |")
    L += ["", "## F3: robustness (trained on the whole-day scenario, 4 cars, traffic level 0.7 to 1.3)", "",
          "| Test condition | ETA | Q-learning | MC | DQN | A2C |", "|---|---|---|---|---|---|"]
    for k, lab in (("level1.0", "normal day (x1.0)"), ("level1.3", "busy day (x1.3)"),
                   ("level1.5", "never-seen rush (x1.5)"), ("cars3", "3 cars, no retraining"),
                   ("cars5", "5 cars, no retraining"), ("cars6", "6 cars, no retraining")):
        row = [lab]
        for m in ("ETA", "Q-learning", "MC", "DQN", "A2C"):
            v = S["F1"]["day"][m]["robust"].get(k)
            row.append("n/a (table tied to 4 cars)" if v is None else f"{v:.2f}")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## Decision time (median, one call, plain numpy, one CPU core)", ""]
    for k, v in S["decision_ms"].items():
        L.append(f"- {k}: {v:.3f} ms")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")

    # ---------------- figures ----------------
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, sc in zip(axes, SCEN):
        ms = ("ETA",) + LEARNERS
        vals = [S["F1"][sc][m]["mean"] for m in ms]
        errs = [S["F1"][sc][m]["mean_std"] for m in ms]
        ax.bar(ms, vals, yerr=errs, color=[COL[m] for m in ms], capsize=3)
        ax.set_title(SCEN_NAME[sc])
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel("mean wait (ticks)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f1_methods.png"), dpi=130)

    fig, ax = plt.subplots(figsize=(7, 4))
    for m in LEARNERS:
        c = S["F1"]["day"][m]["curve"]
        frac = np.array(c["episode"]) / c["episode"][-1]
        ax.plot(frac * 100, c["mean"], marker="o", label=m, color=COL[m])
    ax.axhline(S["F1"]["day"]["ETA"]["mean"], color=COL["ETA"], ls="--", label="ETA")
    ax.set_xlabel("% of training done")
    ax.set_ylabel("mean wait on 5 test days (ticks)")
    ax.set_title("Learning curves, whole-day scenario")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f1_curves_day.png"), dpi=130)

    fig, ax = plt.subplots(figsize=(8, 4))
    labels, keys = [], []
    for m in ("ETA", "A2C"):
        for lam, cap, lab in ((0.0, 0, "base"), (1.0, 0, "squared reward"), (0.0, 30, "shield"),
                              (1.0, 30, "both")):
            if m == "ETA" and lam:
                continue
            labels.append(f"{m}\n{lab}")
            keys.append(f"{m}|lam={lam}|cap={cap}")
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [S["F2"][k]["mean"] for k in keys], 0.4, label="mean", color="#2F5D6E")
    ax.bar(x + 0.2, [S["F2"][k]["p95"] for k in keys], 0.4, label="95th percentile", color="#A8532A")
    ax.set_xticks(x, labels)
    ax.set_ylabel("wait (ticks)")
    ax.legend()
    ax.set_title("Fairness levers, whole-day scenario")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f2_fairness.png"), dpi=130)

    fig, ax = plt.subplots(figsize=(8, 4))
    conds = ("level1.0", "level1.3", "level1.5", "cars3", "cars5", "cars6")
    for i, m in enumerate(("ETA", "DQN", "A2C")):
        ax.bar(np.arange(6) + (i - 1) * 0.27, [S["F1"]["day"][m]["robust"][c] for c in conds], 0.27,
               label=m, color=COL[m])
    ax.set_xticks(range(6), ["x1.0", "x1.3", "x1.5", "3 cars", "5 cars", "6 cars"])
    ax.set_ylabel("mean wait (ticks)")
    ax.set_title("Robustness: conditions never seen in training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f3_robust.png"), dpi=130)
    print(open(os.path.join(OUT, "summary.md")).read())


if __name__ == "__main__":
    main()
