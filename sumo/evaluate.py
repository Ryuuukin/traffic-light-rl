"""Benchmark all controllers on unseen traffic (results -> results/benchmark.json).

Every controller runs one simulated hour on each of the 5 scenarios with test seeds
10001-10010 (never used in training or validation). RL agents are evaluated for every
training run found in results/ (e.g. q_queue_s1.npz, q_queue_s2.npz) and pooled.
Usage:  python evaluate.py [--workers 2]
"""
import argparse, glob, json, os, re, time
from multiprocessing import Pool
import numpy as np
import demand, controllers as C
from env import SumoEnv, run_episode
from agents import QLearningAgent, DQNAgent

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
TEST_SEEDS = list(range(10001, 10011))
METRICS = ["avgWait", "avgQueue", "throughput", "stopsPerVeh"]


def make_controller(key, model, scenario):
    if key == "fixed": return C.FixedTime(scenario)
    if key == "lqf": return C.LongestQueue()
    if key == "actuated": return C.Actuated()
    agent = QLearningAgent() if key.startswith("q") else DQNAgent()
    agent.set_weights(dict(np.load(model)))
    return agent


def job(args):
    key, model, scenario, seed = args
    m = run_episode(SumoEnv(scenario, seed, tripinfo=True), make_controller(key, model, scenario))
    m.update(controller=key, model=os.path.basename(model) if model else None, scenario=scenario, seed=seed)
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--q", default="q_queue_s*.npz", help="file pattern of the Q-learning runs to test")
    ap.add_argument("--dqn", default="dqn_queue_s*.npz", help="file pattern of the DQN runs to test")
    args = ap.parse_args()
    ctrls = [("fixed", None), ("lqf", None), ("actuated", None)]
    for kind, pattern in (("q", args.q), ("dqn", args.dqn)):
        for path in sorted(glob.glob(os.path.join(RES, pattern))):
            ctrls.append((kind, path))
    jobs = [(k, p, sc, s) for k, p in ctrls for sc in demand.EVAL_SCENARIOS for s in TEST_SEEDS]
    t0 = time.time()
    with Pool(args.workers) as pool:
        runs = pool.map(job, jobs, chunksize=1)
    out = {"testSeeds": TEST_SEEDS, "scenarios": {s: demand.SCENARIOS[s]["name"] for s in demand.EVAL_SCENARIOS},
           "webster": {s: C.webster_plan(s) for s in demand.EVAL_SCENARIOS}, "controllers": {}, "checks": {}}
    for key in dict.fromkeys(k for k, _ in ctrls):
        mine = [r for r in runs if r["controller"] == key]
        res = {}
        for sc in demand.EVAL_SCENARIOS:
            rs = [r for r in mine if r["scenario"] == sc]
            res[sc] = {m: {"mean": float(np.mean([r[m] for r in rs])), "std": float(np.std([r[m] for r in rs], ddof=1))}
                       for m in METRICS}
        per_run = {}
        for model in sorted({r["model"] for r in mine if r["model"]}):
            per_run[model] = {sc: float(np.mean([r["avgWait"] for r in mine if r["model"] == model and r["scenario"] == sc]))
                              for sc in demand.EVAL_SCENARIOS}
        out["controllers"][key] = {
            "results": res,
            "perRunAvgWait": per_run,
            "trainingRuns": sorted({r["model"] for r in mine if r["model"]}),
            "teleports": int(sum(r["teleports"] for r in mine)),
            "collisions": int(sum(r["collisions"] for r in mine)),
            "conservationOk": all(r["departed"] == r["arrived"] + r["inNetwork"] for r in mine),
            "episodes": len(mine)}
    out["seconds"] = time.time() - t0
    with open(os.path.join(RES, "benchmark.json"), "w") as f:
        json.dump(out, f, indent=1)
    for key, v in out["controllers"].items():
        print(f"{key:9s}", " ".join(f"{sc}:{v['results'][sc]['avgWait']['mean']:.1f}" for sc in demand.EVAL_SCENARIOS),
              f"tele {v['teleports']} coll {v['collisions']} cons {v['conservationOk']}")
    print(f"{len(runs)} episodes in {out['seconds']:.0f}s")


if __name__ == "__main__":
    main()
