"""Benchmark all controllers on unseen traffic (results -> results/benchmark_v2.json/.md/.csv).

Every controller runs one simulated hour per test case with test seeds 10001-10010
(never used in training or validation). Same seed = identical traffic for everybody.

Test cases (11):
  normal     low, medium, peak, unbalanced, heldout (shifting rush hour)
  tempo      surge (sudden Abay surge, min 20-35), ramp (quiet -> rush hour)
  incidents  inc_accident   medium traffic, crash on Abay EB straight lane 15 m before the line
             inc_leftworks  peak traffic, Abay EB left-turn lane dug up (last 100 m)
             inc_merge      unbalanced traffic, crash on Seifullin NB middle lane 60 m out
             inc_double     shifting rush + crash on Abay WB right lane at the line
                            + road works on Seifullin NB right lane
RL agents: every training run found in results/ is tested; groups are pooled.
Reported: mean +- sd over training runs (RL) / over seeds (baselines); paired t-test,
Wilcoxon test and bootstrap 95% CI of the difference to Actuated on the same seeds.

Usage:  python evaluate.py [--workers 4] [--only actuated,adqn_wait] [--cases normal,tempo]
"""
import argparse, csv, glob, json, os, time
from multiprocessing import Pool
import numpy as np
import demand, controllers as C
from env import SumoEnv, run_episode
from agents import QLearningAgent, DQNAgent, AdaptiveDQN
from incidents import Incident

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
TEST_SEEDS = list(range(10001, 10011))
METRICS = ["avgWait", "p95Wait", "maxWait", "avgTravel", "avgTimeLoss", "avgQueue",
           "throughput", "stopsPerVeh", "teleports", "collisions", "detours"]

CASES = {
    "low": ("low", []), "medium": ("medium", []), "peak": ("peak", []),
    "unbalanced": ("unbalanced", []), "heldout": ("heldout", []),
    "surge": ("surge", []), "ramp": ("ramp", []),
    "inc_accident": ("medium", [Incident("W2C_2", 15, 600, 2400, "accident")]),
    "inc_leftworks": ("peak", [Incident("W2C_3", 0, 300, 3300, "roadworks", 100)]),
    "inc_merge": ("unbalanced", [Incident("S2C_1", 60, 600, 1800, "accident")]),
    "inc_double": ("heldout", [Incident("E2C_1", 5, 900, 2100, "accident"),
                               Incident("S2C_0", 0, 1200, 3000, "roadworks", 80)]),
}
CASE_GROUPS = {"normal": ["low", "medium", "peak", "unbalanced", "heldout"],
               "tempo": ["surge", "ramp"],
               "incidents": ["inc_accident", "inc_leftworks", "inc_merge", "inc_double"]}
CASE_NAMES = {"low": "Off-peak", "medium": "Medium", "peak": "Peak", "unbalanced": "Unbalanced",
              "heldout": "Shifting rush (held-out)", "surge": "Sudden surge", "ramp": "Build-up to rush",
              "inc_accident": "Accident at stop line", "inc_leftworks": "Left lane dug up (peak)",
              "inc_merge": "Accident 60 m out", "inc_double": "Two incidents"}

# controller group -> file pattern of the training runs (None = rule-based baseline)
GROUPS = [("fixed", None), ("lqf", None), ("actuated", None),
          ("q", "qw_queue_s*.npz"), ("dqn", "dqn_queue_s*.npz"), ("dqn_wait", "dqn_wait_s*.npz"),
          ("adqn_queue", "adqn_queue_s*.npz"), ("adqn_wait", "adqn_wait_s*.npz"),
          ("adqn_avgwait", "adqn_avgwait_s*.npz"), ("adqn_norand", "adqnnorand_avgwait_s*.npz")]
LABELS = {"fixed": "Fixed-time (Webster)", "lqf": "Longest queue", "actuated": "Actuated",
          "q": "Q-learning (queue)", "dqn": "DQN (queue, old)", "dqn_wait": "DQN (wait reward)",
          "adqn_queue": "Adaptive DQN (queue)", "adqn_wait": "Adaptive DQN (wait)",
          "adqn_avgwait": "Adaptive DQN (avg wait)",
          "adqn_norand": "Adaptive DQN (avg wait), trained without random traffic / incidents"}
# the Adaptive DQN run used in the demos = best validation score among the avg-wait runs
DEMO_MODEL = "adqn_avgwait_s2.npz"


def make_controller(key, model, scenario):
    if key == "fixed": return C.FixedTime(scenario if scenario in demand.SCENARIOS else "medium")
    if key == "lqf": return C.LongestQueue()
    if key == "actuated": return C.Actuated()
    agent = AdaptiveDQN() if key.startswith("adqn") else QLearningAgent() if key.startswith("q") else DQNAgent()
    agent.set_weights(dict(np.load(model)))
    return agent


def needs_rich(key):
    return key.startswith("adqn")


def run_case(key, model, case, seed, **kw):
    sc, incs = CASES[case]
    env = SumoEnv(sc, seed, tripinfo=True, incidents=incs, rich=needs_rich(key), **kw)
    return run_episode(env, make_controller(key, model, sc))


def job(args):
    key, model, case, seed = args
    m = run_case(key, model, case, seed)
    m.update(controller=key, model=os.path.basename(model) if model else None, case=case, seed=seed)
    return m


def paired_stats(rl, base):
    """rl, base: arrays over the same seeds. Returns mean diff, bootstrap CI, p-values."""
    d = np.asarray(rl) - np.asarray(base)
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    out = {"diff": float(d.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    try:
        from scipy import stats
        out["p_t"] = float(stats.ttest_rel(rl, base).pvalue) if np.any(d != 0) else 1.0
        out["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except Exception:
        pass
    return out


def summarise(runs, keys, cases):
    out = {"testSeeds": TEST_SEEDS, "cases": {c: {"name": CASE_NAMES[c], "traffic": CASES[c][0],
                                               "incidents": [i.to_dict() for i in CASES[c][1]]} for c in cases},
           "controllers": {}}
    base = {(r["case"], r["seed"]): r for r in runs if r["controller"] == "actuated"}
    for key in keys:
        mine = [r for r in runs if r["controller"] == key]
        if not mine:
            continue
        models = sorted({r["model"] for r in mine if r["model"]}) or [None]
        res = {}
        for c in cases:
            rs = [r for r in mine if r["case"] == c]
            entry = {}
            for m in METRICS:
                per_model = [np.mean([r[m] for r in rs if r["model"] == mo]) for mo in models]
                if models == [None]:     # baseline: spread over traffic seeds
                    vals = [r[m] for r in rs]
                    entry[m] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
                else:                    # RL: spread over training runs
                    entry[m] = {"mean": float(np.mean(per_model)),
                                "sd": float(np.std(per_model, ddof=1)) if len(per_model) > 1 else 0.0,
                                "perRun": [float(x) for x in per_model]}
            if base and key != "actuated":
                seeds = sorted({r["seed"] for r in rs})
                rl = [np.mean([r["avgWait"] for r in rs if r["seed"] == s]) for s in seeds]
                bs = [base[(c, s)]["avgWait"] for s in seeds if (c, s) in base]
                if len(bs) == len(rl):
                    entry["vsActuated"] = paired_stats(rl, bs)
            res[c] = entry
        groups = {}
        for g, cs in CASE_GROUPS.items():
            cs = [c for c in cs if c in res]
            if cs:
                groups[g] = float(np.mean([res[c]["avgWait"]["mean"] for c in cs]))
        groups["all"] = float(np.mean([res[c]["avgWait"]["mean"] for c in res]))
        out["controllers"][key] = {"label": LABELS.get(key, key), "runs": [m for m in models if m],
                                   "results": res, "groupAvgWait": groups,
                                   "teleports": int(sum(r["teleports"] for r in mine)),
                                   "collisions": int(sum(r["collisions"] for r in mine)),
                                   "conservationOk": all(r["departed"] == r["arrived"] + r["inNetwork"] + r["involved"]
                                                         for r in mine),
                                   "episodes": len(mine)}
    return out


def markdown(out):
    keys = list(out["controllers"])
    cases = list(out["cases"])
    L = ["# Benchmark v2: average waiting time per vehicle (s), lower is better", "",
         f"Mean over {len(out['testSeeds'])} test seeds; RL = mean ± sd over training runs; baselines = mean ± sd over seeds.",
         "★ = significantly better than Actuated (paired t-test p<0.05), ✗ = significantly worse.", ""]
    L.append("| Case | " + " | ".join(out["controllers"][k]["label"] for k in keys) + " |")
    L.append("|---|" + "---|" * len(keys))
    for c in cases:
        row = [out["cases"][c]["name"]]
        for k in keys:
            e = out["controllers"][k]["results"].get(c)
            if not e:
                row.append("–"); continue
            s = f"{e['avgWait']['mean']:.1f} ± {e['avgWait']['sd']:.1f}"
            v = e.get("vsActuated")
            if v and "p_t" in v and v["p_t"] < 0.05:
                s += " ★" if v["diff"] < 0 else " ✗"
            row.append(s)
        L.append("| " + " | ".join(row) + " |")
    for g in ["normal", "tempo", "incidents", "all"]:
        row = [f"**Average: {g}**"]
        for k in keys:
            v = out["controllers"][k]["groupAvgWait"].get(g)
            row.append(f"**{v:.1f}**" if v is not None else "–")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## 95th percentile waiting time (s) - the unlucky drivers", ""]
    L.append("| Case | " + " | ".join(out["controllers"][k]["label"] for k in keys) + " |")
    L.append("|---|" + "---|" * len(keys))
    for c in cases:
        row = [out["cases"][c]["name"]]
        for k in keys:
            e = out["controllers"][k]["results"].get(c)
            row.append(f"{e['p95Wait']['mean']:.0f}" if e else "–")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## Throughput (veh/h), teleports, collisions", ""]
    L.append("| Controller | throughput (avg over cases) | teleports | collisions | conservation |")
    L.append("|---|---|---|---|---|")
    for k in keys:
        v = out["controllers"][k]
        thr = np.mean([v["results"][c]["throughput"]["mean"] for c in v["results"]])
        L.append(f"| {v['label']} | {thr:.0f} | {v['teleports']} | {v['collisions']} | {v['conservationOk']} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default=None, help="comma-separated controller groups")
    ap.add_argument("--cases", default="normal,tempo,incidents", help="groups or case names")
    ap.add_argument("--seeds", type=int, default=len(TEST_SEEDS))
    ap.add_argument("--out", default="benchmark_v2")
    args = ap.parse_args()
    cases = []
    for c in args.cases.split(","):
        cases += CASE_GROUPS.get(c, [c])
    seeds = TEST_SEEDS[:args.seeds]
    groups = [g for g in GROUPS if args.only is None or g[0] in args.only.split(",")]
    ctrls = []
    for key, pattern in groups:
        if pattern is None:
            ctrls.append((key, None))
        else:
            for path in sorted(glob.glob(os.path.join(RES, pattern))):
                ctrls.append((key, path))
    jobs = [(k, p, c, s) for k, p in ctrls for c in cases for s in seeds]
    t0 = time.time()
    print(f"{len(jobs)} episodes ...", flush=True)
    with Pool(args.workers) as pool:
        runs = pool.map(job, jobs, chunksize=1)
    out = summarise(runs, [k for k, _ in groups], cases)
    out["testSeeds"] = seeds
    out["seconds"] = time.time() - t0
    with open(os.path.join(RES, f"{args.out}.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(RES, f"{args.out}.md"), "w") as f:
        f.write(markdown(out))
    with open(os.path.join(RES, f"{args.out}_episodes.csv"), "w", newline="") as f:
        cols = ["controller", "model", "case", "seed"] + METRICS + ["vehicles", "involved", "switches"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in runs:
            w.writerow(r)
    for key, v in out["controllers"].items():
        print(f"{key:13s}", " ".join(f"{c}:{v['results'][c]['avgWait']['mean']:.1f}" for c in cases),
              "|", " ".join(f"{g}:{x:.1f}" for g, x in v["groupAvgWait"].items()))
    print(f"{len(runs)} episodes in {out['seconds']:.0f}s")


if __name__ == "__main__":
    main()
