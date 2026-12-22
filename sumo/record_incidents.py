"""Record the "Incident lab" of the website (-> ../data/incidents/).

For every incoming lane (14) and both incident types, medium traffic:
  accident   crash 10 m before the stop line, minutes 10-40
  roadworks  lane dug up for the last 100 m, minutes 10-50
each controller drives the same hour (test seeds 10001-10003, metrics averaged), and
4 minutes (from minute 11) are stored vehicle by vehicle for the two controllers
shown side by side on the page.

Frame format = record_demo.py: flat list of [vehicle number, x*2, y*2, angle, flags]
(flags: 1 = bus, 2 = stopped); obstacles are not in the frames, the page draws them.
Usage:  python record_incidents.py [--model results/adqn_avgwait_s1.npz] [--workers 4]
"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np
import env as E
from env import SumoEnv
from evaluate import make_controller, needs_rich, DEMO_MODEL
from incidents import Incident, LANE_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "..", "data", "incidents")
SCENARIO, SEEDS, START, LENGTH = "medium", [10001, 10002, 10003], 660, 240
KINDS = {"accident": dict(dist=10, start=600, end=2400, kind="accident"),
         "roadworks": dict(dist=0, start=600, end=3000, kind="roadworks", length=100)}
CONTROLLERS = ["fixed", "actuated", "adqn"]
RECORDED = ["actuated", "adqn"]
MODEL = {}


def job(args):
    lane, kind, key, seed = args
    inc = Incident(lane, **KINDS[kind])
    frames, signals, queues, ids = [], [], [], {}
    rec_on = seed == SEEDS[0] and key in RECORDED

    def rec(env):
        if rec_on and START <= env.t < START + LENGTH:
            v = env.tc.vehicle
            fr = []
            for vid in v.getIDList():
                if vid.startswith("obs_"):
                    continue
                n = ids.setdefault(vid, len(ids))
                x, y = v.getPosition(vid)
                fr += [n, int(round(x * 2)), int(round(y * 2)), int(round(v.getAngle(vid))),
                       (1 if v.getTypeID(vid) == "bus" else 0) + (2 if v.getSpeed(vid) < 0.1 else 0)]
            frames.append(fr)
            signals.append(env.tc.trafficlight.getRedYellowGreenState(E.TLS))
            queues.append(env.total_queue())

    env = SumoEnv(SCENARIO, seed, tripinfo=True, record=rec, rich=needs_rich(key), incidents=[inc])
    m = E.run_episode(env, make_controller(key, MODEL.get(key), SCENARIO))
    metrics = {k: round(float(m[k]), 2) for k in ("avgWait", "p95Wait", "maxWait", "throughput", "detours")}
    return lane, kind, key, seed, metrics, ({"frames": frames, "signals": signals, "queues": queues} if rec_on else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="Adaptive DQN weights (default: evaluate.DEMO_MODEL)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    MODEL["adqn"] = a.model or os.path.join(RES, DEMO_MODEL)
    os.makedirs(OUT, exist_ok=True)
    jobs = [(l, k, c, s) for l in LANE_NAMES for k in KINDS for c in CONTROLLERS for s in SEEDS]
    with Pool(a.workers, initializer=MODEL.update, initargs=(dict(MODEL),)) as pool:
        res = pool.map(job, jobs, chunksize=1)
    index = {"scenario": SCENARIO, "seeds": SEEDS, "start": START, "length": LENGTH, "kinds": KINDS,
             "controllers": CONTROLLERS, "recorded": RECORDED, "model": os.path.basename(MODEL["adqn"]),
             "lanes": LANE_NAMES, "runs": {}}
    for lane, kind, key, seed, metrics, replay in res:
        if replay is not None:
            with open(os.path.join(OUT, f"{lane}_{kind}_{key}.json"), "w") as f:
                json.dump(replay, f, separators=(",", ":"))
    for lane in LANE_NAMES:
        for kind in KINDS:
            entry = {}
            for key in CONTROLLERS:
                ms = [m for l, k, c, s, m, _ in res if (l, k, c) == (lane, kind, key)]
                entry[key] = {x: round(float(np.mean([m[x] for m in ms])), 2) for x in ms[0]}
            index["runs"][f"{lane}_{kind}"] = entry
            print(lane, kind, {k: v["avgWait"] for k, v in entry.items()}, flush=True)
    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump(index, f, indent=1)


if __name__ == "__main__":
    main()
