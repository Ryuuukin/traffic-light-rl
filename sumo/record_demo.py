"""Record SUMO runs for the website demo (-> ../data/replays/).

For every scenario and controller, one full simulated hour is run with test seed 10001
(the same traffic for every controller). Five minutes (minutes 15-20) are stored
vehicle by vehicle; the whole hour gives the metrics shown next to the animation.

Frame format: flat list of [vehicle number, x*2, y*2, angle, flags] per vehicle
(positions in half metres; flags: 1 = bus, 2 = stopped).
Usage:  python record_demo.py
"""
import json, os
import demand
import env as E
from env import SumoEnv
from evaluate import make_controller, needs_rich, DEMO_MODEL

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "..", "data", "replays")
SEED, START, LENGTH = 10001, 900, 300
CONTROLLERS = {"fixed": None, "lqf": None, "actuated": None,
               "q": os.path.join(RES, "qw_queue_s1.npz"), "dqn": os.path.join(RES, "dqn_queue_s1.npz"),
               "adqn": os.path.join(RES, DEMO_MODEL)}
BENCH_KEY = {"adqn": "adqn_avgwait"}      # controller -> group name in benchmark_v2.json


def record(key, model, scenario):
    ids, frames, signals, queues = {}, [], [], []

    def rec(env):
        if START <= env.t < START + LENGTH:
            v = env.tc.vehicle
            fr = []
            for vid in v.getIDList():
                n = ids.setdefault(vid, len(ids))
                x, y = v.getPosition(vid)
                fr += [n, int(round(x * 2)), int(round(y * 2)), int(round(v.getAngle(vid))),
                       (1 if v.getTypeID(vid) == "bus" else 0) + (2 if v.getSpeed(vid) < 0.1 else 0)]
            frames.append(fr)
            signals.append(env.tc.trafficlight.getRedYellowGreenState(E.TLS))
            queues.append(env.total_queue())

    env = SumoEnv(scenario, SEED, record=rec, tripinfo=True, rich=needs_rich(key))
    ctl = make_controller(key, model, scenario)
    env.reset()
    while not env.done():
        t = env.next_with_demand() if env.forced_switch() else (ctl.act(env) if env.can_decide() else None)
        env.step(t)
    m = env.finish()
    metrics = {k: round(m[k], 2) for k in ("avgWait", "avgQueue", "throughput", "stopsPerVeh")}
    return {"frames": frames, "signals": signals, "queues": queues, "metrics": metrics}


def main():
    os.makedirs(OUT, exist_ok=True)
    bench = json.load(open(os.path.join(RES, "benchmark_v2.json")))
    index = {"seed": SEED, "start": START, "length": LENGTH, "scenarios": {}, "controllers": list(CONTROLLERS),
             "runs": {}, "tenSeeds": {}}
    for sc in demand.EVAL_SCENARIOS:
        index["scenarios"][sc] = demand.SCENARIOS[sc]["name"]
        for key, model in CONTROLLERS.items():
            r = record(key, model, sc)
            with open(os.path.join(OUT, f"{sc}_{key}.json"), "w") as f:
                json.dump({k: r[k] for k in ("frames", "signals", "queues")}, f, separators=(",", ":"))
            index["runs"][f"{sc}_{key}"] = r["metrics"]
            index["tenSeeds"][f"{sc}_{key}"] = {m: round(bench["controllers"][BENCH_KEY.get(key, key)]["results"][sc][m]["mean"], 2)
                                                for m in ("avgWait", "throughput")}
            print(sc, key, r["metrics"], flush=True)
    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump(index, f, indent=1)


if __name__ == "__main__":
    main()
