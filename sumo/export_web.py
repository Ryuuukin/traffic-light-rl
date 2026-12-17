"""Export SUMO data for the website (-> ../data/):
  network.json   lane shapes, junction shape and signal links, for drawing
  replay.json    5 minutes of the same peak-hour traffic under two controllers
  sumo.json      benchmark + learning curves + validation checks
Usage:  python export_web.py --rl dqn_queue_s1.npz
"""
import argparse, glob, json, os
import numpy as np
import sumolib
import env as E
from env import SumoEnv
from evaluate import make_controller

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DATA = os.path.join(HERE, "..", "data")


def export_network():
    net = sumolib.net.readNet(E.NET, withPrograms=True)
    lanes = []
    links = {}
    for in_lane, out_lane, idx in net.getTLS(E.TLS).getConnections():
        links.setdefault(in_lane.getID(), []).append(idx)
    for edge in net.getEdges():
        for lane in edge.getLanes():
            lanes.append({"id": lane.getID(), "edge": edge.getID(), "index": lane.getIndex(),
                          "shape": [[round(x, 1), round(y, 1)] for x, y in lane.getShape()],
                          "width": lane.getWidth(), "bus": lane.allows("bus") and not lane.allows("passenger"),
                          "links": sorted(links.get(lane.getID(), []))})
    junction = net.getNode("C")
    arrows = {}
    for in_lane, out_lane, idx in net.getTLS(E.TLS).getConnections():
        con = [c for c in in_lane.getOutgoing() if c.getToLane().getID() == out_lane.getID()][0]
        arrows.setdefault(in_lane.getID(), set()).add(con.getDirection())
    for l in lanes:
        l["turns"] = "".join(sorted(arrows.get(l["id"], set())))
    cx, cy = junction.getCoord()
    return {"center": [round(cx, 1), round(cy, 1)], "lanes": lanes, "junction": [[round(x, 1), round(y, 1)] for x, y in junction.getShape()],
            "phases": E.PHASE_NAMES, "green": E.GREEN}


def record(controller_key, model, scenario="peak", seed=10001, start=900, length=300):
    frames, signals, queues = [], [], []
    def rec(env):
        if start <= env.t < start + length:
            v = env.tc.vehicle
            fr = []
            for vid in v.getIDList():
                x, y = v.getPosition(vid)
                fr += [int(round(x * 10)), int(round(y * 10)), int(round(v.getAngle(vid))),
                       (1 if v.getTypeID(vid) == "bus" else 0) + (2 if v.getSpeed(vid) < 0.1 else 0)]
            frames.append(fr)
            signals.append(env.tc.trafficlight.getRedYellowGreenState(E.TLS))
            queues.append(env.total_queue())
    env = SumoEnv(scenario, seed, horizon=start + length, record=rec)
    ctl = make_controller(controller_key, model, scenario)
    env.reset()
    while not env.done():
        t = env.next_with_demand() if env.forced_switch() else (ctl.act(env) if env.can_decide() else None)
        env.step(t)
    env.finish()
    return {"frames": frames, "signals": signals, "queues": queues}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rl", required=True)
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "network.json"), "w") as f:
        json.dump(export_network(), f, separators=(",", ":"))
    rl_path = os.path.join(RES, args.rl)
    rl_key = "q" if args.rl.startswith("q") else "dqn"
    replay = {"scenario": "peak", "seed": 10001, "start": 900, "fixed": record("fixed", None),
              "rl": record(rl_key, rl_path), "rlKind": rl_key}
    with open(os.path.join(DATA, "replay.json"), "w") as f:
        json.dump(replay, f, separators=(",", ":"))
    sumo = {"benchmark": json.load(open(os.path.join(RES, "benchmark.json")))}
    sumo["training"] = []
    for p in sorted(glob.glob(os.path.join(RES, "*_s*.json"))):
        if os.path.basename(p).startswith("validation"):
            continue
        t = json.load(open(p))
        t["tag"] = t.get("tag") or os.path.basename(p)[:-5]
        if t["kind"] == "q" and not t.get("bins"):
            t["bins"] = [0, 3, 7]                 # runs made before --bins existed used the proposal levels
        sumo["training"].append(t)
    for t in sumo["training"]:
        t.pop("history", None)
    # baselines on the validation traffic, as reference lines for the learning curves
    import demand
    from env import run_episode
    from train import VAL_SEEDS
    vb = {}
    for key in ("fixed", "actuated", "lqf"):
        vb[key] = float(np.mean([run_episode(SumoEnv(sc, s, tripinfo=True), make_controller(key, None, sc))["avgWait"]
                                 for sc in demand.TRAIN_SCENARIOS for s in VAL_SEEDS]))
    sumo["valBaselines"] = vb
    vm = os.path.join(RES, "validation_model.json")
    if os.path.exists(vm):
        sumo["validation"] = json.load(open(vm))
    with open(os.path.join(DATA, "sumo.json"), "w") as f:
        json.dump(sumo, f, separators=(",", ":"))
    print("exported to", os.path.abspath(DATA))


if __name__ == "__main__":
    main()
