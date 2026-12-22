"""Validation checks of the SUMO model (results -> results/validation.json).
  1. Zero demand gives zero queue
  2. Saturation flow of a straight lane (used to tune Webster) is realistic
  3. Same seed gives every controller identical planned departures
  4. Vehicle conservation, no collisions, no teleports (checked on the benchmark runs)
  5. Fixed-time gives plausible peak-hour queues (no gridlock)
  6. Incidents: the obstacle stays put (never teleported), nobody drives through a lane
     blocked at the stop line, drivers detour when their only turn lane is blocked, and
     every vehicle is accounted for (departed = arrived + still in network + involved)
"""
import json, os, sys
import xml.etree.ElementTree as ET
import env as E, controllers as C
from env import SumoEnv, run_episode

HERE = os.path.dirname(os.path.abspath(__file__))


def zero_demand():
    m = run_episode(SumoEnv("empty", 1, 1800), C.Actuated())
    return {"ok": m["avgQueue"] == 0 and m["departed"] == 0, "avgQueue": m["avgQueue"], "departed": m["departed"]}


def saturation_flow():
    """Keep Abay green, flood the eastbound straight lanes, count vehicles per lane per hour."""
    env = SumoEnv("saturation", 7, 1800); env.reset()
    seen = {"C2E_1": set(), "C2E_2": set()}
    while not env.done():
        env.step(None)
        if env.t > 300:                       # skip the first 5 minutes (queue builds up)
            for lane in seen:
                seen[lane].update(env.tc.lane.getLastStepVehicleIDs(lane))
    env.finish()
    per_lane = {l: len(v) * 3600 / (1800 - 300) for l, v in seen.items()}
    return {"ok": 1500 <= min(per_lane.values()) <= 2200, "vehPerHourGreen": per_lane}


def same_traffic():
    def planned(ctl):
        e = SumoEnv("heldout", 10003, tripinfo=True); e.reset()
        while not e.done():
            t = e.next_with_demand() if e.forced_switch() else (ctl.act(e) if e.can_decide() else None)
            e.step(t)
        path = e.trip_path; e.tripinfo = False; e.finish()
        rows = sorted((ti.get("id"), round(float(ti.get("depart")) - float(ti.get("departDelay", 0)), 1))
                      for ti in ET.parse(path).getroot().iter("tripinfo"))
        os.remove(path); return rows
    a, b = planned(C.FixedTime("heldout")), planned(C.Actuated())
    return {"ok": a == b, "vehicles": len(a)}


def incident_checks():
    from incidents import Incident
    inc = Incident("W2C_3", 0, 300, 1500, "roadworks", 100)
    env = SumoEnv("medium", 7, 1800, tripinfo=True, incidents=[inc]); env.reset()
    ctl, through, moved = C.Actuated(), set(), False
    while not env.done():
        t = env.next_with_demand() if env.forced_switch() else (ctl.act(env) if env.can_decide() else None)
        env.step(t)
        if "obs_0" in env.incidents.active.values():
            v = env.tc.vehicle
            moved |= abs(v.getLanePosition("obs_0") - inc.front) > 1.0
            for x in env.tc.lane.getLastStepVehicleIDs(inc.lane):   # nobody inside the dug-up zone
                if not x.startswith("obs_") and v.getLanePosition(x) - v.getLength(x) > inc.back + 0.5:
                    through.add(x)
    m = env.finish()
    ok = (not moved and not through and m["teleports"] == 0 and m["detours"] > 0 and
          m["departed"] == m["arrived"] + m["inNetwork"] + m["involved"])
    return {"ok": ok, "detours": m["detours"], "teleports": m["teleports"], "obstacleMoved": moved,
            "droveThroughBlockedLane": len(through), "involved": m["involved"]}


def main():
    out = {"zeroDemand": zero_demand(), "saturation": saturation_flow(), "sameTraffic": same_traffic(),
           "incidents": incident_checks()}
    print(json.dumps(out, indent=1))
    with open(os.path.join(HERE, "results", "validation_model.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
