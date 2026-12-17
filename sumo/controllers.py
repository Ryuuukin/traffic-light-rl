"""Baseline controllers. `act(env)` returns the phase to change to, or None to keep."""
import demand
from env import PHASE_LANES, MIN_GREEN, MAX_GREEN, YELLOW, ALL_RED

SAT_FLOW = 1560.0      # vehicles per hour of green per lane, measured in SUMO (validate.py)
STARTUP_LOST = 2       # seconds


def webster_plan(scenario, sat_flow=SAT_FLOW):
    """Fixed-time plan with Webster's method from the scenario's average flows.
    Critical lane flow of each phase = busiest lane of that phase."""
    f = demand.mean_flows(scenario)
    lane_flows = [
        max((f["EB_s"] + f["EB_r"]) / 2, (f["WB_s"] + f["WB_r"]) / 2),   # 2 general lanes for straight+right
        max(f["EB_l"], f["WB_l"]),                                     # 1 left lane
        max((f["SB_s"] + f["SB_r"]) / 2, (f["NB_s"] + f["NB_r"]) / 2),
        max(f["SB_l"], f["NB_l"]),
    ]
    y = [q / sat_flow for q in lane_flows]
    Y = min(0.9, sum(y))
    L = 4 * (YELLOW + ALL_RED + STARTUP_LOST)
    C = min(180.0, max(60.0, (1.5 * L + 5) / (1 - Y)))
    greens = [int(round(min(MAX_GREEN, max(MIN_GREEN, (C - L) * yi / sum(y) + STARTUP_LOST)))) for yi in y]
    return {"cycle": round(C), "greens": greens, "Y": round(Y, 3)}


class FixedTime:
    name = "Fixed-time"
    def __init__(self, scenario):
        self.plan = webster_plan(scenario)
    def act(self, env):
        if env.green_time >= self.plan["greens"][env.phase]:
            return (env.phase + 1) % 4          # fixed cycle, no phase skipping
        return None


class LongestQueue:
    """Rule from the proposal: after minimum green, give green to the longest queue."""
    name = "Longest queue"
    def act(self, env):
        best = max(range(4), key=env.phase_queue)
        return best if env.phase_queue(best) > env.phase_queue(env.phase) else None


class Actuated:
    """Classic vehicle-actuated control: keep green while cars keep arriving at the
    stop line (30 m gap detectors); when the gap opens, go to the next phase that has demand."""
    name = "Actuated"
    def act(self, env):
        if any(env.near[l] > 0 for l in PHASE_LANES[env.phase]):
            return None
        return env.next_with_demand()
