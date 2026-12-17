"""Traffic demand scenarios for Abay - Seifullin.

No official traffic counts were available, so flows are ASSUMPTIONS chosen to give
realistic queues (see README). Peak-hour flows in vehicles per hour:
  Abay, each direction:      900 straight, 180 left, 150 right, 40 buses (bus lane)
  Seifullin, each direction: 600 straight, 120 left, 120 right
Arrivals are random (exponential headways = Poisson process); the --seed of SUMO
changes the random draw, so the same seed gives every controller identical traffic.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROUTE_DIR = os.path.join(HERE, "network", "routes")

# route id -> (edges, approach, movement)
ROUTES = {
    "EB_s": ("W2C C2E", "abay", "s"), "EB_l": ("W2C C2N", "abay", "l"), "EB_r": ("W2C C2S", "abay", "r"),
    "WB_s": ("E2C C2W", "abay", "s"), "WB_l": ("E2C C2S", "abay", "l"), "WB_r": ("E2C C2N", "abay", "r"),
    "SB_s": ("N2C C2S", "seif", "s"), "SB_l": ("N2C C2E", "seif", "l"), "SB_r": ("N2C C2W", "seif", "r"),
    "NB_s": ("S2C C2N", "seif", "s"), "NB_l": ("S2C C2W", "seif", "l"), "NB_r": ("S2C C2E", "seif", "r"),
}
BASE = {"abay": {"s": 900, "l": 180, "r": 150}, "seif": {"s": 600, "l": 120, "r": 120}}
BUS_PER_H = 40   # per Abay direction, on the bus lane

# multipliers (abay, seifullin) as a function of time fraction x in [0, 1)
SCENARIOS = {
    "low":        {"name": "Off-peak",            "f": lambda x: (0.35, 0.35)},
    "medium":     {"name": "Medium",              "f": lambda x: (0.65, 0.65)},
    "peak":       {"name": "Peak",                "f": lambda x: (1.0, 1.0)},
    "unbalanced": {"name": "Unbalanced (Seifullin heavy)", "f": lambda x: (0.45, 1.25)},
    # never used in training: Abay rush fades while Seifullin rush builds up
    "heldout":    {"name": "Held-out: shifting rush hour", "f": lambda x: (1.1 - 0.7 * x, 0.4 + 0.8 * x)},
}
# test-only scenarios (validation checks)
SCENARIOS["empty"] = {"name": "No traffic", "f": lambda x: (0.0, 0.0)}
SCENARIOS["saturation"] = {"name": "Saturation test", "f": lambda x: (3.0, 0.0)}
TRAIN_SCENARIOS = ["low", "medium", "peak", "unbalanced"]
EVAL_SCENARIOS = ["low", "medium", "peak", "unbalanced", "heldout"]


def mean_flows(scenario, horizon=3600, slices=12):
    """Average vehicles per hour of every route over the episode (used by Webster)."""
    f = SCENARIOS[scenario]["f"]
    out = {r: 0.0 for r in ROUTES}
    for k in range(slices):
        a, s = f((k + 0.5) / slices)
        for rid, (_, appr, mv) in ROUTES.items():
            out[rid] += BASE[appr][mv] * (a if appr == "abay" else s) / slices
    out["bus"] = BUS_PER_H
    return out


def route_file(scenario, horizon=3600, slices=12):
    """Write (once) and return the .rou.xml for a scenario."""
    os.makedirs(ROUTE_DIR, exist_ok=True)
    path = os.path.join(ROUTE_DIR, f"{scenario}_{horizon}.rou.xml")
    if os.path.exists(path):
        return path
    f = SCENARIOS[scenario]["f"]
    lines = ['<routes>',
             '  <vType id="car" vClass="passenger" length="4.5" minGap="2.5" accel="2.6" decel="4.5" sigma="0.5" maxSpeed="16.67"/>',
             '  <vType id="bus" vClass="bus" length="12" minGap="3" accel="1.2" decel="4.0" sigma="0.5" maxSpeed="16.67" color="0,0.6,1"/>']
    for rid, (edges, _, _) in ROUTES.items():
        lines.append(f'  <route id="{rid}" edges="{edges}"/>')
    lines.append('  <route id="EB_bus" edges="W2C C2E"/>')
    lines.append('  <route id="WB_bus" edges="E2C C2W"/>')
    dt = horizon / slices
    for k in range(slices):
        b, e = k * dt, (k + 1) * dt
        a, s = f((k + 0.5) / slices)
        for rid, (_, appr, mv) in ROUTES.items():
            vph = BASE[appr][mv] * (a if appr == "abay" else s)
            if vph <= 0: continue
            if scenario == "saturation" and mv != "s": continue
            lines.append(f'  <flow id="{rid}_{k}" type="car" route="{rid}" begin="{b:.0f}" end="{e:.0f}" '
                         f'period="exp({vph/3600:.6f})" departLane="best" departSpeed="max"/>')
        for bid, lane in ((("EB_bus", 0), ("WB_bus", 0)) if a > 0 and scenario != "saturation" else ()):
            lines.append(f'  <flow id="{bid}_{k}" type="bus" route="{bid}" begin="{b:.0f}" end="{e:.0f}" '
                         f'period="exp({BUS_PER_H/3600:.6f})" departLane="0" departSpeed="max"/>')
    lines.append('</routes>\n')
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    return path
