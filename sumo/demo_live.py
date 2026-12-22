"""Live demo in the SUMO GUI: put an accident or dig up a lane yourself and watch
how the controllers cope. Needs a computer with a screen (Windows / Linux / macOS).

  python demo_live.py                                   # Actuated vs Adaptive DQN, medium traffic
  python demo_live.py --scenario peak --left actuated --right adqn
  python demo_live.py --incident W2C_2@15:300-1500      # incident planned in advance
  python demo_live.py --single adqn                     # one window only

Two SUMO windows open side by side with IDENTICAL traffic (same seed). Every incident
you add goes into both windows at the same moment, so you compare like with like.

How to add an incident while it runs
  A) In the terminal type a command and press Enter:
       W2C_3 20                 accident on lane W2C_3, 20 m before the stop line, 15 min
       W2C_3 0 roadworks 120    lane W2C_3 dug up for the last 120 m, 15 min
       N2C_1 60 accident 5      accident 60 m out, for 5 minutes
       clear                    remove every incident
       lanes                    list the lanes
  B) In the LEFT SUMO window: right-click a lane of an approach -> "Add to selected".
     An incident of the --click-kind type (default: accident 20 m before the line,
     15 min) appears on that lane in both windows.
Lane names: W2C = Abay from the west (eastbound), E2C = Abay from the east,
N2C = Seifullin from the north, S2C = Seifullin from the south;
_0 is the right-most lane (bus lane on Abay), the highest number is the left-turn lane.
Each window prints its average waiting time every minute; the summary is printed at the end.
"""
import argparse, glob, os, queue, sys, threading
import numpy as np
import env as E
from env import SumoEnv
from evaluate import make_controller, needs_rich, DEMO_MODEL
from incidents import Incident, LANE_NAMES, parse

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DEFAULT_MODEL = {"adqn": DEMO_MODEL, "dqn": "dqn_queue_s*.npz", "q": "qw_queue_s*.npz"}


def find_model(key, model):
    if key in ("fixed", "lqf", "actuated"):
        return None
    if model:
        return model
    found = sorted(glob.glob(os.path.join(RES, DEFAULT_MODEL[key.split("_")[0]])))
    if not found:
        raise SystemExit(f"No trained model for {key} in results/ - run train.py first")
    return found[0]


def reader(q):
    for line in sys.stdin:
        q.put(line.strip())


def command(text, t, default_minutes):
    """Parse a terminal command -> Incident, 'clear', or None."""
    parts = text.split()
    if not parts:
        return None
    if parts[0] in ("clear", "lanes"):
        return parts[0]
    if "@" in parts[0]:
        return parse(parts[0])
    lane = parts[0]
    dist = float(parts[1]) if len(parts) > 1 else 20.0
    kind = parts[2] if len(parts) > 2 else "accident"
    length = None
    minutes = default_minutes
    if kind == "roadworks" and len(parts) > 3:
        length = float(parts[3]); minutes = float(parts[4]) if len(parts) > 4 else minutes
    elif len(parts) > 3:
        minutes = float(parts[3])
    return Incident(lane, dist, t + 1, int(t + 1 + minutes * 60), kind, length)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="medium", help="low / medium / peak / unbalanced / heldout / surge / ramp")
    ap.add_argument("--seed", type=int, default=10001)
    ap.add_argument("--left", default="actuated", help="fixed / lqf / actuated / q / dqn / adqn")
    ap.add_argument("--right", default="adqn")
    ap.add_argument("--single", default=None, help="run only this controller (one window)")
    ap.add_argument("--left-model", default=None); ap.add_argument("--right-model", default=None)
    ap.add_argument("--incident", action="append", default=[], help="LANE@DIST:START-END[:KIND[:LENGTH]]")
    ap.add_argument("--click-kind", default="accident", choices=["accident", "roadworks"])
    ap.add_argument("--click-dist", type=float, default=20.0)
    ap.add_argument("--minutes", type=float, default=15, help="duration of incidents added live")
    ap.add_argument("--delay", type=int, default=100, help="GUI delay in ms per simulated second")
    ap.add_argument("--horizon", type=int, default=3600)
    a = ap.parse_args()

    sides = [(a.single, None)] if a.single else [(a.left, a.left_model), (a.right, a.right_model)]
    planned = [parse(x) for x in a.incident]
    sims = []
    for i, (key, model) in enumerate(sides):
        model = find_model(key, model)
        env = SumoEnv(a.scenario, a.seed, a.horizon, gui=True, tripinfo=True, rich=needs_rich(key),
                      incidents=[Incident(**x.to_dict()) for x in planned], gui_delay=a.delay, label=f"win{i}")
        env.reset()
        try:
            env.tc.gui.setSchema("View #0", "real world")
        except Exception:
            pass
        sims.append({"key": key, "env": env, "ctrl": make_controller(key, model, a.scenario), "name": key})
        print(f"window {i + 1}: {key}" + (f" ({os.path.basename(model)})" if model else ""))

    cmds = queue.Queue()
    threading.Thread(target=reader, args=(cmds,), daemon=True).start()
    print(__doc__.split("How to add an incident while it runs")[1].split("Each window")[0])
    selected = set()
    lead = sims[0]["env"]
    while not lead.done():
        t = lead.t
        new = []
        while not cmds.empty():
            try:
                c = command(cmds.get(), t, a.minutes)
            except Exception as ex:
                print("could not read that command:", ex); continue
            if c == "lanes":
                for k, v in LANE_NAMES.items(): print(f"  {k:6s} {v}")
            elif c == "clear":
                for s in sims: s["env"].incidents.clear(t)
                print(f"[{t // 60:02d}:{t % 60:02d}] all incidents cleared")
            elif c is not None:
                new.append(c)
        if t % 2 == 0:                    # lanes selected in the left window
            for lane in LANE_NAMES:
                try:
                    sel = lead.tc.gui.isSelected(lane, "lane")
                except Exception:
                    sel = False
                if sel and lane not in selected:
                    new.append(Incident(lane, a.click_dist, t + 1, int(t + 1 + a.minutes * 60), a.click_kind))
                    selected.add(lane)
                elif not sel:
                    selected.discard(lane)
        for inc in new:
            for s in sims:
                s["env"].incidents.add(Incident(**inc.to_dict()))
            print(f"[{t // 60:02d}:{t % 60:02d}] added {inc.label()}")
        for s in sims:
            env, ctrl = s["env"], s["ctrl"]
            target = None
            if env.forced_switch():
                target = env.next_with_demand()
            elif env.can_decide():
                target = ctrl.act(env)
            env.step(target)
        if lead.t % 60 == 0:
            line = "   ".join(f"{s['name']}: queue {s['env'].total_queue():3d}" for s in sims)
            print(f"[{lead.t // 60:02d} min] {line}")
    print("\nResult for the whole run (average waiting time per vehicle):")
    for s in sims:
        m = s["env"].finish()
        print(f"  {s['name']:9s} avg wait {m['avgWait']:.1f} s   95% wait {m['p95Wait']:.0f} s   "
              f"max {m['maxWait']:.0f} s   detours {m['detours']}")


if __name__ == "__main__":
    main()
