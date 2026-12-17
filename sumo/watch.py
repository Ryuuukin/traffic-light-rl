"""Watch a controller live in the SUMO GUI (needs a desktop; uses traci instead of libsumo).

  python watch.py fixed     --scenario peak
  python watch.py actuated  --scenario heldout
  python watch.py q         --model results/q_queue_s1.npz
  python watch.py dqn       --model results/dqn_queue_s1.npz --seed 10001
In the GUI press the green Play button; set the delay slider to ~50 ms to watch in real time.
"""
import argparse, glob, os
from env import SumoEnv, run_episode
from evaluate import make_controller

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("controller", choices=["fixed", "lqf", "actuated", "q", "dqn"])
    ap.add_argument("--scenario", default="peak")
    ap.add_argument("--seed", type=int, default=10001)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    model = a.model
    if a.controller in ("q", "dqn") and model is None:
        pattern = "qw_queue_s*.npz" if a.controller == "q" else "dqn_queue_s*.npz"
        found = sorted(glob.glob(os.path.join(HERE, "results", pattern)))
        if not found:
            raise SystemExit("No trained model found - run train.py first")
        model = found[0]
    m = run_episode(SumoEnv(a.scenario, a.seed, gui=True, tripinfo=True), make_controller(a.controller, model, a.scenario))
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in m.items()})


if __name__ == "__main__":
    main()
