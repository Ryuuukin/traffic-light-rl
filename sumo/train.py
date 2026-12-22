"""Train an RL agent in SUMO.

Usage:
  python train.py q    --seed 1                    # tabular Q-learning (original)
  python train.py dqn  --seed 1                    # DQN, keep / switch (original)
  python train.py adqn --seed 1 --reward wait      # Adaptive DQN (new)
Options:
  --reward queue|wait|avgwait   reward (see env.py); original runs used queue
  --randomize 0|1               domain randomisation: half of the episodes use random
                                traffic profiles (constant / ramp / surge / shift) and
                                40% of the episodes contain a random accident or road
                                works (default 1 for adqn, 0 for q and dqn)
  --episodes N  --horizon SECONDS  --tag NAME

Training cycles through the 4 training scenarios (never the held-out / tempo / incident
test cases) with seeds 1, 2, 3, ...  Every few episodes the greedy agent is scored on
separate validation seeds (5001, 5002) and on 3 validation incidents; the version
with the lowest average waiting time is saved.
"""
import argparse, json, os, time
import numpy as np
import demand
from env import SumoEnv, run_episode
from agents import QLearningAgent, DQNAgent, AdaptiveDQN
from incidents import Incident, random_incident

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
GAMMA = 0.99          # discount per second
VAL_SEEDS = [5001, 5002]
# validation incidents (different lanes / times from the test incidents in evaluate.py)
VAL_INCIDENTS = [("medium", Incident("E2C_2", 10, 600, 2400, "accident")),
                 ("peak", Incident("S2C_2", 0, 900, 2700, "roadworks", 100)),
                 ("unbalanced", Incident("N2C_0", 120, 300, 2100, "accident"))]


def epsilon(ep, total, frac=0.8):
    end = max(1, int(total * frac))
    return 0.05 if ep >= end else 1.0 - 0.95 * ep / end


def make_agent(kind, seed, bins=(0, 3, 7)):
    if kind == "q": return QLearningAgent(seed=seed, bins=bins)
    if kind == "dqn": return DQNAgent(seed=seed)
    return AdaptiveDQN(seed=seed)


def train_episode(agent, env, eps):
    env.reset()
    prev, total = None, 0.0
    while not env.done():
        target = None
        if env.forced_switch():
            target = env.next_with_demand()
        elif env.can_decide():
            s, mask = agent.state(env), agent.mask(env)
            if prev is not None:
                agent.learn_masked(prev[0], prev[1], prev[2], prev[3], s, mask)
            a = agent.select(s, eps, mask)
            prev = [s, a, 0.0, 1.0]
            target = agent.target_phase(env, a)
        r = env.step(target)
        total += r
        if prev is not None:
            prev[2] += prev[3] * r; prev[3] *= GAMMA
    if prev is not None:
        agent.learn_masked(prev[0], prev[1], prev[2], prev[3], agent.state(env), agent.mask(env))
    m = env.finish()
    m["return"] = total
    return m


def validation_score(agent, horizon, rich, incidents=True):
    scores = []
    for sc in demand.TRAIN_SCENARIOS:
        for seed in VAL_SEEDS:
            m = run_episode(SumoEnv(sc, seed, horizon, tripinfo=True, rich=rich), agent)
            scores.append(m["avgWait"])
    if incidents:
        for sc, inc in VAL_INCIDENTS:
            m = run_episode(SumoEnv(sc, 5003, horizon, tripinfo=True, rich=rich, incidents=[inc]), agent)
            scores.append(m["avgWait"])
    return float(np.mean(scores))


def episode_setup(ep, rng, randomize, horizon):
    """Traffic and incidents of training episode `ep`."""
    sc = demand.TRAIN_SCENARIOS[ep % len(demand.TRAIN_SCENARIOS)]
    if not randomize:
        return sc, None, []
    profile = demand.random_profile(rng) if rng.random() < 0.5 else None
    incs = []
    if rng.random() < 0.4:
        incs.append(random_incident(rng, horizon))
        if rng.random() < 0.2:
            incs.append(random_incident(rng, horizon))
    return ("rand" if profile else sc), profile, incs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["q", "dqn", "adqn"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--horizon", type=int, default=3600)
    ap.add_argument("--reward", choices=["queue", "wait", "avgwait"], default="queue")
    ap.add_argument("--randomize", type=int, default=None, help="1 = domain randomisation + incidents")
    ap.add_argument("--val-every", type=int, default=None)
    ap.add_argument("--bins", default="0,3,7", help="Q-learning queue levels, e.g. 0,3,7 = 0 / 1-3 / 4-7 / 8+")
    ap.add_argument("--tag", default="", help="extra name for the output files")
    args = ap.parse_args()

    episodes = args.episodes or {"q": 600, "dqn": 160, "adqn": 240}[args.kind]
    val_every = args.val_every or {"q": 25, "dqn": 10, "adqn": 20}[args.kind]
    randomize = bool(args.randomize if args.randomize is not None else args.kind == "adqn")
    bins = tuple(int(x) for x in args.bins.split(","))
    agent = make_agent(args.kind, args.seed, bins)
    rich = args.kind == "adqn"
    tag = f"{args.kind}{args.tag}_{args.reward}_s{args.seed}"
    os.makedirs(OUT, exist_ok=True)
    log = {"kind": args.kind, "seed": args.seed, "reward": args.reward, "episodes": episodes,
           "randomize": randomize, "horizon": args.horizon, "history": [], "val": [], "tag": tag,
           "bins": list(bins) if args.kind == "q" else None}
    rng = np.random.default_rng(args.seed + 777)
    best, t0 = float("inf"), time.time()
    for ep in range(episodes):
        sc, profile, incs = episode_setup(ep, rng, randomize, args.horizon)
        env = SumoEnv(sc, args.seed * 100000 + ep, args.horizon, reward=args.reward,
                      profile=profile, incidents=incs, rich=rich)
        m = train_episode(agent, env, epsilon(ep, episodes))
        log["history"].append({"ep": ep + 1, "scenario": sc, "incidents": len(incs),
                               "avgQueue": m["avgQueue"], "return": m["return"]})
        if (ep + 1) % val_every == 0 or ep + 1 == episodes:
            v = validation_score(agent, args.horizon, rich, incidents=randomize or args.kind == "adqn")
            log["val"].append({"ep": ep + 1, "score": v})
            if v < best:
                best = v; log["bestEp"] = ep + 1; log["best"] = v
                np.savez(os.path.join(OUT, f"{tag}.npz"), **agent.get_weights())
            print(f"[{tag}] ep {ep+1}/{episodes} val wait {v:.1f} s (best {best:.1f} @ {log['bestEp']}) "
                  f"{time.time()-t0:.0f}s", flush=True)
    log["trainSeconds"] = time.time() - t0
    if args.kind == "q":
        log["statesVisited"] = int((agent.visits > 0).sum())
    with open(os.path.join(OUT, f"{tag}.json"), "w") as f:
        json.dump(log, f)
    print("done", tag, f"{log['trainSeconds']:.0f}s")


if __name__ == "__main__":
    main()
