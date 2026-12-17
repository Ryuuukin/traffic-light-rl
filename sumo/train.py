"""Train an RL agent in SUMO.

Usage:
  python train.py q   --seed 1                 # tabular Q-learning
  python train.py dqn --seed 1                 # Deep Q-Network
Options: --episodes N  --horizon SECONDS  --reward queue|wait

Training cycles through the 4 training scenarios (never the held-out one) with
seeds 1, 2, 3, ...  Every few episodes the greedy agent is scored on separate
validation seeds (5001, 5002); the best version is saved.
"""
import argparse, json, os, time
import numpy as np
import demand
from env import SumoEnv, run_episode
from agents import QLearningAgent, DQNAgent

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
GAMMA = 0.99          # discount per second
VAL_SEEDS = [5001, 5002]


def epsilon(ep, total):
    end = max(1, int(total * 0.8))
    return 0.05 if ep >= end else 1.0 - 0.95 * ep / end


def wait_reward_hook():
    """Alternative reward: minus the increase of total accumulated waiting time."""
    state = {"prev": 0.0}
    def r(env):
        tot = sum(env.tc.vehicle.getAccumulatedWaitingTime(v) for v in env.tc.vehicle.getIDList())
        tot += env.pending
        d = tot - state["prev"]; state["prev"] = tot
        return -d * 0.01
    return r, state


def train_episode(agent, env, eps, reward="queue"):
    env.reset()
    hook, hstate = (wait_reward_hook() if reward == "wait" else (None, None))
    prev, total = None, 0.0
    while not env.done():
        target = None
        if env.forced_switch():
            target = env.next_with_demand()
        elif env.can_decide():
            s = agent.state(env)
            if prev is not None:
                agent.learn(prev[0], prev[1], prev[2], prev[3], s)
            a = agent.select(s, eps)
            prev = [s, a, 0.0, 1.0]
            if a == 1:
                target = env.next_with_demand()
        r = env.step(target)
        if hook is not None:
            r = hook(env)
        total += r
        if prev is not None:
            prev[2] += prev[3] * r; prev[3] *= GAMMA
    if prev is not None:
        agent.learn(prev[0], prev[1], prev[2], prev[3], agent.state(env))
    m = env.finish()
    m["return"] = total
    return m


def validation_score(agent, horizon):
    scores = []
    for sc in demand.TRAIN_SCENARIOS:
        for seed in VAL_SEEDS:
            m = run_episode(SumoEnv(sc, seed, horizon, tripinfo=True), agent)
            scores.append(m["avgWait"])
    return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["q", "dqn"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--horizon", type=int, default=3600)
    ap.add_argument("--reward", choices=["queue", "wait"], default="queue")
    ap.add_argument("--val-every", type=int, default=None)
    ap.add_argument("--bins", default="0,3,7", help="Q-learning queue levels, e.g. 0,3,7 = 0 / 1-3 / 4-7 / 8+")
    ap.add_argument("--tag", default="", help="extra name for the output files")
    args = ap.parse_args()

    episodes = args.episodes or (600 if args.kind == "q" else 160)
    val_every = args.val_every or (25 if args.kind == "q" else 10)
    bins = tuple(int(x) for x in args.bins.split(","))
    agent = QLearningAgent(seed=args.seed, bins=bins) if args.kind == "q" else DQNAgent(seed=args.seed)
    tag = f"{args.kind}{args.tag}_{args.reward}_s{args.seed}"
    os.makedirs(OUT, exist_ok=True)
    log = {"kind": args.kind, "seed": args.seed, "reward": args.reward, "episodes": episodes,
           "horizon": args.horizon, "history": [], "val": [], "tag": tag,
           "bins": list(bins) if args.kind == "q" else None}
    best, t0 = float("inf"), time.time()
    for ep in range(episodes):
        sc = demand.TRAIN_SCENARIOS[ep % len(demand.TRAIN_SCENARIOS)]
        m = train_episode(agent, SumoEnv(sc, args.seed * 100000 + ep, args.horizon), epsilon(ep, episodes), args.reward)
        log["history"].append({"ep": ep + 1, "scenario": sc, "avgQueue": m["avgQueue"], "return": m["return"]})
        if (ep + 1) % val_every == 0 or ep + 1 == episodes:
            v = validation_score(agent, args.horizon)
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
