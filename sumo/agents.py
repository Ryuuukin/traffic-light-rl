"""Reinforcement-learning agents: tabular Q-learning and a Deep Q-Network (NumPy only).

Both agents choose between two actions whenever the controller may act:
  0 = keep the current green phase
  1 = switch to the next phase in the cycle that has waiting vehicles
"""
import numpy as np
from env import ALL_LANES, MAX_GREEN, INCOMING

# ---------------------------------------------------------------- shared
def qbin(n, th=(0, 3, 7)):
    """Queue level: 0 if n <= th[0], 1 if n <= th[1], 2 if n <= th[2], else 3."""
    return 0 if n <= th[0] else 1 if n <= th[1] else 2 if n <= th[2] else 3

def tbin(g):
    return 0 if g < 20 else 1 if g < 40 else 2


class Agent:
    p_switch = 0.1   # chance that a random (exploration) action is "switch"

    def act(self, env):                       # greedy policy, used for evaluation
        a = self.greedy(self.state(env))
        return self.target_phase(env, a)

    def target_phase(self, env, a):           # action -> phase to change to (None = keep)
        return env.next_with_demand() if a == 1 else None

    def mask(self, env):                      # allowed actions (None = all)
        return None

    def select(self, s, eps, mask=None):
        if self.rng.random() < eps:
            return 1 if self.rng.random() < self.p_switch else 0
        return self.greedy(s)

    def learn_masked(self, s, a, R, disc, s2, mask2):
        self.learn(s, a, R, disc, s2)


# ---------------------------------------------------------------- Agent A
class QLearningAgent(Agent):
    """State = binned longest queue of each of the 4 phases (0 / 1-3 / 4-7 / 8+),
    current phase, green-time bin (10-19 / 20-39 / 40+ s): 4^4 * 4 * 3 = 3072 states."""
    name = "Q-learning"
    N_STATES = 4 ** 4 * 4 * 3

    def __init__(self, alpha=0.1, seed=1, bins=(0, 3, 7)):
        self.alpha = alpha
        self.bins = tuple(bins)        # default = proposal: 0 / 1-3 / 4-7 / 8+
        self.Q = np.zeros((self.N_STATES, 2))
        self.visits = np.zeros(self.N_STATES, dtype=np.int64)
        self.rng = np.random.default_rng(seed)

    def state(self, env):
        s = 0
        for p in range(4):
            s = s * 4 + qbin(env.phase_queue(p), self.bins)
        return (s * 4 + env.phase) * 3 + tbin(env.green_time)

    def greedy(self, s):
        return int(self.Q[s, 1] > self.Q[s, 0])

    def learn(self, s, a, R, disc, s2):
        self.visits[s] += 1
        target = R + disc * self.Q[s2].max()
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def get_weights(self):
        return {"Q": self.Q.copy(), "bins": np.array(self.bins)}

    def set_weights(self, w):
        self.Q[:] = w["Q"]
        if "bins" in w:
            self.bins = tuple(int(b) for b in w["bins"])


# ---------------------------------------------------------------- Agent B
class MLP:
    """Fully connected network with ReLU hidden layers, trained with Adam."""
    def __init__(self, sizes, rng):
        self.W, self.b = [], []
        for i, o in zip(sizes[:-1], sizes[1:]):
            lim = np.sqrt(6 / (i + o))
            self.W.append(rng.uniform(-lim, lim, (i, o)))
            self.b.append(np.zeros(o))
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, x):
        acts = [x]
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if k < len(self.W) - 1:
                x = np.maximum(x, 0)
            acts.append(x)
        return acts

    def predict(self, x):
        return self.forward(x)[-1]

    def train(self, x, a, y, lr):
        """One Adam step on the Huber loss between Q(x, a) and target y."""
        acts = self.forward(x)
        out = acts[-1]
        err = out[np.arange(len(a)), a] - y
        g_out = np.zeros_like(out)
        g_out[np.arange(len(a)), a] = np.clip(err, -1, 1) / len(a)
        grads_W, grads_b = [], []
        d = g_out
        for k in range(len(self.W) - 1, -1, -1):
            grads_W.insert(0, acts[k].T @ d)
            grads_b.insert(0, d.sum(0))
            if k > 0:
                d = (d @ self.W[k].T) * (acts[k] > 0)
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(self.W + self.b, grads_W + grads_b)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            p -= lr * (self.m[i] / (1 - b1 ** self.t)) / (np.sqrt(self.v[i] / (1 - b2 ** self.t)) + eps)
        return float(np.mean(np.where(np.abs(err) <= 1, 0.5 * err ** 2, np.abs(err) - 0.5)))

    def copy_from(self, other):
        self.W = [w.copy() for w in other.W]; self.b = [b.copy() for b in other.b]

    def soft_update(self, other, tau):
        for mine, theirs in zip(self.W + self.b, other.W + other.b):
            mine *= (1 - tau); mine += tau * theirs


class DQNAgent(Agent):
    """State = exact queue (halting vehicles) on each of the 14 incoming lanes,
    vehicles near the stop line on each lane, phase one-hot, green time, vehicles
    waiting to enter the network. Network: 34 -> 64 -> 64 -> 2."""
    name = "DQN"
    N_IN = 2 * len(ALL_LANES) + 4 + 2

    def __init__(self, seed=2, lr=1e-3, batch=32, capacity=50000, warmup=1000,
                 train_every=4, sync_every=500, r_scale=0.1, hidden=64):
        self.rng = np.random.default_rng(seed)
        self.net = MLP([self.N_IN, hidden, hidden, 2], self.rng)
        self.target = MLP([self.N_IN, hidden, hidden, 2], self.rng)
        self.target.copy_from(self.net)
        self.lr, self.batch, self.capacity, self.warmup = lr, batch, capacity, warmup
        self.train_every, self.sync_every, self.r_scale = train_every, sync_every, r_scale
        self.S = np.zeros((capacity, self.N_IN)); self.S2 = np.zeros((capacity, self.N_IN))
        self.A = np.zeros(capacity, dtype=np.int64); self.R = np.zeros(capacity); self.D = np.zeros(capacity)
        self.size = self.ptr = self.seen = self.updates = 0
        self.last_loss = None

    def state(self, env):
        x = np.empty(self.N_IN)
        n = len(ALL_LANES)
        for i, l in enumerate(ALL_LANES):
            x[i] = min(env.halt[l], 60) / 20.0
            x[n + i] = min(env.near[l], 10) / 5.0
        x[2 * n:2 * n + 4] = 0
        x[2 * n + env.phase] = 1
        x[2 * n + 4] = min(env.green_time, MAX_GREEN) / MAX_GREEN
        x[2 * n + 5] = min(env.pending, 60) / 20.0
        return x

    def greedy(self, s):
        q = self.net.predict(s[None, :])[0]
        return int(q[1] > q[0])

    def q_values(self, s):
        return self.net.predict(s[None, :])[0]

    def learn(self, s, a, R, disc, s2):
        p = self.ptr
        self.S[p], self.S2[p], self.A[p], self.R[p], self.D[p] = s, s2, a, R * self.r_scale, disc
        self.ptr = (p + 1) % self.capacity; self.size = min(self.size + 1, self.capacity)
        self.seen += 1
        if self.size >= self.warmup and self.seen % self.train_every == 0:
            idx = self.rng.integers(0, self.size, self.batch)
            q_next = self.target.predict(self.S2[idx]).max(1)
            y = self.R[idx] + self.D[idx] * q_next
            self.last_loss = self.net.train(self.S[idx], self.A[idx], y, self.lr)
            self.updates += 1
            if self.updates % self.sync_every == 0:
                self.target.copy_from(self.net)

    def get_weights(self):
        return {f"W{i}": w.copy() for i, w in enumerate(self.net.W)} | {f"b{i}": b.copy() for i, b in enumerate(self.net.b)}

    def set_weights(self, w):
        k = len(self.net.W)
        self.net.W = [np.array(w[f"W{i}"]) for i in range(k)]
        self.net.b = [np.array(w[f"b{i}"]) for i in range(k)]


# ---------------------------------------------------------------- Agent C
class AdaptiveDQN(Agent):
    """Adaptive DQN ("ADQN"): picks WHICH phase gets green next, not only "keep / next".

    Actions: 0-3 = phase to show (choosing the current phase = keep it). Phases with
    no vehicles are masked out (they can never be chosen).

    State (88 numbers), all from detectors a real intersection can have:
      per lane (14 x 5): queue, cars at the stop line, mean and max accumulated waiting
                         time of the cars on the lane, and a "stuck" counter = seconds
                         of green with cars at the line but nobody crossing it
                         (this is how an accident / dug-up lane shows up in the data)
      per approach (4 x 2): arrival rate over the last ~30 s and ~5 min
                         (the "tempo": a surge shows as short >> long)
      per phase (4):     time since the phase last had green (starvation)
      current phase (4), green time, vehicles that cannot enter the network
    Learning: Double DQN, soft target network, Huber loss, Adam, replay buffer.
    """
    name = "Adaptive DQN"
    N_IN = 5 * len(ALL_LANES) + 2 * len(INCOMING) + 4 + 6
    N_ACT = 4
    p_keep = 0.85     # random exploration action = keep with this probability

    def __init__(self, seed=1, lr=5e-4, batch=64, capacity=100000, warmup=2000,
                 train_every=2, tau=0.005, r_scale=0.1, hidden=128):
        self.rng = np.random.default_rng(seed)
        sizes = [self.N_IN, hidden, hidden, self.N_ACT]
        self.net = MLP(sizes, self.rng)
        self.target = MLP(sizes, self.rng)
        self.target.copy_from(self.net)
        self.lr, self.batch, self.capacity, self.warmup = lr, batch, capacity, warmup
        self.train_every, self.tau, self.r_scale, self.hidden = train_every, tau, r_scale, hidden
        self.S = np.zeros((capacity, self.N_IN), np.float32); self.S2 = np.zeros((capacity, self.N_IN), np.float32)
        self.M2 = np.zeros((capacity, self.N_ACT), bool)
        self.A = np.zeros(capacity, dtype=np.int64); self.R = np.zeros(capacity); self.D = np.zeros(capacity)
        self.size = self.ptr = self.seen = self.updates = 0
        self.last_loss = None
        self._env_phase = 0

    def state(self, env):
        x = np.empty(self.N_IN)
        n = len(ALL_LANES)
        for i, l in enumerate(ALL_LANES):
            x[i] = min(env.halt[l], 60) / 20.0
            x[n + i] = min(env.near[l], 10) / 5.0
            x[2 * n + i] = min(env.wait_mean[l], 180) / 60.0
            x[3 * n + i] = min(env.wait_max[l], 360) / 120.0
            x[4 * n + i] = min(env.stuck[l], 30) / 20.0
        k = 5 * n
        for j, e in enumerate(INCOMING):
            x[k + j] = min(env.rate_short[e], 90) / 30.0
            x[k + 4 + j] = min(env.rate_long[e], 90) / 30.0
        k += 8
        for p in range(4):
            x[k + p] = min(env.since_green[p], 360) / 120.0
        k += 4
        x[k:k + 4] = 0
        x[k + env.phase] = 1
        x[k + 4] = min(env.green_time, MAX_GREEN) / MAX_GREEN
        x[k + 5] = min(env.pending, 60) / 20.0
        return x

    def mask(self, env):
        m = np.array([env.has_demand(p) for p in range(4)])
        m[env.phase] = True
        return m

    def target_phase(self, env, a):
        return None if a == env.phase else int(a)

    def act(self, env):
        s, m = self.state(env), self.mask(env)
        return self.target_phase(env, self.greedy(s, m, env.phase))

    def greedy(self, s, mask=None, phase=None):
        q = self.net.predict(s[None, :])[0]
        if mask is not None:
            q = np.where(mask, q, -np.inf)
        return int(np.argmax(q))

    def q_values(self, s):
        return self.net.predict(s[None, :])[0]

    def select(self, s, eps, mask=None):
        phase = int(np.argmax(s[5 * len(ALL_LANES) + 12:5 * len(ALL_LANES) + 16]))
        if self.rng.random() < eps:
            if self.rng.random() < self.p_keep:
                return phase
            others = [p for p in range(4) if p != phase and (mask is None or mask[p])]
            return int(self.rng.choice(others)) if others else phase
        return self.greedy(s, mask)

    def learn_masked(self, s, a, R, disc, s2, mask2):
        p = self.ptr
        self.S[p], self.S2[p], self.A[p], self.R[p], self.D[p] = s, s2, a, R * self.r_scale, disc
        self.M2[p] = mask2 if mask2 is not None else True
        self.ptr = (p + 1) % self.capacity; self.size = min(self.size + 1, self.capacity)
        self.seen += 1
        if self.size >= self.warmup and self.seen % self.train_every == 0:
            idx = self.rng.integers(0, self.size, self.batch)
            S2 = self.S2[idx].astype(float)
            q_online = np.where(self.M2[idx], self.net.predict(S2), -np.inf)
            a_star = q_online.argmax(1)                                   # Double DQN
            q_next = self.target.predict(S2)[np.arange(len(idx)), a_star]
            y = self.R[idx] + self.D[idx] * q_next
            self.last_loss = self.net.train(self.S[idx].astype(float), self.A[idx], y, self.lr)
            self.updates += 1
            self.target.soft_update(self.net, self.tau)

    def learn(self, s, a, R, disc, s2):
        self.learn_masked(s, a, R, disc, s2, None)

    def get_weights(self):
        return {f"W{i}": w.copy() for i, w in enumerate(self.net.W)} | \
               {f"b{i}": b.copy() for i, b in enumerate(self.net.b)} | {"hidden": np.array(self.hidden)}

    def set_weights(self, w):
        k = len(self.net.W)
        self.net.W = [np.array(w[f"W{i}"]) for i in range(k)]
        self.net.b = [np.array(w[f"b{i}"]) for i in range(k)]
