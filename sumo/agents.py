"""Reinforcement-learning agents: tabular Q-learning and a Deep Q-Network (NumPy only).

Both agents choose between two actions whenever the controller may act:
  0 = keep the current green phase
  1 = switch to the next phase in the cycle that has waiting vehicles
"""
import numpy as np
from env import ALL_LANES, MAX_GREEN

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
        return env.next_with_demand() if a == 1 else None

    def select(self, s, eps):
        if self.rng.random() < eps:
            return 1 if self.rng.random() < self.p_switch else 0
        return self.greedy(s)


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
