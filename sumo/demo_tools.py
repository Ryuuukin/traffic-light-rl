"""Helpers for the incident demo notebook (demo_incidents.ipynb): run several controllers
on identical traffic with the incidents you choose, draw the intersection, plot the
queues over time and animate the vehicles side by side."""
import glob, os
import numpy as np
import sumolib
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import env as E
from env import SumoEnv
from evaluate import make_controller, needs_rich, DEMO_MODEL
from incidents import Incident, LANE_NAMES_RU

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CONTROLLERS = {"fixed": "Фиксированный (Вебстер)", "lqf": "Самая длинная очередь",
               "actuated": "Actuated (по детекторам)", "dqn": "DQN (старый)",
               "adqn": "Адаптивный DQN (новый)"}
PATTERNS = {"dqn": "dqn_queue_s1.npz", "adqn": DEMO_MODEL}
COLORS = {"fixed": "#888888", "lqf": "#9467bd", "actuated": "#1f77b4", "dqn": "#ff7f0e", "adqn": "#2ca02c"}
_NET = None


def net():
    global _NET
    if _NET is None:
        _NET = sumolib.net.readNet(E.NET)
    return _NET


def model_for(key):
    if key not in PATTERNS:
        return None
    found = sorted(glob.glob(os.path.join(RES, PATTERNS[key])))
    return found[0] if found else None


def available_controllers():
    return {k: v for k, v in CONTROLLERS.items() if k not in PATTERNS or model_for(k)}


# ---------------------------------------------------------------- map
def _lane_poly(shape, width, a, b):
    """Polygon of the part [a, b] (metres from the start) of a lane centre line."""
    pts = np.array(shape, float)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    def at(s):
        s = min(max(s, 0), seg[-1]); i = min(np.searchsorted(seg, s, side="right") - 1, len(pts) - 2)
        f = (s - seg[i]) / max(1e-9, seg[i + 1] - seg[i]); p = pts[i] + f * (pts[i + 1] - pts[i])
        d = pts[i + 1] - pts[i]; d /= np.linalg.norm(d); return p, np.array([-d[1], d[0]])
    (p1, n1), (p2, n2) = at(a), at(b)
    h = width / 2
    return [p1 + n1 * h, p2 + n2 * h, p2 - n2 * h, p1 - n1 * h]


def draw_map(incidents=(), ax=None, zoom=140, title=None, labels=True):
    """Draw the intersection; incidents are shown in red (accident) / orange (road works)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    for edge in net().getEdges():
        for lane in edge.getLanes():
            shape = lane.getShape()
            L = lane.getLength()
            bus = lane.allows("bus") and not lane.allows("passenger")
            ax.add_patch(MplPolygon(_lane_poly(shape, lane.getWidth() - 0.3, 0, L), closed=True,
                                    color="#cfe3ff" if bus else "#d9d9d9", lw=0))
            if labels and edge.getID() in E.INCOMING:
                k = int(lane.getID().split("_")[1])
                x, y = _lane_poly(shape, 0, L - 45 - 14 * k, L - 45 - 14 * k)[0]
                ax.text(x, y, lane.getID().split("_")[1], fontsize=7, ha="center", va="center", color="#444")
    for nid in ("C",):
        sh = net().getNode(nid).getShape()
        ax.add_patch(MplPolygon(sh, closed=True, color="#bbbbbb", lw=0))
    for inc in incidents:
        lane = net().getLane(inc.lane)
        poly = _lane_poly(lane.getShape(), lane.getWidth(), inc.back, inc.front)
        ax.add_patch(MplPolygon(poly, closed=True, color="#e31a1c" if inc.kind == "accident" else "#ff7f00", lw=0))
    cx, cy = net().getNode("C").getCoord()
    for txt, (dx, dy, ha, rot) in {"Абая → (W2C)": (-zoom + 3, -24, "left", 0), "(E2C) ← Абая": (zoom - 3, 24, "right", 0),
                                   "Сейфуллина ↓ (N2C)": (-24, zoom - 3, "center", 90),
                                   "Сейфуллина ↑ (S2C)": (24, -zoom + 3, "center", 90)}.items():
        ax.text(cx + dx, cy + dy, txt, fontsize=8, ha=ha, va="top" if dy > 50 else "bottom" if dy < -50 else "center",
                rotation=rot, color="#333")
    ax.set_xlim(cx - zoom, cx + zoom); ax.set_ylim(cy - zoom, cy + zoom); ax.set_aspect("equal"); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    return ax


# ---------------------------------------------------------------- simulation
def run(key, scenario, incidents, seed=10001, horizon=3600, frames=None, every=10):
    """Run one controller. frames=(t0, t1) records vehicle positions every second in [t0, t1).
    Returns metrics, a time series (every `every` s) and the recorded frames."""
    series = {"t": [], "queue": [], "mean_wait": []}
    fr = {"t": [], "xy": [], "kind": [], "signal": []}

    def rec(env):
        if env.t % every == 0:
            ws = [env.tc.vehicle.getAccumulatedWaitingTime(v) for l in E.ALL_LANES
                  for v in env.tc.lane.getLastStepVehicleIDs(l) if not v.startswith("obs_")]
            series["t"].append(env.t / 60); series["queue"].append(env.total_queue())
            series["mean_wait"].append(float(np.mean(ws)) if ws else 0.0)
        if frames and frames[0] <= env.t < frames[1]:
            v = env.tc.vehicle
            ids = v.getIDList()
            fr["t"].append(env.t)
            fr["xy"].append(np.array([v.getPosition(x) for x in ids]) if ids else np.zeros((0, 2)))
            fr["kind"].append(np.array([2 if x.startswith("obs_") else 1 if v.getTypeID(x) == "bus"
                                        else 3 if v.getSpeed(x) < 0.1 else 0 for x in ids]))
            fr["signal"].append(env.tc.trafficlight.getRedYellowGreenState(E.TLS))

    env = SumoEnv(scenario, seed, horizon, tripinfo=True, record=rec, rich=needs_rich(key),
                  incidents=[Incident(**i.to_dict()) for i in incidents])
    m = E.run_episode(env, make_controller(key, model_for(key), scenario))
    return m, series, fr


def compare(keys, scenario, incidents, seed=10001, horizon=3600, frames=None):
    return {k: run(k, scenario, incidents, seed, horizon, frames) for k in keys}


def results_table(out):
    import pandas as pd
    rows = []
    for k, (m, _, _) in out.items():
        rows.append({"Контроллер": CONTROLLERS[k], "Ср. ожидание, с": round(m["avgWait"], 1),
                     "95% ожидание, с": round(m["p95Wait"]), "Макс. ожидание, с": round(m["maxWait"]),
                     "Ср. время в пути, с": round(m["avgTravel"], 1), "Пропускная, авт/ч": round(m["throughput"]),
                     "Объезды": m["detours"]})
    return pd.DataFrame(rows).set_index("Контроллер")


def plot_series(out, incidents, what="queue"):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    tmax = max((max(s["t"]) for _, s, _ in out.values() if s["t"]), default=60)
    for inc in incidents:
        ax.axvspan(inc.start / 60, min(inc.end / 60, tmax), color="#e31a1c" if inc.kind == "accident" else "#ff7f00", alpha=0.12)
    for k, (_, s, _) in out.items():
        ax.plot(s["t"], s[what], label=CONTROLLERS[k], color=COLORS[k], lw=1.6)
    ax.set_xlim(0, tmax)
    ax.set_xlabel("минута")
    ax.set_ylabel("стоящих машин" if what == "queue" else "ср. накопленное ожидание, с")
    ax.legend(fontsize=8, ncol=3); ax.grid(alpha=0.3)
    ax.set_title("Очередь на перекрёстке (закрашено = время инцидента)" if what == "queue"
                 else "Среднее накопленное ожидание машин на подъездах")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- animation
_SIG = {"G": "#00b050", "g": "#7fd17f", "y": "#ffc000", "r": "#e00000"}


def _signal_points():
    """Stop-line position of every signal index (for drawing the lights)."""
    pts = {}
    for in_lane, out_lane, idx in net().getTLS(E.TLS).getConnections():
        x, y = in_lane.getShape()[-1]
        pts[idx] = (x, y)
    return pts


def animate(out, keys, incidents, zoom=130, step=2, dpi=70):
    """Side-by-side animation of the recorded frames (returns matplotlib FuncAnimation)."""
    from matplotlib.animation import FuncAnimation
    keys = [k for k in keys if out[k][2]["t"]]
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 5.2), dpi=dpi)
    axes = np.atleast_1d(axes)
    sig = _signal_points()
    arts = []
    for ax, k in zip(axes, keys):
        draw_map(incidents, ax=ax, zoom=zoom, labels=False)
        sc = ax.scatter([], [], s=14)
        lights = ax.scatter([p[0] for p in sig.values()], [p[1] for p in sig.values()], s=16, marker="s")
        title = ax.set_title("")
        arts.append((sc, lights, title, k))
    n = len(out[keys[0]][2]["t"])
    colors = np.array(["#1f4e79", "#00a0e0", "#000000", "#e31a1c"])   # moving, bus, obstacle, stopped

    def upd(i):
        res = []
        for sc, lights, title, k in arts:
            fr = out[k][2]
            j = min(i, len(fr["t"]) - 1)
            xy, kind = fr["xy"][j], fr["kind"][j]
            sc.set_offsets(xy if len(xy) else np.zeros((0, 2)))
            sc.set_color(colors[kind] if len(kind) else [])
            s = fr["signal"][j]
            lights.set_color([_SIG.get(s[idx], "#e00000") for idx in sig])
            t = fr["t"][j]
            stopped = int((kind == 3).sum())
            title.set_text(f"{CONTROLLERS[k]}\nвремя {t // 60:02d}:{t % 60:02d}   стоят: {stopped}")
            res += [sc, lights, title]
        return res

    anim = FuncAnimation(fig, upd, frames=range(0, n, step), interval=120, blit=False)
    plt.close(fig)
    return anim
