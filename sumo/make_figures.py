"""Figures for the report (-> results/figs/).
  fig_groups.png      average waiting time by test group (normal / tempo / incidents)
  fig_rewards.png     validation score during training for the three rewards
  fig_timeseries.png  queue over time: sudden surge and accident at the stop line
Usage:  python make_figures.py     (after evaluate.py)
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import env as E
from evaluate import run_case, DEMO_MODEL

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(RES, "figs")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"fixed": "#9a9a9a", "lqf": "#6a4ce2", "actuated": "#257de0", "dqn": "#f2a600", "adqn_avgwait": "#f47230",
       "adqn_wait": "#00b894", "adqn_queue": "#ee7fac", "adqn_normrand": "#008a17"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def groups():
    b = json.load(open(os.path.join(RES, "benchmark_v2.json")))
    keys = [k for k in ["fixed", "lqf", "actuated", "dqn", "adqn_avgwait"] if k in b["controllers"]]
    gs = ["normal", "tempo", "incidents"]
    names = {"normal": "Normal traffic\n(5 cases)", "tempo": "Tempo changes\n(surge, build-up)",
             "incidents": "Incidents\n(4 cases)"}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        c = b["controllers"][k]
        vals = [c["groupAvgWait"][g] for g in gs]
        xs = np.arange(len(gs)) + (i - (len(keys) - 1) / 2) * w
        ax.bar(xs, vals, w - 0.02, color=COL[k], label=c["label"], edgecolor="white", linewidth=1)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.6, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(gs))); ax.set_xticklabels([names[g] for g in gs])
    ax.set_ylabel("Average waiting time per vehicle, s")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper left")
    ax.set_title("Lower is better · 10 test seeds · RL: mean of 3 training runs", fontsize=10, color=MUTED, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_groups.png"), dpi=150); plt.close(fig)


def rewards():
    fig, ax = plt.subplots(figsize=(8, 4))
    for r, k in (("avgwait", "adqn_avgwait"), ("wait", "adqn_wait"), ("queue", "adqn_queue")):
        logs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, f"adqn_{r}_s*.json")))]
        if not logs:
            continue
        ep = [v["ep"] for v in logs[0]["val"]]
        sc = np.array([[v["score"] for v in l["val"]][:len(ep)] for l in logs])
        best = np.minimum.accumulate(sc, axis=1)
        ax.plot(ep, best.mean(0), color=COL[k], lw=2, label={"avgwait": "reward = - mean waiting time",
                "wait": "reward = - increase of total waiting", "queue": "reward = - queue (old)"}[r])
        ax.fill_between(ep, best.min(0), best.max(0), color=COL[k], alpha=0.15, lw=0)
    ax.axhline(38.84, color=COL["actuated"], lw=1.5, ls="--")
    ax.text(ep[-1], 39.6, "Actuated", color=INK, ha="right", fontsize=9)
    ax.set_xlabel("training episode (1 simulated hour each)")
    ax.set_ylabel("best validation waiting time, s")
    ax.set_ylim(15, 90); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Adaptive DQN, 3 training runs per reward (line = mean, band = min-max)", fontsize=10, color=MUTED, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_rewards.png"), dpi=150); plt.close(fig)


def timeseries():
    model = os.path.join(RES, DEMO_MODEL)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for ax, case, title in ((axes[0], "surge", "Sudden surge on Abay (minutes 20-35)"),
                            (axes[1], "inc_accident", "Crash 15 m before the stop line (minutes 10-40)")):
        for k, m in (("fixed", None), ("actuated", None), ("adqn_avgwait", model)):
            ts, qs = [], []
            def rec(env):
                if env.t % 30 == 0:
                    ts.append(env.t / 60); qs.append(env.total_queue())
            run_case(k, m, case, 10001, record=rec)
            ax.plot(ts, qs, color=COL[k], lw=1.8, label={"fixed": "Fixed-time", "actuated": "Actuated",
                                                          "adqn_avgwait": "Adaptive DQN"}[k])
        span = (20, 35) if case == "surge" else (10, 40)
        ax.axvspan(*span, color="#f2a600" if case == "surge" else "#ec4647", alpha=0.08, lw=0)
        ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel("minute")
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    axes[0].set_ylabel("vehicles waiting"); axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_timeseries.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    groups(); rewards(); timeseries()
    print("figures in", FIG)
