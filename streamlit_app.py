"""Streamlit demo: RL traffic lights at Abay Ave x Seifullin Ave (Almaty), recorded in SUMO.

Run locally:  pip install -r requirements.txt && streamlit run streamlit_app.py
"""
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ASSETS = Path(__file__).parent / "assets"
NAMES = {"fixed": "Fixed-time", "lqf": "Longest queue", "actuated": "Actuated", "q": "Q-learning", "dqn": "DQN"}
COLORS = {"fixed": "#4b93e0", "lqf": "#c76ba8", "actuated": "#d9822a", "q": "#1fae96", "dqn": "#9479ec"}
DESC = {
    "fixed": "Fixed cycle calculated with Webster's method",
    "lqf": "Rule: after minimum green, give green to the longest queue",
    "actuated": "Rule: keep green while cars keep arriving",
    "q": "RL agent: Q-table with 3,072 states",
    "dqn": "RL agent: neural network (34 → 64 → 64 → 2)",
}
SCEN = {"low": "Off-peak", "medium": "Medium", "peak": "Peak hour", "unbalanced": "Unbalanced", "heldout": "Shifting rush hour"}

st.set_page_config(page_title="Traffic Light RL", page_icon="🚦", layout="wide")


@st.cache_data
def load_json(name):
    return json.loads((ASSETS / name).read_text())


@st.cache_data
def player_html(scenario, left, right):
    idx = load_json("replays/index.json")
    data = {"net": load_json("network.json"), "start": idx["start"],
            "left": load_json(f"replays/{scenario}_{left}.json"), "right": load_json(f"replays/{scenario}_{right}.json"),
            "leftName": NAMES[left], "rightName": NAMES[right], "leftColor": COLORS[left], "rightColor": COLORS[right]}
    tpl = (ASSETS / "player.html").read_text()
    return tpl.replace("__DATA__", json.dumps(data, separators=(",", ":")))


idx = load_json("replays/index.json")

st.title("Smart traffic lights at Abay × Seifullin")
st.caption("SIS team project · Omar Zhaniya · Kineshova Aruzhan — reinforcement-learning signal control, "
           "simulated vehicle by vehicle in SUMO")

tab_replay, tab_try, tab_how = st.tabs(["SUMO replay", "Train an agent yourself", "How it works"])

with tab_replay:
    c1, c2, c3 = st.columns([2.2, 1, 1])
    scenario = c1.radio("Traffic", list(SCEN), index=2, format_func=SCEN.get, horizontal=True)
    left = c2.selectbox("Left", list(NAMES), index=0, format_func=NAMES.get)
    right = c3.selectbox("Right", list(NAMES), index=4, format_func=NAMES.get)

    rl, rr = idx["runs"][f"{scenario}_{left}"], idx["runs"][f"{scenario}_{right}"]
    tl, tr = idx["tenSeeds"][f"{scenario}_{left}"], idx["tenSeeds"][f"{scenario}_{right}"]
    m = st.columns(4)
    m[0].metric(f"{NAMES[left]} · avg wait", f"{rl['avgWait']:.1f} s", help=DESC[left])
    pct = (rr["avgWait"] - rl["avgWait"]) / rl["avgWait"] * 100
    m[1].metric(f"{NAMES[right]} · avg wait", f"{rr['avgWait']:.1f} s", f"{pct:+.0f}% vs {NAMES[left]}",
                delta_color="inverse", help=DESC[right])
    m[2].metric("Vehicles / hour", f"{rl['throughput']:,.0f} → {rr['throughput']:,.0f}")
    m[3].metric("Avg wait over 10 test seeds", f"{tl['avgWait']:.1f} → {tr['avgWait']:.1f} s")

    components.html(player_html(scenario, left, right), height=880, scrolling=True)
    st.caption("Recorded from SUMO: minutes 15–20 of a simulated hour, test seed 10001, identical vehicles on both sides. "
               "Metrics above are for the whole hour of this seed; the last one is the benchmark average over 10 unseen seeds. "
               "DQN = training run 1; Q-learning with queue levels 0 / 1–5 / 6–15 / 16+.")

with tab_try:
    st.write("A simplified intersection (one lane per approach, two phases) that runs entirely in your browser. "
             "Train Q-learning (≈ 3 s) and a DQN (≈ 30 s), then compare them with the baselines.")
    components.html((ASSETS / "mini.html").read_text(), height=1900, scrolling=True)

with tab_how:
    a, b, c = st.columns(3)
    a.subheader("1 · Observe")
    a.write("Lane detectors count the queue on all 14 approach lanes; the agent also knows the current phase "
            "and how long it has been green.")
    b.subheader("2 · Act")
    b.write("Every second: keep the green phase, or move to the next phase that has waiting cars. "
            "Minimum green 10 s, maximum 60 s, yellow 3 s + all-red 2 s on every change.")
    c.subheader("3 · Learn")
    c.write("Reward = minus the number of waiting vehicles. Over hundreds of simulated hours the agent learns "
            "which choice keeps queues short.")
    st.markdown("**The intersection:** Abay Ave has 4 lanes per direction (bus lane, straight + right, straight, left); "
                "Seifullin Ave has 3 (straight + right, straight, left). Four signal phases with protected left arrows. "
                "Lane layout and traffic flows are estimates (no official counts).")
    st.markdown("**Controllers:** " + " · ".join(f"**{NAMES[k]}** — {DESC[k]}" for k in NAMES))
