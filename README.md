# Traffic Light RL — demo

Live demo of our SIS project: reinforcement-learning traffic lights at **Abay Ave × Seifullin Ave, Almaty**,
simulated in **SUMO**.

- **SUMO replay**: recorded SUMO runs for 5 traffic scenarios × 6 controllers (fixed-time, longest queue,
  actuated, Q-learning, DQN, Adaptive DQN). Pick any two controllers and watch them side by side on identical traffic.
- **Incident lab** (new): click any approach lane to put a car crash there or dig the lane up, and watch
  Actuated and the Adaptive DQN cope with identical traffic.
- **Try it yourself**: a simplified intersection where you can train Q-learning and a DQN in the browser.

The page is a static site (HTML/CSS/JS, no build step) and can be hosted on Vercel, Netlify or GitHub Pages.

## What is new in v2

| | v1 | v2 |
|---|---|---|
| Reward | − number of waiting vehicles | three rewards compared: − queue, − increase of total waiting time, **− mean waiting time of the cars on the approaches** (best) |
| Metrics | avg wait, queue, throughput, stops | + 95th-percentile and maximum wait, travel time, time loss, detours, teleports, collisions; paired t-test, Wilcoxon and bootstrap CI against Actuated |
| RL agent | keep / next phase | **Adaptive DQN**: picks any phase with waiting cars; sees waiting times, traffic tempo (arrivals over 30 s vs 5 min), time since each phase was served and lanes where nobody moves on green; Double DQN, soft target, 400 episodes on randomised traffic with random incidents |
| Test cases | 5 traffic scenarios | + 2 tempo tests (sudden surge, build-up to rush hour) + 4 incident tests (crashes, a dug-up lane, two incidents at once) |
| Incidents | – | `sumo/incidents.py`: an obstacle on any lane at any distance and time; drivers change lanes around it and detour when their only turn lane is blocked |
| Demos | replay | + incident lab on the page, `demo_incidents.ipynb` (Colab, widgets), `sumo/demo_live.py` (SUMO GUI, add incidents while it runs) |

### Results (average waiting time per vehicle, s; 10 test seeds; RL = mean of 3 training runs)

| Test group | Fixed-time | Actuated | DQN (old) | **Adaptive DQN** |
|---|---|---|---|---|
| Normal traffic (5 scenarios) | 32.0 | 24.8 | 31.7 | **22.2** |
| Tempo changes (surge, build-up) | 32.7 | 25.6 | 31.0 | **22.8** |
| Incidents (4 cases) | 47.4 | 66.8 | 40.2 | 45.3 |
| All 11 cases | 37.7 | 40.2 | 34.7 | **30.7** |

The Adaptive DQN is significantly better than Actuated (paired t-test, p < 0.01) in all 7 cases without
incidents and in 2 of the 4 incident cases; it is worse in "two incidents at once" and not significantly
different with a crash at the stop line. Full tables: `sumo/results/benchmark_v2.md`; figures: `sumo/results/figs/`.

## Folder structure

```
index.html              the demo page
css/  js/               styles and scripts (replay.js = SUMO viewer, incidents.js = incident lab, app.js = mini-model)
data/network.json       road geometry exported from SUMO
data/replays/           recorded SUMO runs (one JSON per scenario and controller)
data/incidents/         incident lab recordings (lane x incident type x controller) + index.json with metrics
demo_incidents.ipynb    Colab notebook: put incidents anywhere and compare controllers
sumo/                   the SUMO experiment: network, environment, incidents, agents, training, evaluation
```

## Run locally

```bash
python3 -m http.server 8000      # then open http://localhost:8000
```

(Opening index.html directly as a file does not work: the page loads data with fetch.)

## Reproduce the SUMO experiment

```bash
pip install -r sumo/requirements.txt
cd sumo
python build_network.py
python validate.py                                   # model checks, incl. incidents
# original agents
python train.py q --seed 1 --bins 0,5,15 --tag w
python train.py dqn --seed 1                         # also --seed 2 and --seed 3
# reward comparison with the old DQN
python train.py dqn --seed 1 --reward wait           # also seeds 2, 3
# Adaptive DQN: 3 rewards x 3 seeds (about 25 min each on one CPU core)
python train.py adqn --seed 1 --reward avgwait --episodes 400
python train.py adqn --seed 1 --reward wait    --episodes 400
python train.py adqn --seed 1 --reward queue   --episodes 400
# ablation: no random traffic / incidents during training
python train.py adqn --seed 1 --reward avgwait --episodes 400 --randomize 0 --tag norand
python evaluate.py --workers 4                       # -> results/benchmark_v2.{json,md}, _episodes.csv
python make_figures.py                               # -> results/figs/
python record_demo.py                                # rewrites data/replays/ for this page
python record_incidents.py                           # rewrites data/incidents/ for this page
```

## Incidents and live demo

```bash
cd sumo
python demo_live.py                                   # two SUMO windows: Actuated vs Adaptive DQN
python demo_live.py --scenario peak --incident W2C_3@0:300-1800:roadworks:120
```

While it runs, type `W2C_2 15` (crash 15 m before the stop line) or `N2C_1 0 roadworks 100` in the terminal,
or right-click a lane in the left window → "Add to selected". Lane ids: W2C/E2C = Abay from the west/east,
N2C/S2C = Seifullin from the north/south; `_0` is the right-most lane, the highest number is the left-turn lane.

Notebook: open `demo_incidents.ipynb` in Colab → Runtime → Run all.

## Deploy on Vercel

1. Push this folder to a GitHub repository.
2. vercel.com → **Add New → Project** → import the repository.
3. Framework Preset **Other**, no build command, no output directory → **Deploy**.
